// wr2 Ocean world system: the one source of truth for the ocean. It loads the sea (ocean.yaml) into the
// process-wide wr2_ocean::OceanModel that all the wr2 physics plugins use, moves the waves along every step, and
// publishes the sea state that the ocean shaders draw (OceanWavesVisual), so the physics and the picture are the
// same sea. It also keeps the /ocean_current override and the wind gusts up to date.
//
// Where the sea comes from, now and later: ocean.yaml sets the wave components and their starting amplitudes.
// Anything can change the amplitudes at runtime with <amplitudes_topic> (a live sea state feed, another wave
// model, a scripted storm); they crossfade, and the phases carry on, so the waves never jump.
//
//   <plugin filename="wr2_ocean_physics" name="wr2_ocean_physics::Ocean">
//     <config>model://wr2_ocean_surface/ocean.yaml</config>   <!-- the default -->
//     <current_topic>/ocean_current</current_topic>          <!-- gz.msgs.Vector3d, replaces current.constant -->
//     <waves_topic>/ocean/waves</waves_topic>                <!-- out: gz.msgs.Double_V, see wr2_ocean/wave_message.hh -->
//     <waves_rate>20</waves_rate>                            <!-- Hz of sim time (and at least 2 Hz of wall time) -->
//     <amplitudes_topic>/ocean/wave_amplitudes</amplitudes_topic>
//         <!-- in: gz.msgs.Double_V [fade time s, amplitude of component 0, 1, ...], in ocean.yaml's order -->
//     <visual_only>false</visual_only>
//         <!-- true: only drive the drawn surface, the physics sees a calm sea (for the legacy physics worlds) -->
//   </plugin>

#include <chrono>
#include <map>
#include <cmath>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <set>

#include <gz/common/Console.hh>
#include <gz/common/SystemPaths.hh>
#include <gz/common/Util.hh>
#include <gz/msgs/double_v.pb.h>
#include <gz/msgs/vector3d.pb.h>
#include <gz/msgs/Utility.hh>
#include <gz/plugin/Register.hh>
#include <gz/sim/Model.hh>
#include <gz/sim/System.hh>
#include <gz/sim/Util.hh>
#include <gz/sim/World.hh>
#include <gz/sim/components/CenterOfVolume.hh>
#include <gz/sim/components/Model.hh>
#include <gz/sim/components/Name.hh>
#include <gz/sim/components/ParentEntity.hh>
#include <gz/sim/components/Static.hh>
#include <gz/sim/components/Volume.hh>
#include <gz/transport/Node.hh>

#include "wr2_gz_plugins/ocean_physics_common.hh"
#include "wr2_ocean/wave_message.hh"

namespace wr2_ocean_physics
{
    class Ocean : public gz::sim::System, public gz::sim::ISystemConfigure, public gz::sim::ISystemPreUpdate
    {
    public:
        void Configure(const gz::sim::Entity &_entity, const std::shared_ptr<const sdf::Element> &_sdf,
                       gz::sim::EntityComponentManager &_ecm, gz::sim::EventManager &) override
        {
            world = _entity;
            visualOnly = Param(_sdf, "visual_only", false);
            if (visualOnly)
            {
                ownModel = std::make_unique<wr2_ocean::OceanModel>();
                model = ownModel.get();
            }

            std::string uri = Param<std::string>(_sdf, "config", "model://wr2_ocean_surface/ocean.yaml");
            std::string path = gz::common::findFile(uri);
            if (path.empty())
            {
                gzerr << "[wr2 Ocean] can't find " << uri << ", using a calm sea" << std::endl;
                return;
            }

            double lat = 0, lon = 0;
            auto sph = gz::sim::World(_entity).SphericalCoordinates(_ecm);
            if (sph)
            {
                lat = sph->LatitudeReference().Degree();
                lon = sph->LongitudeReference().Degree();
            }

            try
            {
                config = wr2_ocean::LoadOceanConfig(path, lat, lon);
            }
            catch (const std::exception &e)
            {
                gzerr << "[wr2 Ocean] " << e.what() << ", using a calm sea" << std::endl;
                return;
            }
            // The world's gravity, what gazebo weighs the vehicles with: buoyancy has to use it or a neutral
            // vehicle isn't. The wave speeds use it too; the drawn surface gets them from here, so they match.
            if (auto g = gz::sim::World(_entity).Gravity(_ecm); g && g->Length() > 0)
            {
                const double yamlGravity = config.gravity;
                config.gravity = g->Length();
                for (auto &w : config.waves)
                {
                    // same Doppler shift, deep water speed from the world's gravity
                    w.omega += std::sqrt(config.gravity * w.wavenumber) - std::sqrt(yamlGravity * w.wavenumber);
                }
            }
            model->Configure(config);
            model->SetCurrentOverride(std::nullopt);
            model->SetWindGust(wr2_ocean::Vec3::Zero);
            rng.seed(config.windGustSeed);
            configured = true;

            std::string currentTopic = Param<std::string>(_sdf, "current_topic", "/ocean_current");
            node.Subscribe(currentTopic, &Ocean::OnCurrent, this);
            std::string wavesTopic = Param<std::string>(_sdf, "waves_topic", "/ocean/waves");
            wavesPub = node.Advertise<gz::msgs::Double_V>(wavesTopic);
            double rate = Param(_sdf, "waves_rate", 20.0);
            wavesPeriod = rate > 0 ? 1.0 / rate : 0.05;
            std::string amplitudesTopic = Param<std::string>(_sdf, "amplitudes_topic", "/ocean/wave_amplitudes");
            node.Subscribe(amplitudesTopic, &Ocean::OnAmplitudes, this);

            gzmsg << "[wr2 Ocean] loaded " << path << (visualOnly ? " (drawn surface only, the physics is calm)" : "")
                  << ": " << config.waves.size() << " waves, current " << config.constantCurrent
                  << (config.currentField ? " + field" : "") << (config.currentProfile.empty() ? "" : " + profile")
                  << ", wind " << config.wind << ". Override current on " << currentTopic << ", sea state on "
                  << wavesTopic << ", amplitudes from " << amplitudesTopic << std::endl;
        }

        void PreUpdate(const gz::sim::UpdateInfo &_info, gz::sim::EntityComponentManager &_ecm) override
        {
            if (!configured)
            {
                return;
            }
            const double t = Seconds(_info.simTime);
            if (!visualOnly && (t - lastAfloatCheck >= 1.0 || t < lastAfloatCheck))
            {
                lastAfloatCheck = t;
                CheckVehiclesAfloat(_ecm, t);
            }

            std::optional<std::pair<double, std::vector<double>>> targets;
            {
                std::lock_guard<std::mutex> lock(mutex);
                targets.swap(pendingAmplitudes);
            }
            if (targets)
            {
                model->SetTargetAmplitudes(targets->second, targets->first, t);
                gzmsg << "[wr2 Ocean] new wave amplitudes, fading over " << targets->first << " s" << std::endl;
            }
            model->Advance(t);
            PublishWaves(t, targets.has_value());

            if (_info.paused || config.windGustStd <= 0 || config.windGustTimeConstant <= 0)
            {
                return;
            }
            // Ornstein-Uhlenbeck gusts on each horizontal axis, same sequence every run for a given seed
            double dt = Seconds(_info.dt);
            double tau = config.windGustTimeConstant;
            double kick = config.windGustStd * std::sqrt(2 * dt / tau);
            gust.X(gust.X() - gust.X() * dt / tau + kick * normal(rng));
            gust.Y(gust.Y() - gust.Y() * dt / tau + kick * normal(rng));
            model->SetWindGust(gust);
        }

    private:
        // Warns once about each vehicle in the water that nothing holds up: a non-static model at or below the surface
        // with no wr2 VehicleHydrodynamics (and no gz Buoyancy system on it, which tags its links with a volume). It
        // falls through the water like a rock, which looks like a physics bug but is a missing plugin: a stale
        // install, a URDF built with physics:=legacy in a wr2 world, or a typo in the plugin block. A model has to be
        // without one for 2 s first, so one whose plugins are still loading isn't flagged
        void CheckVehiclesAfloat(gz::sim::EntityComponentManager &_ecm, double _t)
        {
            std::set<gz::sim::Entity> withHydrodynamics;
            {
                std::lock_guard<std::mutex> lock(HydrodynamicsModelsMutex());
                withHydrodynamics = HydrodynamicsModels();
            }
            _ecm.Each<gz::sim::components::Model, gz::sim::components::ParentEntity>(
                [&](const gz::sim::Entity &_e, const gz::sim::components::Model *,
                    const gz::sim::components::ParentEntity *_parent) -> bool
                {
                    if (_parent->Data() != world || warnedAfloat.count(_e) || withHydrodynamics.count(_e))
                    {
                        unsupportedSince.erase(_e);
                        return true;
                    }
                    auto isStatic = _ecm.Component<gz::sim::components::Static>(_e);
                    if (isStatic && isStatic->Data())
                    {
                        return true;
                    }
                    gz::sim::Model m(_e);
                    auto links = m.Links(_ecm);
                    if (links.empty())
                    {
                        return true;
                    }
                    for (const auto &l : links)
                    {
                        if (_ecm.Component<gz::sim::components::Volume>(l) ||
                            _ecm.Component<gz::sim::components::CenterOfVolume>(l))
                        {
                            return true;  // a gz Buoyancy system pushes on it
                        }
                    }
                    const auto pose = gz::sim::worldPose(_e, _ecm);
                    if (pose.Pos().Z() > model->SurfaceElevation(pose.Pos().X(), pose.Pos().Y(), _t))
                    {
                        unsupportedSince.erase(_e);
                        return true;  // in the air (for now)
                    }
                    auto since = unsupportedSince.emplace(_e, _t).first->second;
                    if (_t - since < 2.0)
                    {
                        return true;
                    }
                    warnedAfloat.insert(_e);
                    gzwarn << "[wr2 Ocean] [" << m.Name(_ecm) << "] is in the water with nothing holding it up: it has no "
                           << "wr2 VehicleHydrodynamics (and no Buoyancy system), so it will sink like a rock. Is its "
                           << "URDF built with physics:=wr2, and the install current?" << std::endl;
                    return true;
                });
        }

        // At waves_rate in sim time, and at least every 0.5 s of wall time so a GUI that connects while the sim
        // is paused (or slow) still gets the sea
        void PublishWaves(double t, bool force)
        {
            auto now = std::chrono::steady_clock::now();
            if (!force && t - lastPublishSim < wavesPeriod && t >= lastPublishSim &&
                now - lastPublishWall < std::chrono::milliseconds(500))
            {
                return;
            }
            lastPublishSim = t;
            lastPublishWall = now;
            gz::msgs::Double_V msg;
            for (double v : wr2_ocean::EncodeWaves(model->Waves(t)))
            {
                msg.add_data(v);
            }
            wavesPub.Publish(msg);
        }

        void OnCurrent(const gz::msgs::Vector3d &_msg)
        {
            model->SetCurrentOverride(gz::msgs::Convert(_msg));
        }

        void OnAmplitudes(const gz::msgs::Double_V &_msg)
        {
            if (_msg.data_size() < 2)
            {
                gzerr << "[wr2 Ocean] wave amplitudes need [fade time, amplitude 0, ...]" << std::endl;
                return;
            }
            std::vector<double> amplitudes(_msg.data().begin() + 1, _msg.data().end());
            std::lock_guard<std::mutex> lock(mutex);
            pendingAmplitudes = std::make_pair(_msg.data(0), amplitudes);
        }

        wr2_ocean::OceanModel *model{&wr2_ocean::OceanModel::Instance()};
        std::unique_ptr<wr2_ocean::OceanModel> ownModel;
        bool visualOnly{false};
        gz::sim::Entity world{gz::sim::kNullEntity};
        double lastAfloatCheck{-1e9};
        std::set<gz::sim::Entity> warnedAfloat;
        std::map<gz::sim::Entity, double> unsupportedSince;
        bool configured{false};
        wr2_ocean::OceanConfig config;

        gz::transport::Node node;
        gz::transport::Node::Publisher wavesPub;
        double wavesPeriod{0.05};
        double lastPublishSim{-1e9};
        std::chrono::steady_clock::time_point lastPublishWall{};

        std::mutex mutex;
        std::optional<std::pair<double, std::vector<double>>> pendingAmplitudes;

        std::mt19937 rng{1};
        std::normal_distribution<double> normal{0.0, 1.0};
        wr2_ocean::Vec3 gust{0, 0, 0};
    };
}

GZ_ADD_PLUGIN(wr2_ocean_physics::Ocean, gz::sim::System, wr2_ocean_physics::Ocean::ISystemConfigure,
              wr2_ocean_physics::Ocean::ISystemPreUpdate)
