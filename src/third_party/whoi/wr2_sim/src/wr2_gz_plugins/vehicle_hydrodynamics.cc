// wr2 VehicleHydrodynamics: hull buoyancy, wave and wind forces, and hull damping, all against the shared ocean model.
//
// Replaces gz Hydrodynamics (same coefficient names and math) and the world Buoyancy system for one vehicle:
//  - Buoyancy and wave forces from integrating water pressure over the hull mesh, cut at the local wave surface
//  - Damping, added mass and Coriolis (Fossen, as gz Hydrodynamics) on the velocity relative to the local water
//    (current + wave orbital velocity), scaled by how much of the hull is wet, so they fade out of the water
//  - Wind drag on the parts of the hull above the water
//
//   <plugin filename="wr2_ocean_physics" name="wr2_ocean_physics::VehicleHydrodynamics">
//     <link_name>base_link</link_name>
//     <hull>                                   <!-- one or more shapes, in the link frame -->
//       <cylinder><radius>0.095</radius><length>1.76</length><pose>0.98 0 0 0 1.5708 0</pose></cylinder>
//       <box><size>0.4 0.25 0.2</size><pose>0 0 0 0 0 0</pose></box>
//       <mesh><uri>model://pkg/meshes/hull.stl</uri><scale>1 1 1</scale><pose>0 0 0 0 0 0</pose></mesh>
//       <max_edge>0.2</max_edge>              <!-- m, triangles are split to at most this -->
//     </hull>
//     <xUabsU>-100</xUabsU> ...              <!-- same names as gz Hydrodynamics -->
//     <wind_drag_coefficient>1.0</wind_drag_coefficient>
//     <scale_damping_with_wetness>true</scale_damping_with_wetness>
//     <reference_wet_fraction>1.0</reference_wet_fraction>
//     <added_mass_in_physics>false</added_mass_in_physics>
//     <damping_frame>body</damping_frame>    <!-- or heading, for surface vessels -->
//     <damping_point>origin</damping_point>  <!-- or "x y z" in the link frame, or wet_centroid -->
//   </plugin>
//
// Added mass (the *Dot* coefficients): by default applied explicitly from the last step's acceleration, like gz
// Hydrodynamics, which goes unstable once the added mass on an axis exceeds the vehicle's own mass or inertia (heave
// and sway on a surface vessel, heave on a long AUV about an end origin). With <added_mass_in_physics> the physics
// engine carries it instead, implicitly, stable at any size: the link's inertial has to hold it as its SDF
// <fluid_added_mass> (about the link origin). From xacro, use the fluid_added_mass macro (wr2_sim sim_macros.xacro)
// and spawn with spawn_urdf.launch. That's a workaround for the xacro -> URDF -> SDF pipeline: URDF can't put
// <fluid_added_mass> inside the inertial, the converter leaves it on the link where the physics ignores it, and
// urdf_spawner.py moves it into the inertial at spawn (spawned any other way, it's lost, and this plugin logs an
// error). It stays even out of the water (a vehicle in the air falls at g m / (m + added mass)),
// which only matters for vehicles that leave the water. The engine also gives its Coriolis terms, so the plugin adds
// none then. The engine treats the added mass as if the hull were deep in the fluid, with the full Munk coupling
// into surge. That needs the hull lift that balances it: in yaw, give the hull its maneuvering derivatives (N_uv
// etc., e.g. Clarke's); in heave/pitch the hull model has no such lift, so leave the heave/roll/pitch added mass out
// of the physics for surface vessels (with it, the BlueBoat pitched bow up and flipped at 2.4 m/s).
// The engine treats the water as still: its added mass reacts to the vehicle's own acceleration and its Munk and
// Coriolis terms use the vehicle's own velocity. In waves and current they should act on the motion relative to the
// water, so the plugin adds the difference (<added_mass_relative_to_water>, on by default): Ma * (the water's
// acceleration in the body frame) + C_A(v - v_water) (v - v_water) - C_A(v) v. It's velocities and the wave model
// only, not the vehicle's acceleration, so it stays stable; in still water it's zero. Without it the waves' orbital
// sway at 2 m/s made a Munk yaw moment (15 N m peaks) that the BlueBoat's heading control couldn't hold.
//
// Damping scales with (wet fraction of the hull area) / <reference_wet_fraction>: the coefficients hold at that wet
// fraction. 1 (the default) is right for a submarine whose coefficients are for it fully submerged. For a surface
// vessel set it to the wet fraction floating at rest (element 0 of the stats topic), so its coefficients hold at
// its normal draft and grow as it's pushed under.
//
// <damping_frame>: the coefficients act on the velocity relative to the water in the body frame (the default, right for
// a submerged vehicle, where a pitched hull does see cross flow), or in the heading frame (yaw only) for surface
// vessels: their heave/roll/pitch damping stands for radiation damping of the vertical motion, and in the body frame
// forward speed on a pitched hull reads as heave velocity and the heave damping becomes a lift that pitches the bow
// up further (the BlueBoat trimmed 20 deg bow up at 3 m/s).
//
// <damping_point>: where the coefficients' velocity is taken and their force applied (moments about it): the link
// origin (default, as gz Hydrodynamics), a fixed point in the link frame (e.g. the center of buoyancy, so heave
// damping doesn't turn into a pitch moment on a vehicle whose origin is at one end), or wet_centroid, the centroid of
// the hull's wet surface (surface vessels: drag acts on the wetted hull, below the CG, not at a deck-level origin;
// at the origin the BlueBoat's own drag pitched its bow up).
//
// Stats on /model/<model>/hydrodynamics/stats (gz Double_V, 10 Hz):
//   [wet fraction, displaced volume m^3, surface height above the link origin m, speed through the water m/s,
//    wind force N]

#include <array>
#include <cmath>
#include <map>
#include <sstream>
#include <string>

#include <gz/common/Console.hh>
#include <gz/common/Mesh.hh>
#include <gz/common/MeshManager.hh>
#include <gz/common/SubMesh.hh>
#include <gz/common/Util.hh>
#include <gz/msgs/double_v.pb.h>
#include <gz/plugin/RegisterMore.hh>  // ocean_system.cc has Register.hh, one per library
#include <gz/sim/Link.hh>
#include <gz/sim/Model.hh>
#include <gz/sim/System.hh>
#include <gz/sim/Util.hh>
#include <gz/sim/components/Pose.hh>
#include <gz/sim/components/CenterOfVolume.hh>
#include <gz/sim/components/Inertial.hh>
#include <gz/sim/components/Volume.hh>
#include <gz/transport/Node.hh>

#include "wr2_gz_plugins/ocean_physics_common.hh"
#include "wr2_ocean/hull.hh"

namespace wr2_ocean_physics
{
    using wr2_ocean::Vec3;

    class VehicleHydrodynamics : public gz::sim::System,
                                 public gz::sim::ISystemConfigure,
                                 public gz::sim::ISystemPreUpdate
    {
    public:
        ~VehicleHydrodynamics() override
        {
            std::lock_guard<std::mutex> lock(HydrodynamicsModelsMutex());
            HydrodynamicsModels().erase(model.Entity());
        }

        void Configure(const gz::sim::Entity &_entity, const std::shared_ptr<const sdf::Element> &_sdf,
                       gz::sim::EntityComponentManager &_ecm, gz::sim::EventManager &) override
        {
            model = gz::sim::Model(_entity);
            std::string linkName = Param<std::string>(_sdf, "link_name", "base_link");
            link = gz::sim::Link(model.LinkByName(_ecm, linkName));
            if (!link.Valid(_ecm))
            {
                gzerr << "[wr2 VehicleHydrodynamics] no link [" << linkName << "] in [" << model.Name(_ecm) << "]"
                      << std::endl;
                return;
            }
            link.EnableVelocityChecks(_ecm, true);
            gz::sim::enableComponent<gz::sim::components::WorldPose>(_ecm, link.Entity());
            {
                std::lock_guard<std::mutex> lock(HydrodynamicsModelsMutex());
                HydrodynamicsModels().insert(model.Entity());
            }

            ReadCoefficients(_sdf);
            if (hasAddedMass && !disableAddedMass && Param<bool>(_sdf, "added_mass_in_physics", false))
            {
                CheckAddedMassInPhysics(_ecm);
            }
            windDragCoefficient = Param<double>(_sdf, "wind_drag_coefficient", 1.0);
            scaleWithWetness = Param<bool>(_sdf, "scale_damping_with_wetness", true);
            referenceWetFraction = Param<double>(_sdf, "reference_wet_fraction", 1.0);
            if (referenceWetFraction <= 0)
            {
                referenceWetFraction = 1.0;
            }

            if (_sdf->HasElement("hull"))
            {
                BuildHull(_sdf->FindElement("hull"));
            }
            if (hull.Triangles().empty())
            {
                gzwarn << "[wr2 VehicleHydrodynamics] [" << model.Name(_ecm) << "] has no <hull>, so no buoyancy "
                       << "or wave forces, and damping won't fade out of the water" << std::endl;
            }
            else
            {
                gzmsg << "[wr2 VehicleHydrodynamics] [" << model.Name(_ecm) << "] hull: " << hull.Triangles().size()
                      << " triangles, " << hull.Volume() << " m^3" << (hull.Closed() ? "" : " (not closed!)")
                      << std::endl;
                if (!hull.Closed())
                {
                    gzwarn << "[wr2 VehicleHydrodynamics] [" << model.Name(_ecm) << "]'s hull isn't a closed surface "
                           << "(holes, or faces that don't meet), so its volume and buoyancy are wrong" << std::endl;
                }
                if (!hull.Closed())
                {
                    gzwarn << "[wr2 VehicleHydrodynamics] the hull mesh isn't closed, buoyancy will be wrong" << std::endl;
                }
            }

            statsTopic = Param<std::string>(_sdf, "stats_topic", "/model/" + model.Name(_ecm) + "/hydrodynamics/stats");
            statsPub = node.Advertise<gz::msgs::Double_V>(statsTopic);
        }

        void PreUpdate(const gz::sim::UpdateInfo &_info, gz::sim::EntityComponentManager &_ecm) override
        {
            if (_info.paused || !link.Valid(_ecm))
            {
                return;
            }
            // The world Buoyancy system tags the links it pushes on. Don't double it.
            if (!checkedForBuoyancySystem && _info.iterations > 2)
            {
                checkedForBuoyancySystem = true;
                if (!(_ecm.Component<gz::sim::components::Volume>(link.Entity()) ||
                      _ecm.Component<gz::sim::components::CenterOfVolume>(link.Entity())))
                {
                    CheckBuoyancy(_ecm);
                }
                if (_ecm.Component<gz::sim::components::Volume>(link.Entity()) ||
                    _ecm.Component<gz::sim::components::CenterOfVolume>(link.Entity()))
                {
                    buoyancyFromWorld = true;
                    gzwarn << "[wr2 VehicleHydrodynamics] a world Buoyancy system is also acting on ["
                           << model.Name(_ecm) << "], so its hull buoyancy and wave forces are off. Remove the "
                           << "Buoyancy system from the world (the wr2 worlds don't have one)." << std::endl;
                }
            }

            auto pose = link.WorldPose(_ecm);
            auto linVel = link.WorldLinearVelocity(_ecm);
            auto angVel = link.WorldAngularVelocity(_ecm);
            if (!pose || !linVel || !angVel)
            {
                return;
            }
            const double t = Seconds(_info.simTime);
            const auto &ocean = wr2_ocean::OceanModel::Instance();

            Vec3 force = Vec3::Zero, torque = Vec3::Zero;
            wr2_ocean::HullForces hf;
            double wetness = 1.0;
            Vec3 samplePoint = pose->Pos();
            if (!hull.Triangles().empty())
            {
                hf = wr2_ocean::ComputeHullForces(hull, *pose, *linVel, *angVel, ocean, t, windDragCoefficient);
                if (!buoyancyFromWorld)
                {
                    force += hf.force;
                    torque += hf.torque;
                }
                force += hf.windForce;
                torque += hf.windTorque;
                wetness = scaleWithWetness ? hf.wetFraction / referenceWetFraction : 1.0;
                samplePoint = hf.wetArea > 0 ? hf.wetCentroid : pose->Pos();
            }

            // Damping etc. on the velocity relative to the water around the hull, like gz Hydrodynamics
            Vec3 water = ocean.WaterVelocity(samplePoint, t);
            // body frame, or for surface vessels the heading frame (yaw only), so pitch and roll don't turn forward
            // speed into heave/sway velocity (heave damping stands for radiation damping of vertical motion)
            const gz::math::Quaterniond frame = headingFrame ? gz::math::Quaterniond(0, 0, pose->Rot().Yaw()) : pose->Rot();
            // where the damping acts: the link origin, a point on the link, or the wet part of the hull's centroid
            Vec3 point = pose->Pos();
            if (dampingAtWetCentroid && hf.wetArea > 0)
            {
                point = hf.wetCentroid;
            }
            else if (!dampingAtWetCentroid)
            {
                point = pose->CoordPositionAdd(dampingPoint);
            }
            const Vec3 arm = point - pose->Pos();
            Vec3 relLin = frame.Inverse() * (*linVel + angVel->Cross(arm) - water);
            Vec3 relAng = frame.Inverse() * (*angVel);
            std::array<double, 6> state{relLin.X(), relLin.Y(), relLin.Z(), relAng.X(), relAng.Y(), relAng.Z()};

            std::array<double, 6> body{0, 0, 0, 0, 0, 0};
            if (wetness > 0)
            {
                // applied = +(linear + quadAbs |s_k| + quad s_k) s_j  (gz Hydrodynamics: -(Dmat s) with Dmat = -coeff)
                for (int i = 0; i < 6; ++i)
                {
                    for (int j = 0; j < 6; ++j)
                    {
                        double coeff = linear[i * 6 + j];
                        for (int k = 0; k < 6; ++k)
                        {
                            coeff += quadAbs[i * 36 + j * 6 + k] * std::abs(state[k]) + quad[i * 36 + j * 6 + k] * state[k];
                        }
                        body[i] += coeff * state[j];
                    }
                }
                double dt = Seconds(_info.dt);
                if (hasAddedMass && !disableAddedMass && !addedMassInPhysics && dt > 0 && havePrevState)
                {
                    // applied = +Ma * stateDot (Fossen signs: Ma is negative), as gz Hydrodynamics
                    for (int i = 0; i < 6; ++i)
                    {
                        for (int j = 0; j < 6; ++j)
                        {
                            body[i] += addedMass[i * 6 + j] * (state[j] - prevState[j]) / dt;
                        }
                    }
                }
                // With the added mass in the physics, the engine's own rigid body dynamics already give its Coriolis
                // and centripetal terms (the Munk moment among them): adding them here too doubles them
                if (hasAddedMass && !disableCoriolis && !addedMassInPhysics)
                {
                    auto c = CoriolisTimesState(state);
                    for (int i = 0; i < 6; ++i)
                    {
                        body[i] += c[i];
                    }
                }
                for (auto &b : body)
                {
                    b *= wetness;
                }
            }
            prevState = state;
            havePrevState = true;

            const Vec3 dampingForce = frame * Vec3(body[0], body[1], body[2]);
            force += dampingForce;
            torque += frame * Vec3(body[3], body[4], body[5]) + arm.Cross(dampingForce);

            // The physics' added mass as if the water moved with the waves and current, not stood still (see the top)
            if (addedMassInPhysics && addedMassRelativeToWater)
            {
                const gz::math::Quaterniond R = pose->Rot();
                const Vec3 v = R.Inverse() * (*linVel), w = R.Inverse() * (*angVel);
                const Vec3 vWater = R.Inverse() * water;
                // the water's velocity seen from the turning body frame changes by its acceleration and the turn
                const Vec3 aWater = R.Inverse() * ocean.WaveAcceleration(samplePoint, t) - w.Cross(vWater);
                if (vWater != Vec3::Zero || aWater != Vec3::Zero)
                {
                    const auto still = AddedMassCoriolis(physicsAddedMass, {v.X(), v.Y(), v.Z(), w.X(), w.Y(), w.Z()});
                    const Vec3 vr = v - vWater;
                    const auto moving = AddedMassCoriolis(physicsAddedMass, {vr.X(), vr.Y(), vr.Z(), w.X(), w.Y(), w.Z()});
                    const double a[6] = {aWater.X(), aWater.Y(), aWater.Z(), 0, 0, 0};
                    double c[6];
                    for (int i = 0; i < 6; ++i)
                    {
                        c[i] = moving[i] - still[i];
                        for (int j = 0; j < 6; ++j)
                        {
                            c[i] += physicsAddedMass[i * 6 + j] * a[j];
                        }
                    }
                    force += R * Vec3(c[0], c[1], c[2]);
                    torque += R * Vec3(c[3], c[4], c[5]);
                }
            }
            link.AddWorldWrench(_ecm, force, torque);

            if (t - lastStatsTime >= 0.1 || t < lastStatsTime)
            {
                lastStatsTime = t;
                gz::msgs::Double_V stats;
                // wet fraction, displaced volume, surface height above the link, relative speed, wind force
                stats.add_data(hf.wetFraction);
                stats.add_data(hf.displacedVolume);
                stats.add_data(ocean.SurfaceElevation(pose->Pos().X(), pose->Pos().Y(), t) - pose->Pos().Z());
                stats.add_data(relLin.Length());
                stats.add_data(hf.windForce.Length());
                statsPub.Publish(stats);
            }
        }

    private:
        void ReadCoefficients(const std::shared_ptr<const sdf::Element> &_sdf)
        {
            // SNAME names, as gz Hydrodynamics: force/moment x y z k m n, velocity U V W P Q R
            const char moments[] = "xyzkmn";
            const char vels[] = "UVWPQR";
            for (int i = 0; i < 6; ++i)
            {
                for (int j = 0; j < 6; ++j)
                {
                    std::string prefix = {moments[i], vels[j]};
                    linear[i * 6 + j] = Param<double>(_sdf, prefix, 0.0);
                    double am = Param<double>(_sdf, std::string{moments[i]} + "Dot" + vels[j], 0.0);
                    addedMass[i * 6 + j] = am;
                    hasAddedMass = hasAddedMass || am != 0;
                    for (int k = 0; k < 6; ++k)
                    {
                        quadAbs[i * 36 + j * 6 + k] = Param<double>(_sdf, prefix + "abs" + vels[k], 0.0);
                        quad[i * 36 + j * 6 + k] = Param<double>(_sdf, prefix + vels[k], 0.0);
                    }
                }
            }
            disableCoriolis = Param<bool>(_sdf, "disable_coriolis", false);
            headingFrame = Param<std::string>(_sdf, "damping_frame", "body") == "heading";
            std::string dp = Param<std::string>(_sdf, "damping_point", "origin");
            if (dp == "wet_centroid")
            {
                dampingAtWetCentroid = true;
            }
            else if (dp != "origin")
            {
                std::istringstream in(dp);
                double x = 0, y = 0, z = 0;
                in >> x >> y >> z;
                dampingPoint = Vec3(x, y, z);
            }
            disableAddedMass = Param<bool>(_sdf, "disable_added_mass", false);
            addedMassRelativeToWater = Param<bool>(_sdf, "added_mass_relative_to_water", true);
            if (hasAddedMass && !disableAddedMass && !Param<bool>(_sdf, "added_mass_in_physics", false))
            {
                gzwarn << "[wr2 VehicleHydrodynamics] added mass is applied explicitly from the last step's "
                       << "acceleration, like gz Hydrodynamics. It goes unstable when added mass exceeds the "
                       << "vehicle's mass or inertia on an axis." << std::endl;
            }
        }

        // Whether the hull can hold the whole model up at all (all its links, props included): warns if it can't
        void CheckBuoyancy(gz::sim::EntityComponentManager &_ecm)
        {
            if (hull.Triangles().empty())
            {
                return;  // warned about in Configure
            }
            const std::string name = model.Name(_ecm);
            const double rho = wr2_ocean::OceanModel::Instance().WaterDensity();
            if (hull.Volume() <= 0)
            {
                gzwarn << "[wr2 VehicleHydrodynamics] [" << name << "]'s hull encloses no volume (" << hull.Volume()
                       << " m^3), so it has no buoyancy: are its faces inside out, or is it flat?" << std::endl;
                return;
            }
            double mass = 0;
            for (const auto &l : model.Links(_ecm))
            {
                if (auto inertial = _ecm.Component<gz::sim::components::Inertial>(l))
                {
                    mass += inertial->Data().MassMatrix().Mass();
                }
            }
            const double afloat = rho * hull.Volume();
            if (mass > afloat)
            {
                gzwarn << "[wr2 VehicleHydrodynamics] [" << name << "] weighs " << mass << " kg, but its hull displaces "
                       << "only " << afloat << " kg of water fully submerged, so it sinks (" << mass - afloat
                       << " kg heavy). Check the hull's size (a mesh in mm needs a 0.001 scale) and the masses"
                       << std::endl;
            }
        }

        // The physics carries the added mass if the link's inertial has it (from the model's <fluid_added_mass>). It has
        // to be there when the physics builds the link, so it comes from the model, not from here
        void CheckAddedMassInPhysics(gz::sim::EntityComponentManager &_ecm)
        {
            auto inertial = _ecm.Component<gz::sim::components::Inertial>(link.Entity());
            if (!inertial || !inertial->Data().FluidAddedMass().has_value())
            {
                gzerr << "[wr2 VehicleHydrodynamics] added_mass_in_physics is set, but [" << link.Name(_ecm).value_or("")
                      << "] has no fluid added mass in its inertial. From xacro, give it one with the fluid_added_mass "
                      << "macro and spawn with wr2_sim's spawn_urdf.launch: URDF can't put it in the inertial, so its "
                      << "urdf_spawner.py moves it there (spawned any other way, e.g. ros_gz_sim create -topic "
                      << "robot_description, it's dropped). Applying the added mass explicitly instead" << std::endl;
                return;
            }
            const auto &ma = *inertial->Data().FluidAddedMass();
            addedMassInPhysics = true;
            for (int i = 0; i < 6; ++i)
            {
                for (int j = 0; j < 6; ++j)
                {
                    physicsAddedMass[i * 6 + j] = ma(i, j);
                }
            }
            gzmsg << "[wr2 VehicleHydrodynamics] added mass is in the physics (diagonal " << ma(0, 0) << " " << ma(1, 1)
                  << " " << ma(2, 2) << " " << ma(3, 3) << " " << ma(4, 4) << " " << ma(5, 5) << ")" << std::endl;
        }

        // The Coriolis and centripetal force of an added mass Ma (positive, as the physics holds it) on a body moving at
        // nu = (v, w) in the body frame, from Kirchhoff's equations: with (P, L) = Ma nu, force -w x P, moment
        // -(w x L + v x P). Its yaw part is the Munk moment -(Ma_yy - Ma_xx) u v
        std::array<double, 6> AddedMassCoriolis(const std::array<double, 36> &_ma, const std::array<double, 6> &_nu) const
        {
            double m[6] = {};
            for (int i = 0; i < 6; ++i)
            {
                for (int j = 0; j < 6; ++j)
                {
                    m[i] += _ma[i * 6 + j] * _nu[j];
                }
            }
            const Vec3 v(_nu[0], _nu[1], _nu[2]), w(_nu[3], _nu[4], _nu[5]), P(m[0], m[1], m[2]), L(m[3], m[4], m[5]);
            const Vec3 f = -w.Cross(P), n = -(w.Cross(L) + v.Cross(P));
            return {f.X(), f.Y(), f.Z(), n.X(), n.Y(), n.Z()};
        }

        // gz Hydrodynamics' buildCoriolisMatrix (diagonal added mass only), times the state, applied with + sign
        std::array<double, 6> CoriolisTimesState(const std::array<double, 6> &s,
                                                 std::array<bool, 6> use = {true, true, true, true, true, true}) const
        {
            auto Ma = [&](int i) { return use[i] ? addedMass[i * 6 + i] : 0.0; };
            double C[6][6] = {};
            C[0][4] = -Ma(2) * s[2]; C[0][5] = Ma(1) * s[1];
            C[1][3] = Ma(2) * s[2];  C[1][5] = -Ma(0) * s[0];
            C[2][3] = -Ma(1) * s[1]; C[2][4] = Ma(0) * s[0];
            C[3][1] = -Ma(2) * s[2]; C[3][2] = Ma(1) * s[1]; C[3][4] = -Ma(5) * s[5]; C[3][5] = Ma(4) * s[4];
            C[4][0] = Ma(2) * s[2];  C[4][2] = -Ma(0) * s[0]; C[4][3] = Ma(5) * s[5]; C[4][5] = -Ma(3) * s[3];
            C[5][0] = -Ma(1) * s[1]; C[5][1] = Ma(0) * s[0]; C[5][3] = -Ma(4) * s[4]; C[5][4] = Ma(3) * s[3];
            std::array<double, 6> out{};
            for (int i = 0; i < 6; ++i)
            {
                for (int j = 0; j < 6; ++j)
                {
                    out[i] += C[i][j] * s[j];
                }
            }
            return out;
        }

        void BuildHull(const sdf::ElementConstPtr &hullElem)
        {
            using wr2_ocean::HullMesh;
            double maxEdge = hullElem->Get<double>("max_edge", 0.2).first;
            HullMesh combined;
            bool any = false;
            auto add = [&](const HullMesh &m) {
                if (!any)
                {
                    combined = m;
                    any = true;
                }
                else
                {
                    combined.Append(m);
                }
            };
            for (auto e = hullElem->GetFirstElement(); e; e = e->GetNextElement())
            {
                const std::string type = e->GetName();
                gz::math::Pose3d pose = e->Get<gz::math::Pose3d>("pose", gz::math::Pose3d::Zero).first;
                if (type == "cylinder")
                {
                    add(HullMesh::Cylinder(e->Get<double>("radius", 0.1).first, e->Get<double>("length", 1.0).first,
                                           pose, e->Get<int>("segments", 16).first, maxEdge));
                }
                else if (type == "box")
                {
                    add(HullMesh::Box(e->Get<gz::math::Vector3d>("size", Vec3::One).first, pose));
                }
                else if (type == "mesh")
                {
                    std::string uri = e->Get<std::string>("uri", "").first;
                    auto m = LoadMesh(uri, e->Get<gz::math::Vector3d>("scale", Vec3::One).first, pose);
                    if (m)
                    {
                        add(*m);
                    }
                }
            }
            if (any)
            {
                combined.Subdivide(maxEdge);
                hull = combined;
            }
        }

        std::optional<wr2_ocean::HullMesh> LoadMesh(const std::string &uri, const Vec3 &scale,
                                                    const gz::math::Pose3d &pose)
        {
            std::string path = gz::common::findFile(uri);
            const gz::common::Mesh *mesh = path.empty() ? nullptr : gz::common::MeshManager::Instance()->Load(path);
            if (!mesh)
            {
                gzerr << "[wr2 VehicleHydrodynamics] can't load hull mesh [" << uri << "]" << std::endl;
                return std::nullopt;
            }
            // STL and friends repeat vertices per triangle, weld them so the mesh can be checked for being closed
            std::vector<Vec3> verts;
            std::vector<std::array<uint32_t, 3>> tris;
            std::map<std::array<long long, 3>, uint32_t> weld;
            auto vertexIndex = [&](const gz::math::Vector3d &v) {
                std::array<long long, 3> key{std::llround(v.X() * 1e6), std::llround(v.Y() * 1e6), std::llround(v.Z() * 1e6)};
                auto it = weld.find(key);
                if (it != weld.end())
                {
                    return it->second;
                }
                uint32_t idx = verts.size();
                verts.push_back(v);
                weld[key] = idx;
                return idx;
            };
            for (unsigned int s = 0; s < mesh->SubMeshCount(); ++s)
            {
                auto sub = mesh->SubMeshByIndex(s).lock();
                if (!sub)
                {
                    continue;
                }
                for (unsigned int i = 0; i + 2 < sub->IndexCount(); i += 3)
                {
                    uint32_t a = vertexIndex(sub->Vertex(sub->Index(i)));
                    uint32_t b = vertexIndex(sub->Vertex(sub->Index(i + 1)));
                    uint32_t c = vertexIndex(sub->Vertex(sub->Index(i + 2)));
                    if (a != b && b != c && a != c)
                    {
                        tris.push_back({a, b, c});
                    }
                }
            }
            return wr2_ocean::HullMesh::FromTriangles(verts, tris, pose, scale);
        }

        gz::sim::Model model;
        gz::sim::Link link;
        wr2_ocean::HullMesh hull;
        double windDragCoefficient{1.0};
        bool scaleWithWetness{true};
        double referenceWetFraction{1.0};
        bool checkedForBuoyancySystem{false};
        bool buoyancyFromWorld{false};

        std::array<double, 36> linear{};
        std::array<double, 216> quadAbs{};
        std::array<double, 216> quad{};
        std::array<double, 36> addedMass{};
        bool hasAddedMass{false};
        bool addedMassInPhysics{false};
        bool addedMassRelativeToWater{true};
        std::array<double, 36> physicsAddedMass{};  // the link inertial's fluid added mass (positive), about its origin
        bool headingFrame{false};
        bool dampingAtWetCentroid{false};
        Vec3 dampingPoint{0, 0, 0};
        bool disableCoriolis{false};
        bool disableAddedMass{false};
        std::array<double, 6> prevState{};
        bool havePrevState{false};

        gz::transport::Node node;
        gz::transport::Node::Publisher statsPub;
        std::string statsTopic;
        double lastStatsTime{-1};
    };
}

GZ_ADD_PLUGIN(wr2_ocean_physics::VehicleHydrodynamics, gz::sim::System,
              wr2_ocean_physics::VehicleHydrodynamics::ISystemConfigure,
              wr2_ocean_physics::VehicleHydrodynamics::ISystemPreUpdate)
