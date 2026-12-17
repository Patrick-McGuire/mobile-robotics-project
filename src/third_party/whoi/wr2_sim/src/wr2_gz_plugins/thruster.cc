// wr2 Thruster: gz Thruster's command interface (same parameters and topics) against the shared ocean model:
//  - force mode (default): /model/<ns>/joint/<joint>/cmd_thrust, thrust = command, feedback on .../ang_vel
//  - angular velocity mode (<use_angvel_cmd>true): .../cmd_vel, thrust = K_T rho D^4 w|w|, feedback on .../force
//  - thrust fades out as the propeller leaves the water (ventilation), over <wet_span> m (default the prop diameter)
//  - optional propeller torque on the hull: <torque_ratio> m, reaction torque = -torque_ratio * thrust about the axis
//  - optional advance ratio: <alpha_1> <alpha_2> <wake_fraction> give K_T = alpha_1 + alpha_2 J, with J from the
//    axial flow through the water, like gz Thruster, but only when <thrust_coefficient> isn't set
// The propeller joint is spun at the propeller speed so joint states and visuals look right.
// Drop-in for gz-sim-thruster-system: change the plugin filename/name, keep the parameters.

#include <cmath>
#include <mutex>

#include <gz/common/Console.hh>
#include <gz/math/Helpers.hh>
#include <gz/msgs/double.pb.h>
#include <gz/plugin/RegisterMore.hh>  // ocean_system.cc has Register.hh, one per library
#include <gz/sim/Joint.hh>
#include <gz/sim/Link.hh>
#include <gz/sim/Model.hh>
#include <gz/sim/System.hh>
#include <gz/sim/Util.hh>
#include <gz/sim/components/Pose.hh>
#include <gz/sim/components/JointAxis.hh>
#include <gz/sim/components/JointVelocityCmd.hh>
#include <gz/transport/Node.hh>
#include <gz/transport/TopicUtils.hh>

#include "wr2_gz_plugins/ocean_physics_common.hh"

namespace wr2_ocean_physics
{
    using gz::math::Vector3d;

    class Thruster : public gz::sim::System, public gz::sim::ISystemConfigure, public gz::sim::ISystemPreUpdate
    {
    public:
        void Configure(const gz::sim::Entity &_entity, const std::shared_ptr<const sdf::Element> &_sdf,
                       gz::sim::EntityComponentManager &_ecm, gz::sim::EventManager &) override
        {
            model = gz::sim::Model(_entity);
            std::string ns = Param<std::string>(_sdf, "namespace", model.Name(_ecm));
            std::string jointName = Param<std::string>(_sdf, "joint_name", "");
            jointEntity = model.JointByName(_ecm, jointName);
            if (jointEntity == gz::sim::kNullEntity)
            {
                gzerr << "[wr2 Thruster] no joint [" << jointName << "] in [" << model.Name(_ecm) << "]" << std::endl;
                return;
            }
            gz::sim::Joint joint(jointEntity);
            auto childName = joint.ChildLinkName(_ecm);
            auto parentName = joint.ParentLinkName(_ecm);
            propLink = gz::sim::Link(model.LinkByName(_ecm, childName ? *childName : ""));
            hullLink = gz::sim::Link(model.LinkByName(_ecm, parentName ? *parentName : ""));
            if (!propLink.Valid(_ecm))
            {
                gzerr << "[wr2 Thruster] joint [" << jointName << "] has no child link" << std::endl;
                return;
            }
            propLink.EnableVelocityChecks(_ecm, true);
            gz::sim::enableComponent<gz::sim::components::WorldPose>(_ecm, propLink.Entity());
            auto axis = _ecm.Component<gz::sim::components::JointAxis>(jointEntity);
            if (axis)
            {
                jointAxis = axis->Data().Xyz();
                jointAxis.Normalize();
            }

            diameter = Param(_sdf, "propeller_diameter", diameter);
            wetSpan = Param(_sdf, "wet_span", diameter);
            cmdMax = Param(_sdf, "max_thrust_cmd", cmdMax);
            cmdMin = Param(_sdf, "min_thrust_cmd", cmdMin);
            angVelMode = Param(_sdf, "use_angvel_cmd", false);
            torqueRatio = Param(_sdf, "torque_ratio", 0.0);
            if (_sdf->HasElement("thrust_coefficient"))
            {
                thrustCoefficient = _sdf->Get<double>("thrust_coefficient");
            }
            else
            {
                useAdvanceRatio = true;
                alpha1 = Param(_sdf, "alpha_1", 1.0);
                alpha2 = Param(_sdf, "alpha_2", 0.0);
                wakeFraction = Param(_sdf, "wake_fraction", 0.2);
                thrustCoefficient = alpha1;
            }

            std::string base = "/model/" + ns + "/joint/" + jointName;
            std::string cmdTopic = gz::transport::TopicUtils::AsValidTopic(base + (angVelMode ? "/cmd_vel" : "/cmd_thrust"));
            std::string feedbackTopic = gz::transport::TopicUtils::AsValidTopic(base + (angVelMode ? "/force" : "/ang_vel"));
            node.Subscribe(cmdTopic, &Thruster::OnCmd, this);
            feedbackPub = node.Advertise<gz::msgs::Double>(feedbackTopic);
            gzmsg << "[wr2 Thruster] listening to " << cmdTopic << std::endl;
            valid = true;
        }

        void PreUpdate(const gz::sim::UpdateInfo &_info, gz::sim::EntityComponentManager &_ecm) override
        {
            if (_info.paused || !valid)
            {
                return;
            }
            auto pose = propLink.WorldPose(_ecm);
            auto linVel = propLink.WorldLinearVelocity(_ecm);
            if (!pose || !linVel)
            {
                return;
            }
            const double t = Seconds(_info.simTime);
            const auto &ocean = wr2_ocean::OceanModel::Instance();
            const double rho = ocean.WaterDensity();
            const Vector3d axisWorld = pose->Rot().RotateVector(jointAxis);

            double cmd;
            {
                std::lock_guard<std::mutex> lock(mutex);
                cmd = command;
            }
            double kt = thrustCoefficient;
            double thrust, omega;
            if (angVelMode)
            {
                omega = cmd;
                if (useAdvanceRatio && std::abs(omega) > 1e-6)
                {
                    double inflow = (*linVel - ocean.WaterVelocity(pose->Pos(), t)).Dot(axisWorld);
                    kt = alpha1 + alpha2 * ((1 - wakeFraction) * inflow) / (omega * diameter);
                }
                thrust = kt * std::pow(diameter, 4) * omega * std::abs(omega) * rho;
            }
            else
            {
                thrust = cmd;
                double denom = kt * std::pow(diameter, 4) * rho;
                omega = denom > 0 ? std::copysign(std::sqrt(std::abs(thrust) / denom), thrust) : 0.0;
            }

            // ventilation: no thrust once the prop is out of the water
            const double wet = Wetness(ocean, pose->Pos(), t, wetSpan);
            const double applied = thrust * wet;
            if (applied != 0)
            {
                propLink.AddWorldWrench(_ecm, axisWorld * applied, Vector3d::Zero);
                if (torqueRatio != 0 && hullLink.Valid(_ecm))
                {
                    hullLink.AddWorldWrench(_ecm, Vector3d::Zero, -axisWorld * torqueRatio * applied);
                }
            }

            // spin the prop so joint states and visuals show it turning
            auto velCmd = _ecm.Component<gz::sim::components::JointVelocityCmd>(jointEntity);
            if (velCmd)
            {
                velCmd->Data() = {omega};
            }
            else
            {
                _ecm.CreateComponent(jointEntity, gz::sim::components::JointVelocityCmd({omega}));
            }

            if (t - lastFeedback >= 0.02 || t < lastFeedback)
            {
                lastFeedback = t;
                gz::msgs::Double fb;
                fb.set_data(angVelMode ? applied : omega);
                feedbackPub.Publish(fb);
            }
        }

    private:
        void OnCmd(const gz::msgs::Double &_msg)
        {
            std::lock_guard<std::mutex> lock(mutex);
            command = gz::math::clamp(gz::math::fixnan(_msg.data()), cmdMin, cmdMax);
        }

        gz::sim::Model model;
        gz::sim::Entity jointEntity{gz::sim::kNullEntity};
        gz::sim::Link propLink, hullLink;
        Vector3d jointAxis{1, 0, 0};
        bool valid{false};

        // gz Thruster defaults
        double thrustCoefficient{1.0};
        double diameter{0.02};
        double cmdMax{1000}, cmdMin{-1000};
        bool angVelMode{false};
        bool useAdvanceRatio{false};
        double alpha1{1.0}, alpha2{0.0}, wakeFraction{0.2};
        double wetSpan{0.02};
        double torqueRatio{0.0};

        std::mutex mutex;
        double command{0.0};
        gz::transport::Node node;
        gz::transport::Node::Publisher feedbackPub;
        double lastFeedback{-1};
    };
}

GZ_ADD_PLUGIN(wr2_ocean_physics::Thruster, gz::sim::System, wr2_ocean_physics::Thruster::ISystemConfigure,
              wr2_ocean_physics::Thruster::ISystemPreUpdate)
