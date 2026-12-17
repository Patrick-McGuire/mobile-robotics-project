// wr2 Gps: wave-aware GPS, replaces navsatfix_fix_node.
//
// Takes the gz NavSat sensor's output and publishes it to ROS only while the antenna is out of the water:
//  - the fix drops the moment the antenna goes under the local wave surface
//  - it comes back only after the antenna has been clear for <regain_delay> seconds (real receivers take a moment
//    to reacquire after the water clears off)
// Publishes sensor_msgs/NavSatFix and gps_msgs/GPSFix, the same messages navsatfix_fix_node made.
//
//   <plugin filename="wr2_ocean_physics" name="wr2_ocean_physics::Gps">
//     <link_name>phoenix/gps_sensor</link_name>       <!-- the antenna -->
//     <gz_topic>phoenix/gps_fix_raw</gz_topic>        <!-- the NavSat sensor's topic -->
//     <ros_topic>/phoenix/gps_fix</ros_topic>
//     <ros_topic_ext>/phoenix/gps_fix_ext</ros_topic_ext>
//     <frame_id>phoenix/gps_sensor</frame_id>
//     <regain_delay>1.0</regain_delay>
//     <clearance>0.0</clearance>                     <!-- m the antenna must be above the surface -->
//     <gated>true</gated>                            <!-- false: always publish (ground truth) -->
//   </plugin>

#include <atomic>
#include <cctype>
#include <memory>

#include <gps_msgs/msg/gps_fix.hpp>
#include <gz/common/Console.hh>
#include <gz/msgs/navsat.pb.h>
#include <gz/plugin/RegisterMore.hh>  // ocean_system.cc has Register.hh, one per library
#include <gz/sim/Link.hh>
#include <gz/sim/Model.hh>
#include <gz/sim/System.hh>
#include <gz/sim/Util.hh>
#include <gz/sim/components/Pose.hh>
#include <gz/transport/Node.hh>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/nav_sat_fix.hpp>

#include "wr2_gz_plugins/ocean_physics_common.hh"

namespace wr2_ocean_physics
{
    class Gps : public gz::sim::System, public gz::sim::ISystemConfigure, public gz::sim::ISystemPreUpdate
    {
    public:
        void Configure(const gz::sim::Entity &_entity, const std::shared_ptr<const sdf::Element> &_sdf,
                       gz::sim::EntityComponentManager &_ecm, gz::sim::EventManager &) override
        {
            model = gz::sim::Model(_entity);
            std::string linkName = Param<std::string>(_sdf, "link_name", "");
            link = gz::sim::Link(model.LinkByName(_ecm, linkName));
            if (!link.Valid(_ecm))
            {
                gzerr << "[wr2 Gps] no link [" << linkName << "] in [" << model.Name(_ecm) << "]" << std::endl;
                return;
            }
            gz::sim::enableComponent<gz::sim::components::WorldPose>(_ecm, link.Entity());
            regainDelay = Param(_sdf, "regain_delay", regainDelay);
            clearance = Param(_sdf, "clearance", clearance);
            gated = Param(_sdf, "gated", gated);
            frameId = Param<std::string>(_sdf, "frame_id", linkName);

            if (!rclcpp::ok())
            {
                rclcpp::init(0, nullptr);
            }
            std::string nodeName = Param<std::string>(_sdf, "node_name", "wr2_gps");
            for (auto &c : nodeName)
            {
                if (!std::isalnum(static_cast<unsigned char>(c)))
                {
                    c = '_';
                }
            }
            // in the model's namespace, so several vehicles don't clash
            std::string ns = model.Name(_ecm);
            for (auto &c : ns)
            {
                if (!std::isalnum(static_cast<unsigned char>(c)))
                {
                    c = '_';
                }
            }
            rosNode = std::make_shared<rclcpp::Node>(nodeName, ns);
            fixPub = rosNode->create_publisher<sensor_msgs::msg::NavSatFix>(
                Param<std::string>(_sdf, "ros_topic", "/" + model.Name(_ecm) + "/gps_fix"), 1);
            std::string extTopic = Param<std::string>(_sdf, "ros_topic_ext", "");
            if (!extTopic.empty())
            {
                extPub = rosNode->create_publisher<gps_msgs::msg::GPSFix>(extTopic, 1);
            }

            std::string gzTopic = Param<std::string>(_sdf, "gz_topic", "");
            node.Subscribe(gzTopic, &Gps::OnNavSat, this);
            gzmsg << "[wr2 Gps] " << gzTopic << " -> " << fixPub->get_topic_name()
                  << (gated ? " while the antenna is out of the water" : "") << std::endl;
            valid = true;
        }

        void PreUpdate(const gz::sim::UpdateInfo &_info, gz::sim::EntityComponentManager &_ecm) override
        {
            if (!valid || !gated)
            {
                return;
            }
            auto pose = link.WorldPose(_ecm);
            if (!pose)
            {
                return;
            }
            const double t = Seconds(_info.simTime);
            const auto &ocean = wr2_ocean::OceanModel::Instance();
            bool clear = pose->Pos().Z() > ocean.SurfaceElevation(pose->Pos().X(), pose->Pos().Y(), t) + clearance;
            if (!clear || t < lastWet)
            {
                lastWet = t;
                haveFix = false;
            }
            else if (t - lastWet >= regainDelay)
            {
                haveFix = true;
            }
        }

    private:
        void OnNavSat(const gz::msgs::NavSat &_msg)
        {
            if (gated && !haveFix)
            {
                return;
            }
            sensor_msgs::msg::NavSatFix fix;
            fix.header.stamp.sec = static_cast<int32_t>(_msg.header().stamp().sec());
            fix.header.stamp.nanosec = static_cast<uint32_t>(_msg.header().stamp().nsec());
            fix.header.frame_id = frameId;
            fix.latitude = _msg.latitude_deg();
            fix.longitude = _msg.longitude_deg();
            fix.altitude = _msg.altitude();
            // same as ros_gz_bridge's NavSat conversion
            fix.position_covariance_type = sensor_msgs::msg::NavSatFix::COVARIANCE_TYPE_UNKNOWN;
            fix.status.status = sensor_msgs::msg::NavSatStatus::STATUS_FIX;
            fixPub->publish(fix);

            if (extPub)
            {
                // same fake receiver details navsatfix_fix_node filled in
                gps_msgs::msg::GPSFix ext;
                ext.header = fix.header;
                ext.latitude = fix.latitude;
                ext.longitude = fix.longitude;
                ext.altitude = fix.altitude;
                ext.time = fix.header.stamp.sec;
                ext.status.status = gps_msgs::msg::GPSStatus::STATUS_FIX;
                ext.position_covariance_type = gps_msgs::msg::GPSFix::COVARIANCE_TYPE_UNKNOWN;
                ext.pdop = 1.6;
                ext.hdop = 0.8;
                ext.vdop = 1.1;
                ext.speed = 0.09 / 1.94384001;
                ext.track = 324.5;
                ext.status.satellites_visible = 5;
                ext.status.satellites_used = 4;
                for (int sat = 0; sat < ext.status.satellites_visible; ++sat)
                {
                    ext.status.satellite_visible_prn.push_back(10 + sat);
                    ext.status.satellite_visible_z.push_back(50 + sat);
                    ext.status.satellite_visible_azimuth.push_back(140 + sat);
                    ext.status.satellite_visible_snr.push_back(40 + sat);
                    if (sat < ext.status.satellites_used)
                    {
                        ext.status.satellite_used_prn.push_back(10 + sat);
                    }
                }
                extPub->publish(ext);
            }
        }

        gz::sim::Model model;
        gz::sim::Link link;
        bool valid{false};
        bool gated{true};
        double regainDelay{1.0};
        double clearance{0.0};
        std::string frameId;

        double lastWet{0};
        std::atomic<bool> haveFix{false};

        gz::transport::Node node;
        rclcpp::Node::SharedPtr rosNode;
        rclcpp::Publisher<sensor_msgs::msg::NavSatFix>::SharedPtr fixPub;
        rclcpp::Publisher<gps_msgs::msg::GPSFix>::SharedPtr extPub;
    };
}

GZ_ADD_PLUGIN(wr2_ocean_physics::Gps, gz::sim::System, wr2_ocean_physics::Gps::ISystemConfigure,
              wr2_ocean_physics::Gps::ISystemPreUpdate)
