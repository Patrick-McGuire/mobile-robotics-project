import math

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node


def yaw_from_quaternion(x, y, z, w):
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class NoisyGPS(Node):
    def __init__(self):
        super().__init__("noisy_gps")
        name = self.declare_parameter("robot_name", "blueboat").value
        self.sigma = self.declare_parameter("sigma", 5.0).value          # position noise std, m
        self.yaw_sigma = self.declare_parameter("yaw_sigma", 0.15).value  # heading noise std, rad

        self.rng = np.random.default_rng()

        self.pub = self.create_publisher(Odometry, "/noisy_gps", 10)
        self.create_subscription(Odometry, f"/{name}/gazebo/odometry", self.odom_callback, 10)

    def odom_callback(self, msg):
        q = msg.pose.pose.orientation
        yaw = yaw_from_quaternion(q.x, q.y, q.z, q.w)
        noisy_yaw = yaw + self.rng.normal(0, self.yaw_sigma)

        out = Odometry()
        out.header = msg.header
        out.child_frame_id = msg.child_frame_id
        out.pose.pose.position.x = msg.pose.pose.position.x + self.rng.normal(0, self.sigma)
        out.pose.pose.position.y = msg.pose.pose.position.y + self.rng.normal(0, self.sigma)
        out.pose.pose.position.z = msg.pose.pose.position.z
        out.pose.pose.orientation.z = math.sin(noisy_yaw / 2.0)
        out.pose.pose.orientation.w = math.cos(noisy_yaw / 2.0)

        out.pose.covariance[0] = out.pose.covariance[7] = self.sigma ** 2
        out.pose.covariance[35] = self.yaw_sigma ** 2
        self.pub.publish(out)


def main():
    rclpy.init()
    rclpy.spin(NoisyGPS())


if __name__ == "__main__":
    main()