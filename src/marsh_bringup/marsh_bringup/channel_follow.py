"""Channel following on lidar banks, with route bias."""

import math

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.duration import Duration
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Float32


MOUNT = np.array([0.5, 0.0, 0.335])
BOW = 0.55
HULL_HALF_LENGTH = 0.8
HULL_HALF_WIDTH = 0.6
MAX_RANGE = 7.0
RANGE_HEIGHT_SLOPE = 0.02
MIN_SIDE_OFFSET = 0.45

NEAR_WINDOW = (-0.3, 1.5)
LOOK_SLICES = (1.5, 2.5, 3.5, 5.0)
SLICE_HALF_DEPTH = 0.6
SIDE_CAP = 3.0
SLICE_CAP = 4.0
LOOK_DISTANCE = 2.5
FAR_DISTANCE = LOOK_SLICES[3]

STUCK_SECONDS = 3.0
STUCK_DISTANCE = 0.4
STUCK_YAW = 0.35
RECOVER_SECONDS = 3.0
PIVOT_EXIT_FRONT = 2.0

HEADING_TIMEOUT = 2.0
ROUTE_BIAS_MAX = 0.8
ROUTE_BIAS_NEAR_BANK = 0.5
ROUTE_BIAS_MAX_ERROR = 2.1

TURN_AROUND_START = 2.3
TURN_AROUND_DONE = 0.4
TURN_AROUND_MAX_SECONDS = 15.0
TURN_AROUND_EFFORT = 0.7


def rotation_from_quaternion(x, y, z, w):
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def yaw_from_quaternion(x, y, z, w):
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def bank_points(cloud_xyz, rotation, base_height, yaw, bank_height):
    cloud_xyz = cloud_xyz[np.isfinite(cloud_xyz).all(axis=1)]
    body = (cloud_xyz + MOUNT) @ rotation.T

    c, s = math.cos(yaw), math.sin(yaw)
    xy = np.stack(
        [body[:, 0] * c + body[:, 1] * s, -body[:, 0] * s + body[:, 1] * c], axis=1
    )
    height = base_height + body[:, 2]
    distance = np.hypot(xy[:, 0], xy[:, 1])

    hull = (np.abs(xy[:, 0]) < HULL_HALF_LENGTH) & (np.abs(xy[:, 1]) < HULL_HALF_WIDTH)
    bank = (height > bank_height + RANGE_HEIGHT_SLOPE * distance) & (distance < MAX_RANGE)
    return xy[bank & ~hull]


def side_distance(points, x_min, x_max, side, cap):
    x, y = points[:, 0], points[:, 1]
    mask = (x > x_min) & (x < x_max) & (side * y > MIN_SIDE_OFFSET) & (np.abs(y) < cap)
    if mask.sum() < 3:
        return cap
    return float(np.percentile(np.abs(y[mask]), 10))


def front_distance(points):
    x, y = points[:, 0], points[:, 1]
    ahead = (x > 0.3) & (np.abs(y) < HULL_HALF_WIDTH)
    if not ahead.any():
        return SLICE_CAP
    return float(x[ahead].min()) - BOW


def open_direction(points):
    angle = np.degrees(np.arctan2(points[:, 1], points[:, 0]))
    distance = np.hypot(points[:, 0], points[:, 1])

    best_room, best_side = -1.0, 1.0
    for start in range(-100, 100, 10):
        in_bin = (angle >= start) & (angle < start + 10) & (distance > 0.9)
        room = float(distance[in_bin].min()) if in_bin.any() else 6.0
        room -= 0.01 * abs(start + 5)
        if room > best_room:
            best_room = room
            best_side = 1.0 if start + 5 >= 0 else -1.0
    return best_side


class ChannelFollower(Node):
    def __init__(self):
        super().__init__("channel_follow")
        self.smoothed_heading = None
        from std_msgs.msg import Float32MultiArray
        self.route_confidence = 1.0

        self.cruise = self.declare_parameter("cruise", 0.25).value
        self.k_head = self.declare_parameter("k_head", 1.6).value
        self.k_near = self.declare_parameter("k_near", 0.4).value
        self.k_damp = self.declare_parameter("k_damp", 0.7).value
        self.min_side = self.declare_parameter("min_side", 0.9).value
        self.alpha = self.declare_parameter("alpha", 0.2).value
        self.bank_height = self.declare_parameter("bank_height", 0.05).value
        self.slow_distance = self.declare_parameter("slow_dist", 3.5).value
        self.stop_distance = self.declare_parameter("stop_dist", 0.8).value
        self.max_turn = self.declare_parameter("max_turn", 1.0).value
        self.k_route = self.declare_parameter("k_route", 1.2).value
        self.steer_smoothing = self.declare_parameter("steer_smoothing", 0.15).value
        name = self.declare_parameter("robot_name", "blueboat").value

        self.cmd_pub = self.create_publisher(Twist, f"/{name}/cmd_vel", 10)
        self.create_subscription(PointCloud2, f"/{name}/lidar/points", self.on_cloud, 3)
        self.create_subscription(Odometry, f"/{name}/gazebo/odometry", self.on_odometry, 20)
        self.create_subscription(Float32, "steering_angle", self.steer_bias_callback, 10)

        self.rotation = None
        self.base_height = 0.0
        self.yaw = 0.0
        self.yaw_rate = 0.0

        self.desired_heading = None
        self.desired_heading_time = None

        self.turning_around = False
        self.turn_around_since = None
        self.turn_around_dir = 1.0

        self.filtered = {}
        self.turn_command = 0.0
        self.pivot = 0.0
        self.recover_until = None
        self.recover_direction = 1.0

        self.moved_time = self.get_clock().now()
        self.moved_position = None
        self.moved_yaw = 0.0

        self.last_mode = None
        self.status = {}


    def on_odometry(self, msg):
        q = msg.pose.pose.orientation
        p = msg.pose.pose.position
        self.rotation = rotation_from_quaternion(q.x, q.y, q.z, q.w)
        self.yaw = yaw_from_quaternion(q.x, q.y, q.z, q.w)
        self.base_height = p.z
        self.yaw_rate = msg.twist.twist.angular.z

        if self.moved_position is None:
            moved = True
        else:
            moved = (
                math.hypot(p.x - self.moved_position[0], p.y - self.moved_position[1]) > STUCK_DISTANCE
                or abs(math.remainder(self.yaw - self.moved_yaw, 2 * math.pi)) > STUCK_YAW
            )
        if moved:
            self.moved_time = self.get_clock().now()
            self.moved_position = (p.x, p.y)
            self.moved_yaw = self.yaw

    def steer_bias_callback(self, msg):
        self.desired_heading = msg.data
        self.desired_heading_time = self.get_clock().now()

    def seconds_since(self, t):
        return (self.get_clock().now() - t).nanoseconds * 1e-9

    def seconds_since_moved(self):
        return self.seconds_since(self.moved_time)

    def heading_is_fresh(self):
        return (self.desired_heading is not None
                and self.seconds_since(self.desired_heading_time) < HEADING_TIMEOUT)

    def low_pass(self, key, value):
        previous = self.filtered.setdefault(key, value)
        self.filtered[key] = previous + self.alpha * (value - previous)
        return self.filtered[key]

    # control
    def on_cloud(self, msg):
        if self.rotation is None:
            return

        cloud = point_cloud2.read_points(msg, field_names=("x", "y", "z"), skip_nans=True)
        xyz = np.stack([cloud["x"], cloud["y"], cloud["z"]], axis=1)
        points = bank_points(xyz, self.rotation, self.base_height, self.yaw, self.bank_height)

        left = self.low_pass("left", side_distance(points, *NEAR_WINDOW, 1, SIDE_CAP))
        right = self.low_pass("right", side_distance(points, *NEAR_WINDOW, -1, SIDE_CAP))
        middles = []
        for x in LOOK_SLICES:
            x_min, x_max = x - SLICE_HALF_DEPTH, x + SLICE_HALF_DEPTH
            slice_left = side_distance(points, x_min, x_max, 1, SLICE_CAP)
            slice_right = side_distance(points, x_min, x_max, -1, SLICE_CAP)
            middles.append(self.low_pass(f"middle_{x}", (slice_left - slice_right) / 2.0))
        front = self.low_pass("front", front_distance(points))

        look = math.atan2(sum(middles[:3]) / 3.0, LOOK_DISTANCE)
        far = math.atan2(middles[3], FAR_DISTANCE)

        if self.recover(left, right, front):
            return

        # turn-around
        if self.turn_around(left, right, front):
            return

        turn = self.k_head * look + self.k_near * (left - right) / 2.0 - self.k_damp * self.yaw_rate
        closest = min(left, right)
        if closest < self.min_side:
            turn += math.copysign(self.min_side - closest, 1.0 if left > right else -1.0)
        if self.smoothed_heading is None:
            self.smoothed_heading = self.desired_heading
        else:
            self.smoothed_heading += 0.3 * math.remainder(self.desired_heading - self.smoothed_heading, 2 * math.pi)
            heading_error = math.remainder(self.smoothed_heading - self.yaw, 2 * math.pi)
        # route bias
        if self.heading_is_fresh():
            heading_error = math.remainder(self.desired_heading - self.yaw, 2 * math.pi)
            if abs(heading_error) < ROUTE_BIAS_MAX_ERROR:
                cap = ROUTE_BIAS_MAX if closest > self.min_side else ROUTE_BIAS_NEAR_BANK * ROUTE_BIAS_MAX
                trust = float(np.clip((self.route_confidence - 0.4) / 0.4, 0.0, 1.0))
                turn += trust * float(np.clip(self.k_route * heading_error, -cap, cap))
        turn = float(np.clip(turn, -self.max_turn, self.max_turn))

        # slow down for bends and hard turns
        bend = max(abs(look), abs(far))
        speed = (
            self.cruise
            * float(np.clip(1.0 - 2.0 * bend, 0.3, 1.0))
            * float(np.clip(1.0 - 0.6 * abs(turn) / 0.6, 0.3, 1.0))
            * float(np.clip((front - self.stop_distance) / (self.slow_distance - self.stop_distance), 0.1, 1.0))
        )

        # pivot
        if self.pivot == 0.0 and front < self.stop_distance:
            self.pivot = open_direction(points)
        if self.pivot != 0.0:
            if front > PIVOT_EXIT_FRONT:
                self.pivot = 0.0
            else:
                self.drive(-0.06 if front < 0.4 else 0.0, 0.55 * self.pivot, "pivot", front, left, right)
                return

        self.drive(speed, turn, "follow", front, left, right)

    def turn_around(self, left, right, front):
        if not self.heading_is_fresh():
            self.turning_around = False
            return False

        heading_error = math.remainder(self.desired_heading - self.yaw, 2 * math.pi)

        if not self.turning_around and abs(heading_error) > TURN_AROUND_START:
            self.turning_around = True
            self.turn_around_since = self.get_clock().now()
            self.turn_around_dir = 1.0 if left >= right else -1.0

        if not self.turning_around:
            return False

        done = abs(heading_error) < TURN_AROUND_DONE
        timed_out = self.seconds_since(self.turn_around_since) > TURN_AROUND_MAX_SECONDS
        if done or timed_out:
            self.turning_around = False
            return False

        creep = -0.08 if front < self.stop_distance else 0.0
        self.drive(creep, TURN_AROUND_EFFORT * self.turn_around_dir, "turn_around", front, left, right)
        return True

    def recover(self, left, right, front):
        now = self.get_clock().now()
        if self.recover_until is not None:
            if now < self.recover_until:
                self.drive(-0.2, 0.4 * self.recover_direction, "recover", front, left, right)
                return True
            self.recover_until = None
            self.moved_time = now

        if self.seconds_since_moved() > STUCK_SECONDS:
            self.recover_direction = 1.0 if left >= right else -1.0
            self.recover_until = now + Duration(seconds=RECOVER_SECONDS)
            return True
        return False

    def drive(self, speed, turn, mode, front, left, right):
        self.turn_command = self.steer_smoothing * self.turn_command + (1.0 - self.steer_smoothing) * turn

        cmd = Twist()
        cmd.linear.x = float(speed)
        cmd.angular.z = float(self.turn_command)
        self.cmd_pub.publish(cmd)

        if mode != self.last_mode:
            self.get_logger().info(f"mode: {mode} (front {front:.2f} m, left {left:.2f} m, right {right:.2f} m)")
            self.last_mode = mode

        self.status = {
            "mode": mode,
            "front": front,
            "left": left,
            "right": right,
            "x": speed,
            "z": self.turn_command,
        }


def main():
    rclpy.init()
    rclpy.spin(ChannelFollower())
