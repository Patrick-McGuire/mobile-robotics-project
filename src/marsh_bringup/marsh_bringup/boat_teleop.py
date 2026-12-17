import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from std_msgs.msg import Float64

MAX_FWD, MAX_REV = 40.2, -20.1


class BoatTeleop(Node):
    def __init__(self):
        super().__init__('boat_teleop')
        self.declare_parameter('robot_name', 'blueboat')
        r = self.get_parameter('robot_name').value
        self.port = self.create_publisher(Float64, f'/{r}/gazebo/thrusters/thruster_port', 10)
        self.stbd = self.create_publisher(Float64, f'/{r}/gazebo/thrusters/thruster_stbd', 10)
        self.create_subscription(Twist, f'/{r}/cmd_vel', self.cb, 10)
        self.last = self.get_clock().now()
        self.cmd = (0.0, 0.0)
        self.create_timer(0.1, self.tick)

    def cb(self, m: Twist):
        left = m.linear.x - m.angular.z
        right = m.linear.x + m.angular.z
        clamp = lambda u: max(-1.0, min(1.0, u))
        f = lambda u: clamp(u) * (MAX_FWD if u >= 0 else -MAX_REV)
        self.cmd = (f(left), f(right))
        self.last = self.get_clock().now()

    def tick(self):
        if (self.get_clock().now() - self.last).nanoseconds > 5e8:
            self.cmd = (0.0, 0.0)
        self.port.publish(Float64(data=self.cmd[0]))
        self.stbd.publish(Float64(data=self.cmd[1]))


def main():
    rclpy.init()
    rclpy.spin(BoatTeleop())
