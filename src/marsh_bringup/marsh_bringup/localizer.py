import math
from std_msgs.msg import Float32

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from marsh_bringup import pf
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
from std_msgs.msg import Float64MultiArray
from visualization_msgs.msg import Marker
from geometry_msgs.msg import Point 
def yaw_from_quaternion(x, y, z, w):
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from nav_msgs.msg import Path

from std_msgs.msg import Float32MultiArray

class localizer(Node):
    def __init__(self):
        super().__init__("localizer")

        self.route_ahead_pub = self.create_publisher(Marker, "route_ahead", 10)
        self.desired_heading = None
        self.route_index=None
        self.best_edge_sent=False
        path = self.declare_parameter("graph", "skeleton_graph.npz").value
        graph = np.load(path)

        graph_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        latched_qos = QoSProfile(depth=1,reliability=ReliabilityPolicy.RELIABLE,durability=DurabilityPolicy.TRANSIENT_LOCAL)
        
        self.path_sub = self.create_subscription(Path, "/best_path", self.on_path, latched_qos)
        self.xy = graph["xy"]
        self.pairs=graph["pairs"]
        self.position_sigma=3.0
        self.yaw_sigma=0.15

        self.graph_pub = self.create_publisher(Marker, "skeleton_graph", graph_qos)

        from collections import defaultdict
        edges_at_node = defaultdict(list)
        for k, (a, b) in enumerate(self.pairs):
            edges_at_node[a].append(k)
            edges_at_node[b].append(k)
        self.edge_neighbors = [
            np.array([j for j in set(edges_at_node[a] + edges_at_node[b]) if j != k], dtype=int)
            for k, (a, b) in enumerate(self.pairs)
        ]

        self.A = self.xy[self.pairs[:, 0]]
        self.B = self.xy[self.pairs[:, 1]]
        self.D = self.B - self.A
        self.len2 = np.einsum("ij,ij->i", self.D, self.D)
        self.edge_angle = np.arctan2(self.D[:, 1], self.D[:, 0])
        self.last_cmd=(0.0,0.0)
        gps_estimate = self.create_subscription(Odometry,"/noisy_gps",self.gps_callback,10)
        
        u =  self.create_subscription(Twist, "/blueboat/cmd_vel", self.on_cmd, 10)

        nearest_edge=self.create_publisher(Float64MultiArray, "nearest_edge",10)
        self.marker_pub = self.create_publisher(Marker, "particle_visualizer", 10)
        self.steering_pub = self.create_publisher(Float32, "steering_angle", 10)

        self.current_yaw = 0
        self.Xt = []
        self.last_stamp = None
        self.k_v=3.2
        self.k_w=0.64
        self.sigma_w=0.1
        self.sigma_v=0.1
        self.rng = np.random.default_rng()
        self.publish_graph("map")
        self.first_message=True

        self.route=None


        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.best_edge_pub = self.create_publisher(Marker, "best_edge", latched)

    def on_cmd(self, msg):
        self.last_cmd = (msg.linear.x, msg.angular.z)

    def publish_particles(self, frame, stamp):
        m = Marker()
        m.header.frame_id = frame
        m.header.stamp = stamp
        m.ns, m.id = "particles", 2
        m.type = Marker.POINTS
        m.action = Marker.ADD
        m.scale.x = m.scale.y = 0.4
        m.color.b, m.color.a = 1.0, 1.0
        m.pose.orientation.w = 1.0
        m.points = [Point(x=float(x), y=float(y), z=0.1) for x, y, _ in self.Xt]
        self.marker_pub.publish(m)

    def publish_graph(self, frame):
        g = Marker()
        g.header.frame_id = frame
        g.header.stamp = self.get_clock().now().to_msg()
        g.ns, g.id = "graph", 1
        g.type = Marker.LINE_LIST
        g.action = Marker.ADD
        g.scale.x = 0.3
        g.color.r, g.color.g, g.color.b, g.color.a = 0.0, 1.0, 0.0, 1.0
        g.color.a = 1.0
        g.pose.orientation.w = 1.0
        for a, b in self.pairs:
            (x1, y1), (x2, y2) = self.xy[a], self.xy[b]
            g.points.append(Point(x=float(x1), y=float(y1), z=0.0))
            g.points.append(Point(x=float(x2), y=float(y2), z=0.0))
        self.graph_pub.publish(g)

    def on_path(self, msg):
        self.route = np.array([[p.pose.position.x, p.pose.position.y] for p in msg.poses])
        self.route_index=0

    def get_random_particles(self, fraction=0.01, spread=1.0):
        n = max(1, int(fraction * len(self.A)))
        chosen = self.rng.choice(len(self.A), size=n, replace=False)
        random_particles = []
        for j in chosen:
            x_noise = self.rng.normal(0, spread)
            y_noise = self.rng.normal(0, spread)
            yaw_noise = self.rng.normal(0, self.yaw_sigma) + self.current_yaw
            t = self.rng.random()
            sampled_point = self.A[j] + t * self.D[j]
            random_particles.append([sampled_point[0] + x_noise,
                                     sampled_point[1] + y_noise,
                                     yaw_noise])
        return np.array(random_particles)
    def gps_callback(self,msg):

        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

        if self.last_stamp is None:
            self.last_stamp = stamp
            return

        dt = stamp - self.last_stamp
        self.last_stamp = stamp
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        position = np.array([p.x, p.y])
        yaw = yaw_from_quaternion(q.x, q.y, q.z, q.w)
        self.current_yaw=yaw

        if len(self.Xt) == 0:
            N = 500
            for j in range(len(self.A) *3):
                x_noise= self.rng.normal(0, self.position_sigma)
                y_noise= self.rng.normal(0, self.position_sigma)
                yaw + self.rng.normal(0, self.yaw_sigma)
                t= self.rng.random()    
                sampled_point = self.A[j % len(self.A)] + t * self.D[j % len(self.A)] 
                self.Xt.append([sampled_point[0]+x_noise,sampled_point[1]+y_noise, yaw])
            self.last_stamp = stamp
            return


        zt = [p.x,p.y,yaw]
        self.Xt = pf.particle_propagation(self.Xt, self.last_cmd, dt,
                                        self.k_v, self.k_w, self.rng,
                                        self.sigma_v, self.sigma_w)
        zt = np.array([p.x, p.y, yaw])
        self.Xt = pf.particle_filter_update(self.Xt, zt, self.position_sigma, self.yaw_sigma)

        particles_inject = self.get_random_particles()
        rows = self.rng.choice(len(self.Xt), size=len(particles_inject), replace=False)
        self.Xt[rows] = particles_inject

        possible_edges = pf.nearest_edges(self.Xt[:, :2], self.A, self.D, self.len2)
        frame = "map"

        counts = np.bincount(possible_edges, minlength=len(self.pairs))
        scores = counts.astype(float)

        if self.route is not None and self.route_index is not None:
            for i in range(self.route_index, min(self.route_index + 3, len(self.route) - 1)):
                w1, w2 = self.route[i], self.route[i + 1]
                hit = np.where(
                    (np.all(np.isclose(self.A, w1, atol=0.05), axis=1) & np.all(np.isclose(self.B, w2, atol=0.05), axis=1)) |
                    (np.all(np.isclose(self.A, w2, atol=0.05), axis=1) & np.all(np.isclose(self.B, w1, atol=0.05), axis=1))
                )[0]
                scores[hit] *= 1.5
        best_edge = int(scores.argmax())
        confidence = counts[best_edge] / len(self.Xt)

        if self.route is not None and len(self.route) >= 2:
            est = self.Xt[:, :2].mean(axis=0)

            while (self.route_index < len(self.route) - 2 and np.linalg.norm(est - self.route[self.route_index + 1]) < 3.0):
                self.route_index += 1

            LOOKAHEAD = 3.0
            j = self.route_index + 1
            while j < len(self.route) - 1 and np.linalg.norm(self.route[j] - est) < LOOKAHEAD:
                j += 1
            target = self.route[j]
            self.desired_heading = math.atan2(target[1]-est[1], target[0]-est[0])

            end = min(self.route_index + 100, len(self.route))
            ahead = Marker()
            ahead.header.frame_id = "map"
            ahead.header.stamp = self.get_clock().now().to_msg()
            ahead.ns, ahead.id = "route_ahead", 0
            ahead.type = Marker.LINE_STRIP
            ahead.action = Marker.ADD
            ahead.scale.x = 1.0
            ahead.color.r = ahead.color.g = ahead.color.b = 0.0
            ahead.color.a = 1.0
            ahead.pose.orientation.w = 1.0
            ahead.points = [Point(x=float(x), y=float(y), z=0.2) for x, y in self.route[self.route_index:end]]
            self.route_ahead_pub.publish(ahead)

        if self.desired_heading is not None:
            self.steering_pub.publish(Float32(data=float(self.desired_heading))) 
        if not self.best_edge_sent and confidence > 0.8:
            start_node, end_node = self.pairs[best_edge]
            (x1, y1), (x2, y2) = self.xy[start_node], self.xy[end_node]

            edge_dir = math.atan2(y2 - y1, x2 - x1)
            if abs(math.remainder(yaw - edge_dir, 2 * math.pi)) > math.pi / 2:
                (x1, y1), (x2, y2) = (x2, y2), (x1, y1)

            m = Marker()
            m.header.frame_id = "map"
            m.header.stamp = self.get_clock().now().to_msg()
            m.ns, m.id = "best_edge", 0
            m.type = Marker.LINE_LIST
            m.action = Marker.ADD
            m.scale.x = 1.5
            m.color.r, m.color.g, m.color.b, m.color.a = 1.0, 1.0, 0.0, 1.0            
            m.pose.orientation.w = 1.0
            m.text = f"{yaw:.4f}"
            m.points = [Point(x=float(x1), y=float(y1), z=0.0),
                        Point(x=float(x2), y=float(y2), z=0.0)]
            self.best_edge_pub.publish(m)
            self.best_edge_sent = True
        
        
        stamp_msg = msg.header.stamp
        m = Marker()
        m.header.frame_id = frame
        m.header.stamp = stamp_msg
        m.ns, m.id = "edges", 0
        m.type = Marker.LINE_LIST
        m.action = Marker.ADD
        m.scale.x = 1.0
        m.color.r, m.color.a = 1.0, 1.0
        m.pose.orientation.w = 1.0

        for k in np.unique(possible_edges):
            start, end = self.pairs[k]
            x1, y1 = self.xy[start]
            x2, y2 = self.xy[end]
            m.points.append(Point(x=float(x1), y=float(y1), z=0.0))
            m.points.append(Point(x=float(x2), y=float(y2), z=0.0))

        self.marker_pub.publish(m)

        self.publish_particles(frame, stamp_msg)
        
import time
def main():
    print("localizer: waiting 5 s before starting", flush=True)
    time.sleep(7.0)
    rclpy.init()
    rclpy.spin(localizer())

if __name__ == "__main__":
    main()

    










        