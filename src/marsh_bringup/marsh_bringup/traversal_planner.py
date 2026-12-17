import math
import networkx as netx
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy,DurabilityPolicy
from visualization_msgs.msg import Marker
from nav_msgs.msg import Path
from geometry_msgs.msg import PoseStamped, Point
from std_msgs.msg import Int32MultiArray




class TraversalPlanner(Node):
    def __init__(self):
        super().__init__("traversal_planner")
        self.declare_parameter("k_nearest", 30)
        self.declare_parameter("coord_precision", 4)
        self.declare_parameter("frame_id", "map")
        self.k_nearest = self.get_parameter("k_nearest").value
        self.coord_precision = self.get_parameter("coord_precision").value
        self.frame_id = self.get_parameter("frame_id").value

        self.G = None
        self.start_edge = None
        self.GD = None
        self.GO = None
        self.GNEW = None
        self.on = None
        self.matching = None
        self.edgepath = None
        self.nodeorder = None
        self.total_cost = None
        self.pathinfo = None
        self.latest_best_edge_pts = None
        self.last_computed_edge = None

        self.latest_heading=None

        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        latched_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.graph_sub = self.create_subscription(Marker, "skeleton_graph", self.graph_callback, latched_qos)
        self.best_edge_sub = self.create_subscription(Marker,"best_edge", self.best_edge_callback, latched_qos)
        self.path_pub = self.create_publisher(Path, "/best_path", latched_qos)
        self.path_marker_pub = self.create_publisher(Marker, "/best_path_marker", 10)
        self.node_order_pub = self.create_publisher(Int32MultiArray, "/best_traversal_node_order", 10)
        self.get_logger().info("traversal_planner started. Listening to skeleton_graph and best_edge_guess")

    def reset_solver_state(self):
        self.G = None
        self.start_edge = None
        self.GD = None
        self.GO = None
        self.GNEW = None
        self.on = None
        self.matching = None
        self.edgepath = None
        self.nodeorder = None
        self.total_cost = None
        self.pathinfo = None
        self.last_computed_edge = None

    def set_start(self, edge):
        if self.G is None:
            raise ValueError("Graph has not been initialized.")
        if not isinstance(edge, (tuple, list)) or len(edge) != 2:
            raise ValueError(f"Start edge must be a 2-tuple/list (u, v) not {edge!r}.")
        u, v = edge
        if not self.G.has_edge(u, v):
            raise ValueError(f"Start edge ({u!r}, {v!r}) is not in graph.")
        self.start_edge = (u, v)

    def get_odd_nodes(self):
        self.GD = self.G.degree()
        self.on = [vertex for vertex, degree in self.GD if (degree % 2 == 1)]

    def get_odd_graph(self):
        self.GO = netx.Graph()
        if not self.on:
            return
        odd_set = set(self.on)
        lengths = {}
        for u in self.on:
            dists = netx.single_source_dijkstra_path_length(self.G, u, weight="weight")
            lengths[u] = {v: dists[v] for v in odd_set if v != u}
        max_dist = max(d for targets in lengths.values() for d in targets.values()) + 1
        for u in self.on:
            nearest_vs = sorted(lengths[u].items(), key=lambda item: item[1])[:self.k_nearest]
            for v, dist in nearest_vs:
                self.GO.add_edge(u, v, weight=max_dist - dist)
        matching = netx.max_weight_matching(self.GO, maxcardinality=True)
        if len(matching) * 2 < len(self.on):
            for i in range(len(self.on)):
                u = self.on[i]
                for j in range(i + 1, len(self.on)):
                    v = self.on[j]
                    if not self.GO.has_edge(u, v):
                        self.GO.add_edge(u, v, weight=max_dist - lengths[u][v])

    def build_eulerian_graph(self):
        if not netx.is_connected(self.G):
            raise ValueError("Graph has to be connected")
        self.get_odd_nodes()
        self.get_odd_graph()
        self.matching = netx.max_weight_matching(self.GO, maxcardinality=True)
        self.GNEW = netx.MultiGraph(self.G)
        for u, v in self.matching:
            path = netx.dijkstra_path(self.G, u, v, weight="weight")
            for node_a, node_b in zip(path[:-1], path[1:]):
                self.GNEW.add_edge(node_a, node_b, weight=self.G[node_a][node_b]["weight"])

    def get_drone_path(self):
        if self.start_edge is None:
            raise ValueError("Start edge has not been set")
        if self.GNEW is None:
            self.build_eulerian_graph()
        u, v = self.start_edge
        G_temp = self.GNEW.copy()
        edge_keys = list(G_temp[u][v].keys())
        G_temp.remove_edge(u, v, key=edge_keys[0])
        remaining_edges = list(netx.eulerian_path(G_temp, source=v))
        self.edgepath = [(u, v)] + remaining_edges
        self.nodeorder = [self.edgepath[0][0]] + [dst for _, dst in self.edgepath]
        self.total_cost = sum(data["weight"] for _, _, data in self.GNEW.edges(data=True))
        self.pathinfo = {"edge path": self.edgepath, "node order": self.nodeorder, "total cost": self.total_cost}
        return self.pathinfo

    def marker_to_graph(self, msg: Marker) -> netx.Graph:
        pts = msg.points
        if len(pts) < 2:
            raise ValueError("Graph Marker contains fewer than 2 points.")
        if msg.type == Marker.LINE_STRIP:
            segments = list(zip(pts[:-1], pts[1:]))
        else:
            segments = [(pts[i], pts[i + 1]) for i in range(0, len(pts) - 1, 2)]
        G = netx.Graph()
        coord_to_id = {}
        next_id = 0

        def get_or_create_node(pt: Point) -> int:
            nonlocal next_id
            key = (round(pt.x, self.coord_precision), round(pt.y, self.coord_precision), round(pt.z, self.coord_precision))
            if key not in coord_to_id:
                coord_to_id[key] = next_id
                G.add_node(next_id, pos=(pt.x, pt.y, pt.z), x=float(pt.x), y=float(pt.y), z=float(pt.z))
                next_id += 1
            return coord_to_id[key]

        for p1, p2 in segments:
            u = get_or_create_node(p1)
            v = get_or_create_node(p2)
            if u == v:
                continue
            dist = math.dist((p1.x, p1.y, p1.z), (p2.x, p2.y, p2.z))
            G.add_edge(u, v, weight=float(dist))
        if G.number_of_edges() == 0:
            raise ValueError("Constructed graph has 0 valid edges.")
        if not netx.is_connected(G):
            largest_cc = max(netx.connected_components(G), key=len)
            G = G.subgraph(largest_cc).copy()
        return G

    def find_closest_edge(self, p1: Point, p2: Point):
        target_p1 = (p1.x, p1.y, p1.z)
        target_p2 = (p2.x, p2.y, p2.z)
        u = min(self.G.nodes, key=lambda n: math.dist(self.G.nodes[n]["pos"], target_p1))
        neighbors = list(self.G.neighbors(u))
        if not neighbors:
            raise ValueError(f"Nearest start node {u} has no incident edges.")
        v = min(neighbors, key=lambda n: math.dist(self.G.nodes[n]["pos"], target_p2))
        return (u, v)

    def graph_callback(self, msg: Marker):
        if msg.action == Marker.DELETE or msg.action == Marker.DELETEALL:
            self.reset_solver_state()
            self.get_logger().info("Graph marker cleared.")
            return
        if msg.header.frame_id:
            self.frame_id = msg.header.frame_id
        try:
            self.reset_solver_state()
            self.G = self.marker_to_graph(msg)
            self.build_eulerian_graph()
            self.get_logger().info(f"Updated graph from Marker: {self.G.number_of_nodes()} nodes, {self.G.number_of_edges()} edges")
            if self.latest_best_edge_pts is not None:
                self.solve_and_publish(*self.latest_best_edge_pts, force=True)
        except Exception as e:
            self.reset_solver_state()
            self.get_logger().error(f"Failed to parse graph Marker: {e}")

    def best_edge_callback(self, msg: Marker):
        
        if msg.action == Marker.DELETE or msg.action == Marker.DELETEALL:
            self.latest_best_edge_pts = None
            self.last_computed_edge = None
            return
        if len(msg.points) < 2:
            return
        p1, p2 = msg.points[0], msg.points[1]

        try:
            self.latest_heading = float(msg.text) if msg.text else None
        except ValueError:
            self.latest_heading = None

        self.latest_best_edge_pts = (p1, p2)
        if self.G is None:
            return
        self.solve_and_publish(p1, p2, force=False)

    def solve_and_publish(self, p1: Point, p2: Point, force: bool = False):
        try:
            start_edge = self.find_closest_edge(p1, p2)
            if self.latest_heading is not None:
                u, v = start_edge
                ux, uy = self.G.nodes[u]["x"], self.G.nodes[u]["y"]
                vx, vy = self.G.nodes[v]["x"], self.G.nodes[v]["y"]
                edge_dir = math.atan2(vy - uy, vx - ux)
                if abs(math.remainder(self.latest_heading - edge_dir, 2 * math.pi)) > math.pi / 2:
                    start_edge = (v, u)
            if not force and start_edge == self.last_computed_edge:
                return
            self.set_start(start_edge)
            result = self.get_drone_path()
            self.last_computed_edge = start_edge
            self.publish_path(result)
        except ValueError as e:
            self.get_logger().error(f"Path computation failed: {e}")

    def publish_path(self, result):
        node_order = result["node order"]
        total_cost = result["total cost"]
        now = self.get_clock().now().to_msg()
        order_msg = Int32MultiArray()
        order_msg.data = [int(n) for n in node_order]
        self.node_order_pub.publish(order_msg)

        path_msg = Path()
        path_msg.header.stamp = now
        path_msg.header.frame_id = self.frame_id
        marker_msg = Marker()
        marker_msg.header.stamp = now
        marker_msg.header.frame_id = self.frame_id
        marker_msg.ns = "traversal_path"
        marker_msg.id = 0
        marker_msg.type = Marker.LINE_STRIP
        marker_msg.action = Marker.ADD
        marker_msg.scale.x = 0.05
        marker_msg.color.r = 0.0
        marker_msg.color.g = 0.0
        marker_msg.color.b = 0.0
        marker_msg.color.a = 1.0
        marker_msg.color.a = 1.0

        for node_id in node_order:
            node_data = self.G.nodes[node_id]
            pose = PoseStamped()
            pose.header.stamp = now
            pose.header.frame_id = self.frame_id
            pose.pose.position.x = node_data["x"]
            pose.pose.position.y = node_data["y"]
            pose.pose.position.z = node_data["z"]
            pose.pose.orientation.w = 1.0
            path_msg.poses.append(pose)
            pt = Point()
            pt.x = node_data["x"]
            pt.y = node_data["y"]
            pt.z = node_data["z"]
            marker_msg.points.append(pt)
        self.path_pub.publish(path_msg)
        self.path_marker_pub.publish(marker_msg)
        self.get_logger().info(f"Published traversal path: {len(node_order)} waypoints | cost: {total_cost:.2f} | start edge: {self.start_edge}")

def main(args=None):
    rclpy.init(args=args)
    node = TraversalPlanner()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
    rclpy.shutdown()
if __name__ == "__main__":
    main()



