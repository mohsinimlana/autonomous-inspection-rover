"""ROS2 Jazzy Safety Guard Node: filters /cmd_vel_raw -> /cmd_vel using live /scan clearances."""

from __future__ import annotations

import math

try:
    import rclpy
    from rclpy.node import Node
    from geometry_msgs.msg import Twist
    from sensor_msgs.msg import LaserScan
except ImportError:  # Allows syntax checks & unit tests outside ROS2 container
    rclpy = None
    Node = object
    Twist = object
    LaserScan = object

from rover_agent.safety_envelope import SafetyEnvelope
from rover_core.kinematics import Twist2D
from rover_core.slam_lidar import LidarScan


class SafetyGuardNode(Node):
    """Subscribes to /cmd_vel_raw and /scan, publishing verified safe commands to /cmd_vel."""

    def __init__(self) -> None:
        super().__init__("safety_guard_node")
        self.envelope = SafetyEnvelope()
        self.latest_scan: LidarScan | None = None
        self.create_subscription(LaserScan, "/scan", self._on_scan, 10)
        self.create_subscription(Twist, "/cmd_vel_raw", self._on_cmd, 10)
        self.pub_cmd = self.create_publisher(Twist, "/cmd_vel", 10)
        self.get_logger().info("SafetyGuardNode active (min clearance = 0.35 m)")

    def _on_scan(self, msg: LaserScan) -> None:
        angles = [msg.angle_min + i * msg.angle_increment for i in range(len(msg.ranges))]
        ranges = [r if math.isfinite(r) else msg.range_max for r in msg.ranges]
        hits = [r < msg.range_max - 0.05 for r in ranges]
        self.latest_scan = LidarScan(angles, ranges, msg.range_max, hits)

    def _on_cmd(self, msg: Twist) -> None:
        out = Twist()
        if self.latest_scan is None:
            self.pub_cmd.publish(out)
            return
        proposed = Twist2D(linear_x=msg.linear.x, angular_z=msg.angular.z)
        res = self.envelope.filter_twist(proposed, self.latest_scan)
        if not res.allowed:
            self.get_logger().warn(res.reason)
        if res.clamped_twist is not None:
            out.linear.x = res.clamped_twist.linear_x
            out.angular.z = res.clamped_twist.angular_z
        self.pub_cmd.publish(out)


def main() -> None:
    if rclpy is None:
        raise RuntimeError("Run inside the ROS2 Jazzy environment (see docker/Dockerfile).")
    rclpy.init()
    node = SafetyGuardNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
