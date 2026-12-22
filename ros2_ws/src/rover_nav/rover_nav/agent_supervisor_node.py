"""ROS2 Jazzy Agentic Mission Supervisor Node bridging natural-language goals to Nav2 & CV topics."""

from __future__ import annotations

import json

try:
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import String
except ImportError:
    rclpy = None
    Node = object
    String = object

from rover_agent.supervisor import DeterministicReActPolicy, MissionSupervisor, OllamaToolPolicy
from rover_agent.tools import RoverSimulationRuntime


class AgentSupervisorNode(Node):
    """Receives mission goals on /mission/objective and publishes JSON traces on /mission/report."""

    def __init__(self) -> None:
        super().__init__("agent_supervisor_node")
        self.declare_parameter("use_ollama", False)
        self.declare_parameter("ollama_model", "qwen2.5:7b")
        self.create_subscription(String, "/mission/objective", self._on_objective, 10)
        self.pub_report = self.create_publisher(String, "/mission/report", 10)
        self.get_logger().info("AgentSupervisorNode listening on /mission/objective")

    def _on_objective(self, msg: String) -> None:
        use_ollama = bool(self.get_parameter("use_ollama").value)
        model = str(self.get_parameter("ollama_model").value)
        policy = OllamaToolPolicy(model=model) if use_ollama else DeterministicReActPolicy()
        runtime = RoverSimulationRuntime()
        supervisor = MissionSupervisor(runtime, policy=policy)
        report = supervisor.run_mission(msg.data)
        out = String()
        out.data = json.dumps({
            "completed": report.completed,
            "stations_inspected": report.stations_inspected,
            "incidents": report.incidents,
            "slam_pose_rmse_m": report.slam_pose_rmse_m,
            "dynamic_replans": report.dynamic_replans,
        })
        self.pub_report.publish(out)
        self.get_logger().info(f"Mission complete: {len(report.stations_inspected)} stations, {len(report.incidents)} incidents")


def main() -> None:
    if rclpy is None:
        raise RuntimeError("Run inside the ROS2 Jazzy environment (see docker/Dockerfile).")
    rclpy.init()
    node = AgentSupervisorNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
