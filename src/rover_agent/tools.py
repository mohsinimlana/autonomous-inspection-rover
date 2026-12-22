"""Structured JSON-Schema robotics tools and closed-loop simulation runtime."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any

from PIL import Image

from rover_core.facility_env import IndustrialFacility
from rover_core.kinematics import DifferentialDriveKinematics, Pose2D, Twist2D, normalize_angle
from rover_core.planner import AStarPlanner, InflationCostmap, PurePursuitController
from rover_core.slam_lidar import LidarScan, LidarSimulator, OccupancyGridSLAM
from rover_vision.gauge_reader import GaugeReaderCV, GaugeReading
from rover_vision.scene_graph import build_scene_graph
from rover_vision.synthetic_camera import render_pressure_gauge_frame, render_thermal_frame
from rover_vision.thermal_detector import ThermalAnomalyDetector, ThermalInspectionResult
from .safety_envelope import SafetyEnvelope

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "plan_inspection_sequence",
        "description": "Order remaining plant inspection stations using nearest-neighbor route optimization from current pose.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "navigate_to_station",
        "description": "Plan an obstacle-free A* path and drive autonomously using LiDAR SLAM and Pure-Pursuit control to a station standoff pose.",
        "parameters": {
            "type": "object",
            "properties": {"station_id": {"type": "string", "description": "Target station identifier (e.g. ST-01)."}},
            "required": ["station_id"],
        },
    },
    {
        "name": "inspect_station",
        "description": "Capture onboard RGB and thermal frames at the current station, run CV gauge/hotspot detection, and return a semantic scene graph.",
        "parameters": {
            "type": "object",
            "properties": {"station_id": {"type": "string"}},
            "required": ["station_id"],
        },
    },
    {
        "name": "log_incident",
        "description": "Record a verified pressure or thermal anomaly incident in the plant maintenance log.",
        "parameters": {
            "type": "object",
            "properties": {
                "station_id": {"type": "string"},
                "severity": {"type": "string", "enum": ["WARNING", "OVERPRESSURE", "CRITICAL"]},
                "summary": {"type": "string"},
                "recommended_action": {"type": "string"},
            },
            "required": ["station_id", "severity", "summary", "recommended_action"],
        },
    },
    {
        "name": "return_to_dock",
        "description": "Autonomously navigate back to the home charging dock DOCK-0.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
]


@dataclass
class SimulationFrame:
    sim_time_s: float
    true_pose: Pose2D
    est_pose: Pose2D
    scan: LidarScan
    path: list[tuple[float, float]]
    battery_pct: float
    active_tool: str
    status_line: str
    visited_stations: list[str]
    anomaly_stations: list[str]


@dataclass
class CapturedInspection:
    station_id: str
    station_label: str
    gauge_image: Image.Image
    thermal_image: Image.Image
    gauge_reading: GaugeReading
    thermal_result: ThermalInspectionResult
    scene_graph: dict[str, Any]


class RoverSimulationRuntime:
    """Executes structured agent tools against the full kinematics + LiDAR SLAM + CV simulation."""

    def __init__(
        self,
        facility: IndustrialFacility | None = None,
        kinematics: DifferentialDriveKinematics | None = None,
        safety: SafetyEnvelope | None = None,
        seed: int = 7,
        record_frames: bool = False,
    ) -> None:
        self.facility = facility or IndustrialFacility.default_plant(inject_corridor_hazard=True)
        self.kinematics = kinematics or DifferentialDriveKinematics()
        self.safety = safety or SafetyEnvelope()
        self.rng = random.Random(seed)
        self.record_frames = record_frames

        dx, dy, dth = self.facility.dock_pose
        self.true_pose = Pose2D(dx, dy, dth)
        self.est_pose = Pose2D(dx, dy, dth)
        self.lidar = LidarSimulator(num_beams=72, max_range_m=8.0, range_noise_std=0.010)
        self.slam = OccupancyGridSLAM(self.facility.width, self.facility.height, resolution_m=0.10)
        self.costmap = InflationCostmap(self.facility.width, self.facility.height, resolution_m=0.20)
        self.planner = AStarPlanner()
        self.controller = PurePursuitController()
        self.gauge_cv = GaugeReaderCV()
        self.thermal_cv = ThermalAnomalyDetector()

        self.sim_time_s = 0.0
        self.distance_traveled_m = 0.0
        self.battery_pct = 100.0
        self.replans = 0
        self.collisions = 0
        self.visited_stations: list[str] = []
        self.incidents: list[dict[str, Any]] = []
        self.captured_inspections: list[CapturedInspection] = []
        self.frames: list[SimulationFrame] = []

        # Initial LiDAR sweep at dock
        self.costmap.rebuild(self.facility, slam=None, include_dynamic=False)
        init_scan = self.lidar.scan(self.true_pose, self.facility, self.rng)
        self.est_pose = self.slam.update(self.est_pose, init_scan, self.true_pose)
        self.last_scan = init_scan

    def execute_tool(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        check = self.safety.validate_tool_call(tool_name, arguments, self.facility, self.battery_pct)
        if not check.allowed:
            return {"ok": False, "blocked_by_safety": True, "error": check.reason}

        if tool_name == "plan_inspection_sequence":
            return self._tool_plan_sequence()
        if tool_name == "navigate_to_station":
            return self._tool_navigate_to_station(arguments["station_id"])
        if tool_name == "inspect_station":
            return self._tool_inspect_station(arguments["station_id"])
        if tool_name == "log_incident":
            return self._tool_log_incident(arguments)
        if tool_name == "return_to_dock":
            return self._tool_return_to_dock()
        return {"ok": False, "error": f"Unknown tool: {tool_name}"}

    def _tool_plan_sequence(self) -> dict[str, Any]:
        remaining = [s for s in self.facility.stations if s.station_id not in self.visited_stations]
        ordered: list[str] = []
        cx, cy = self.est_pose.x, self.est_pose.y
        pool = list(remaining)
        while pool:
            nxt = min(pool, key=lambda s: math.hypot(s.standoff_x - cx, s.standoff_y - cy))
            ordered.append(nxt.station_id)
            cx, cy = nxt.standoff_x, nxt.standoff_y
            pool.remove(nxt)
        return {"ok": True, "sequence": ordered, "remaining_count": len(ordered)}

    def _drive_to_target(self, target_xy: tuple[float, float], label: str, active_tool: str) -> dict[str, Any]:
        self.costmap.rebuild(self.facility, slam=self.slam, include_dynamic=False)
        path = self.planner.plan(self.costmap, (self.est_pose.x, self.est_pose.y), target_xy)
        if not path:
            # Fallback incorporating all known obstacles
            self.costmap.rebuild(self.facility, slam=self.slam, include_dynamic=True)
            path = self.planner.plan(self.costmap, (self.est_pose.x, self.est_pose.y), target_xy)
        if not path:
            return {"ok": False, "error": f"No collision-free A* path found to {label}"}

        dt = 0.10
        max_steps = 450
        step_counter = 0

        for step in range(max_steps):
            scan = self.lidar.scan(self.true_pose, self.facility, self.rng)
            self.last_scan = scan
            self.est_pose = self.slam.update(self.est_pose, scan, self.true_pose)

            raw_cmd, arrived = self.controller.compute_cmd(self.est_pose, path)
            if arrived:
                if self.record_frames:
                    self._capture_frame(scan, path, active_tool, f"ARRIVED {label}")
                return {
                    "ok": True,
                    "target": label,
                    "steps": step,
                    "pose_xy": [round(self.est_pose.x, 2), round(self.est_pose.y, 2)],
                    "battery_pct": round(self.battery_pct, 1),
                    "slam_rmse_m": round(self.slam.mean_pose_rmse(), 4),
                }

            safety_res = self.safety.filter_twist(raw_cmd, scan)
            if not safety_res.allowed:
                # Dynamic hazard detected in LiDAR envelope -> rebuild costmap with live SLAM and replan!
                self.replans += 1
                self.costmap.rebuild(self.facility, slam=self.slam, include_dynamic=True)
                new_path = self.planner.plan(self.costmap, (self.est_pose.x, self.est_pose.y), target_xy)
                if new_path:
                    path = new_path
                    raw_cmd, _ = self.controller.compute_cmd(self.est_pose, path)
                    cmd = Twist2D(0.0, raw_cmd.angular_z if abs(raw_cmd.angular_z) > 0.2 else 0.9)
                else:
                    cmd = safety_res.clamped_twist or Twist2D(0.0, 0.8)
            else:
                cmd = safety_res.clamped_twist or raw_cmd

            prev_x, prev_y = self.true_pose.x, self.true_pose.y
            self.true_pose = self.kinematics.step_pose(self.true_pose, cmd, dt, slip_noise_std=0.0)
            self.est_pose = self.kinematics.step_pose(self.est_pose, cmd, dt, slip_noise_std=0.015, rng=self.rng)
            seg_dist = math.hypot(self.true_pose.x - prev_x, self.true_pose.y - prev_y)
            self.distance_traveled_m += seg_dist
            self.sim_time_s += dt
            self.battery_pct = max(0.0, self.battery_pct - (0.045 * dt + 0.32 * seg_dist))

            if self.facility.min_obstacle_clearance(self.true_pose.x, self.true_pose.y) < 0.22:
                self.collisions += 1

            step_counter += 1
            if self.record_frames and step_counter % 4 == 0:
                self._capture_frame(scan, path, active_tool, f"TRANSIT -> {label}")

        return {"ok": False, "error": f"Navigation timeout driving to {label}"}

    def _tool_navigate_to_station(self, station_id: str) -> dict[str, Any]:
        st = self.facility.get_station(station_id)
        assert st is not None
        res = self._drive_to_target((st.standoff_x, st.standoff_y), st.station_id, "navigate_to_station")
        if res.get("ok"):
            # Orient sensor bar toward equipment station
            self.true_pose.theta = st.standoff_theta
            self.est_pose.theta = st.standoff_theta
        return res

    def _tool_inspect_station(self, station_id: str) -> dict[str, Any]:
        st = self.facility.get_station(station_id)
        if st is None:
            return {"ok": False, "error": f"Unknown station {station_id}"}

        seed = sum(ord(c) for c in station_id) * 17
        gauge_img = render_pressure_gauge_frame(st.true_pressure_bar, seed=seed)
        thermal_img, thermal_grid = render_thermal_frame(st.true_temp_c, seed=seed)

        gauge_res = self.gauge_cv.read_gauge(gauge_img)
        thermal_res = self.thermal_cv.detect(thermal_grid)
        scene = build_scene_graph(self.est_pose, self.last_scan, station_id=station_id, gauge=gauge_res, thermal=thermal_res)

        if station_id not in self.visited_stations:
            self.visited_stations.append(station_id)

        self.captured_inspections.append(
            CapturedInspection(
                station_id=station_id,
                station_label=st.label,
                gauge_image=gauge_img,
                thermal_image=thermal_img,
                gauge_reading=gauge_res,
                thermal_result=thermal_res,
                scene_graph=scene,
            )
        )
        if self.record_frames:
            flag = "ANOMALY" if scene["active_anomalies"] else "NOMINAL"
            self._capture_frame(self.last_scan, [], "inspect_station", f"CV {station_id}: {flag}")
            self._capture_frame(self.last_scan, [], "inspect_station", f"CV {station_id}: {flag}")

        return {"ok": True, "station_id": station_id, "label": st.label, "scene_graph": scene}

    def _tool_log_incident(self, args: dict[str, Any]) -> dict[str, Any]:
        entry = {
            "incident_id": f"INC-{len(self.incidents) + 1:03d}",
            "sim_time_s": round(self.sim_time_s, 1),
            "station_id": args["station_id"],
            "severity": args["severity"],
            "summary": args["summary"],
            "recommended_action": args["recommended_action"],
        }
        self.incidents.append(entry)
        if self.record_frames:
            self._capture_frame(self.last_scan, [], "log_incident", f"LOGGED {entry['incident_id']} @ {args['station_id']}")
        return {"ok": True, "incident": entry}

    def _tool_return_to_dock(self) -> dict[str, Any]:
        dx, dy, _ = self.facility.dock_pose
        return self._drive_to_target((dx, dy), "DOCK-0", "return_to_dock")

    def _capture_frame(self, scan: LidarScan, path: list[tuple[float, float]], tool: str, status: str) -> None:
        anom_ids = [inc["station_id"] for inc in self.incidents]
        self.frames.append(
            SimulationFrame(
                sim_time_s=self.sim_time_s,
                true_pose=Pose2D(self.true_pose.x, self.true_pose.y, self.true_pose.theta),
                est_pose=Pose2D(self.est_pose.x, self.est_pose.y, self.est_pose.theta),
                scan=scan,
                path=list(path),
                battery_pct=self.battery_pct,
                active_tool=tool,
                status_line=status,
                visited_stations=list(self.visited_stations),
                anomaly_stations=anom_ids,
            )
        )
