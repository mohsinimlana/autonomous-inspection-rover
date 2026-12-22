"""Structured Semantic Scene Graph builder fusing LiDAR clearances and CV anomaly outputs."""

from __future__ import annotations

import math
from typing import Any

from rover_core.kinematics import Pose2D
from rover_core.slam_lidar import LidarScan
from .gauge_reader import GaugeReading
from .thermal_detector import ThermalInspectionResult


def build_scene_graph(
    pose: Pose2D,
    scan: LidarScan,
    station_id: str | None = None,
    gauge: GaugeReading | None = None,
    thermal: ThermalInspectionResult | None = None,
) -> dict[str, Any]:
    """Serialize live spatial clearances and visual inspection detections for agentic reasoning."""
    q = math.pi / 4.0
    front = scan.sector_clearance(-q, q)
    left = scan.sector_clearance(q, 3 * q)
    right = scan.sector_clearance(-3 * q, -q)
    rear = min(scan.sector_clearance(3 * q, math.pi), scan.sector_clearance(-math.pi, -3 * q))

    anomalies: list[dict[str, Any]] = []
    if gauge is not None and gauge.status != "NOMINAL":
        anomalies.append({
            "type": "pressure_gauge",
            "station_id": station_id,
            "severity": gauge.status,
            "reading_bar": gauge.pressure_bar,
            "confidence": gauge.confidence,
        })
    if thermal is not None and thermal.status != "NOMINAL":
        anomalies.append({
            "type": "thermal_hotspot",
            "station_id": station_id,
            "severity": thermal.status,
            "peak_temp_c": thermal.max_temp_c,
            "blob_count": len(thermal.blobs),
        })

    return {
        "robot_pose": {
            "x_m": round(pose.x, 3),
            "y_m": round(pose.y, 3),
            "yaw_deg": round(math.degrees(pose.theta), 1),
        },
        "lidar_clearances_m": {
            "front": round(front, 2),
            "left": round(left, 2),
            "right": round(right, 2),
            "rear": round(rear, 2),
            "min_all": round(scan.min_range(), 2),
        },
        "station_id": station_id,
        "gauge_inspection": None if gauge is None else {
            "pressure_bar": gauge.pressure_bar,
            "status": gauge.status,
            "confidence": gauge.confidence,
        },
        "thermal_inspection": None if thermal is None else {
            "max_temp_c": thermal.max_temp_c,
            "status": thermal.status,
            "hotspots": len(thermal.blobs),
        },
        "active_anomalies": anomalies,
    }
