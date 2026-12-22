"""Deterministic safety guardrail mediating between the AI mission agent and robot actuation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from rover_core.facility_env import IndustrialFacility
from rover_core.kinematics import Twist2D
from rover_core.slam_lidar import LidarScan


@dataclass(frozen=True)
class SafetyLimits:
    max_linear_vel_mps: float = 1.20
    max_angular_vel_radps: float = 1.65
    min_lidar_clearance_m: float = 0.35
    min_battery_reserve_pct: float = 18.0
    boundary_margin_m: float = 0.30


@dataclass
class SafetyCheckResult:
    allowed: bool
    reason: str
    clamped_twist: Twist2D | None = None


@dataclass
class SafetyEnvelope:
    """
    Independent deterministic supervisor that validates every tool request
    and every velocity command before physical or simulated actuation.
    """

    limits: SafetyLimits = field(default_factory=SafetyLimits)
    audit_log: list[dict[str, Any]] = field(default_factory=list)

    def validate_tool_call(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        facility: IndustrialFacility,
        battery_pct: float,
    ) -> SafetyCheckResult:
        # Mandatory low-battery return-to-dock interlock
        if battery_pct <= self.limits.min_battery_reserve_pct and tool_name == "navigate_to_station":
            res = SafetyCheckResult(
                False,
                f"Blocked navigate_to_station: battery {battery_pct:.1f}% <= reserve {self.limits.min_battery_reserve_pct:.1f}% (return_to_dock required)",
            )
            self._record("tool_call", tool_name, arguments, res)
            return res

        if tool_name == "navigate_to_station":
            sid = arguments.get("station_id")
            st = facility.get_station(sid) if isinstance(sid, str) else None
            if st is None:
                res = SafetyCheckResult(False, f"Rejected unknown station_id '{sid}'")
                self._record("tool_call", tool_name, arguments, res)
                return res
            m = self.limits.boundary_margin_m
            if not (m <= st.standoff_x <= facility.width - m and m <= st.standoff_y <= facility.height - m):
                res = SafetyCheckResult(False, f"Target standoff ({st.standoff_x}, {st.standoff_y}) violates facility boundary margin")
                self._record("tool_call", tool_name, arguments, res)
                return res

        if tool_name == "navigate_to_xy":
            x = arguments.get("x")
            y = arguments.get("y")
            if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
                res = SafetyCheckResult(False, "Invalid non-numeric coordinates")
                self._record("tool_call", tool_name, arguments, res)
                return res
            m = self.limits.boundary_margin_m
            if not (m <= x <= facility.width - m and m <= y <= facility.height - m):
                res = SafetyCheckResult(False, f"Target ({x}, {y}) outside safe facility bounds")
                self._record("tool_call", tool_name, arguments, res)
                return res
            if facility.min_obstacle_clearance(x, y) < self.limits.min_lidar_clearance_m:
                res = SafetyCheckResult(False, f"Target ({x}, {y}) violates obstacle clearance envelope")
                self._record("tool_call", tool_name, arguments, res)
                return res

        res = SafetyCheckResult(True, "OK")
        self._record("tool_call", tool_name, arguments, res)
        return res

    def filter_twist(self, proposed: Twist2D, scan: LidarScan) -> SafetyCheckResult:
        """Clamp velocity limits and trigger forward obstacle brake if LiDAR clearance drops below envelope."""
        v = max(-self.limits.max_linear_vel_mps, min(self.limits.max_linear_vel_mps, proposed.linear_x))
        w = max(-self.limits.max_angular_vel_radps, min(self.limits.max_angular_vel_radps, proposed.angular_z))

        front_clear = scan.sector_clearance(-0.55, 0.55)
        if v > 0.0 and front_clear < self.limits.min_lidar_clearance_m:
            res = SafetyCheckResult(
                False,
                f"Emergency forward stop: front LiDAR clearance {front_clear:.2f}m < {self.limits.min_lidar_clearance_m:.2f}m",
                clamped_twist=Twist2D(0.0, w),
            )
            self._record("twist", "cmd_vel", {"v": proposed.linear_x, "w": proposed.angular_z}, res)
            return res

        if v > 0.0 and front_clear < self.limits.min_lidar_clearance_m * 1.8:
            scale = (front_clear - self.limits.min_lidar_clearance_m) / (self.limits.min_lidar_clearance_m * 0.8)
            v *= max(0.25, min(1.0, scale))

        return SafetyCheckResult(True, "OK", clamped_twist=Twist2D(v, w))

    def _record(self, kind: str, name: str, payload: dict[str, Any], result: SafetyCheckResult) -> None:
        self.audit_log.append({
            "kind": kind,
            "name": name,
            "payload": payload,
            "allowed": result.allowed,
            "reason": result.reason,
        })
