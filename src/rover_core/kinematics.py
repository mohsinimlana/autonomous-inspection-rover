"""4WD skid-steer / differential-drive kinematics and dead-reckoning odometry."""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path


def normalize_angle(angle: float) -> float:
    """Wrap angle to [-pi, pi]."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


@dataclass
class Pose2D:
    x: float
    y: float
    theta: float  # radians, ROS REP-103 (+X forward, +Y left)

    def distance_to(self, other_x: float, other_y: float) -> float:
        return math.hypot(other_x - self.x, other_y - self.y)


@dataclass
class Twist2D:
    linear_x: float   # m/s
    angular_z: float  # rad/s


@dataclass
class WheelVelocities:
    left_radps: float
    right_radps: float


class DifferentialDriveKinematics:
    """Forward/inverse kinematics and exact Runge-Kutta midpoint pose integration."""

    def __init__(
        self,
        wheel_radius: float = 0.088,
        track_width: float = 0.430,
        max_linear_vel: float = 1.20,
        max_angular_vel: float = 1.65,
    ) -> None:
        self.wheel_radius = wheel_radius
        self.track_width = track_width
        self.max_linear_vel = max_linear_vel
        self.max_angular_vel = max_angular_vel

    @classmethod
    def from_cad_params(cls, params_path: str | Path) -> "DifferentialDriveKinematics":
        data = json.loads(Path(params_path).read_text(encoding="utf-8"))
        dt = data["drivetrain"]
        return cls(
            wheel_radius=dt["wheel_radius"],
            track_width=dt["track_width"],
            max_linear_vel=dt["max_linear_vel_mps"],
            max_angular_vel=dt["max_angular_vel_radps"],
        )

    def clamp_twist(self, twist: Twist2D) -> Twist2D:
        v = max(-self.max_linear_vel, min(self.max_linear_vel, twist.linear_x))
        w = max(-self.max_angular_vel, min(self.max_angular_vel, twist.angular_z))
        return Twist2D(v, w)

    def inverse_kinematics(self, twist: Twist2D) -> WheelVelocities:
        """Convert body twist (v, omega) to left/right wheel angular velocities (rad/s)."""
        clamped = self.clamp_twist(twist)
        v_left = clamped.linear_x - 0.5 * clamped.angular_z * self.track_width
        v_right = clamped.linear_x + 0.5 * clamped.angular_z * self.track_width
        return WheelVelocities(
            left_radps=v_left / self.wheel_radius,
            right_radps=v_right / self.wheel_radius,
        )

    def forward_kinematics(self, wheels: WheelVelocities) -> Twist2D:
        """Convert wheel angular velocities (rad/s) back to body twist (v, omega)."""
        v_left = wheels.left_radps * self.wheel_radius
        v_right = wheels.right_radps * self.wheel_radius
        return Twist2D(
            linear_x=0.5 * (v_left + v_right),
            angular_z=(v_right - v_left) / self.track_width,
        )

    def step_pose(
        self,
        pose: Pose2D,
        twist: Twist2D,
        dt: float,
        slip_noise_std: float = 0.0,
        rng: random.Random | None = None,
    ) -> Pose2D:
        """Integrate 2D pose using midpoint RK2 over timestep dt."""
        clamped = self.clamp_twist(twist)
        v = clamped.linear_x
        w = clamped.angular_z
        if slip_noise_std > 0.0 and rng is not None:
            v += rng.gauss(0.0, slip_noise_std * max(abs(v), 0.05))
            w += rng.gauss(0.0, slip_noise_std * max(abs(w), 0.08))

        mid_theta = pose.theta + 0.5 * w * dt
        nx = pose.x + v * math.cos(mid_theta) * dt
        ny = pose.y + v * math.sin(mid_theta) * dt
        nt = normalize_angle(pose.theta + w * dt)
        return Pose2D(nx, ny, nt)
