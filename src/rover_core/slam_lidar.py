"""360-degree 2D LiDAR raycast simulator and log-odds Bayesian Occupancy Grid SLAM."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from .facility_env import IndustrialFacility
from .kinematics import Pose2D, normalize_angle


@dataclass
class LidarScan:
    angles_rad: list[float]
    ranges_m: list[float]
    max_range_m: float
    hit_flags: list[bool]

    def min_range(self) -> float:
        return min(self.ranges_m) if self.ranges_m else self.max_range_m

    def sector_clearance(self, min_angle: float, max_angle: float) -> float:
        vals = [
            r for a, r in zip(self.angles_rad, self.ranges_m)
            if min_angle <= normalize_angle(a) <= max_angle
        ]
        return min(vals) if vals else self.max_range_m


def ray_aabb(ox: float, oy: float, dx: float, dy: float, box: tuple[float, float, float, float]) -> float | None:
    x0, y0, x1, y1 = box
    tmin, tmax = 0.0, 1e9
    if abs(dx) < 1e-9:
        if ox < x0 or ox > x1:
            return None
    else:
        tx1 = (x0 - ox) / dx
        tx2 = (x1 - ox) / dx
        tmin = max(tmin, min(tx1, tx2))
        tmax = min(tmax, max(tx1, tx2))
    if abs(dy) < 1e-9:
        if oy < y0 or oy > y1:
            return None
    else:
        ty1 = (y0 - oy) / dy
        ty2 = (y1 - oy) / dy
        tmin = max(tmin, min(ty1, ty2))
        tmax = min(tmax, max(ty1, ty2))
    if tmax >= tmin and tmin > 0.0:
        return tmin
    return None


class LidarSimulator:
    """Simulates a 360-degree planar LiDAR scan against facility geometry."""

    def __init__(self, num_beams: int = 72, max_range_m: float = 8.0, range_noise_std: float = 0.012) -> None:
        self.num_beams = num_beams
        self.max_range_m = max_range_m
        self.range_noise_std = range_noise_std

    def scan(self, pose: Pose2D, facility: IndustrialFacility, rng: random.Random | None = None) -> LidarScan:
        boxes = facility.all_raycast_boxes()
        angles: list[float] = []
        ranges: list[float] = []
        hits: list[bool] = []
        for i in range(self.num_beams):
            rel = -math.pi + 2.0 * math.pi * i / self.num_beams
            ang = pose.theta + rel
            dx, dy = math.cos(ang), math.sin(ang)
            best = self.max_range_m
            hit = False
            for box in boxes:
                d = ray_aabb(pose.x, pose.y, dx, dy, box)
                if d is not None and d < best:
                    best = d
                    hit = True
            if hit and self.range_noise_std > 0.0 and rng is not None:
                best = max(0.18, min(self.max_range_m, best + rng.gauss(0.0, self.range_noise_std)))
            angles.append(rel)
            ranges.append(best)
            hits.append(hit)
        return LidarScan(angles, ranges, self.max_range_m, hits)


def bresenham(x0: int, y0: int, x1: int, y1: int) -> list[tuple[int, int]]:
    pts: list[tuple[int, int]] = []
    dx, dy = abs(x1 - x0), abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy
    x, y = x0, y0
    while True:
        pts.append((x, y))
        if x == x1 and y == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x += sx
        if e2 < dx:
            err += dx
            y += sy
    return pts


class OccupancyGridSLAM:
    """
    Bayesian log-odds 2D occupancy grid mapper with correlative scan-matching
    pose refinement against accumulated map structure.
    """

    def __init__(self, width_m: float = 14.0, height_m: float = 10.0, resolution_m: float = 0.20) -> None:
        self.width_m = width_m
        self.height_m = height_m
        self.resolution = resolution_m
        self.cols = int(round(width_m / resolution_m))
        self.rows = int(round(height_m / resolution_m))
        self.log_odds = [[0.0 for _ in range(self.cols)] for _ in range(self.rows)]
        self.l_occ = 0.90
        self.l_free = -0.35
        self.l_min = -3.0
        self.l_max = 4.5
        self.scans_integrated = 0
        self.rmse_history: list[float] = []

    def world_to_grid(self, x: float, y: float) -> tuple[int, int]:
        gx = max(0, min(self.cols - 1, int(x / self.resolution)))
        gy = max(0, min(self.rows - 1, int(y / self.resolution)))
        return gx, gy

    def occupancy_prob(self, gx: int, gy: int) -> float:
        l = self.log_odds[gy][gx]
        return 1.0 - 1.0 / (1.0 + math.exp(l))

    def is_occupied_cell(self, gx: int, gy: int, threshold: float = 0.65) -> bool:
        if gx < 0 or gy < 0 or gx >= self.cols or gy >= self.rows:
            return True
        return self.occupancy_prob(gx, gy) >= threshold

    def _score_pose(self, pose: Pose2D, scan: LidarScan) -> float:
        score = 0.0
        inv_res = 1.0 / self.resolution
        cols, rows = self.cols, self.rows
        grid = self.log_odds
        for rel, dist, hit in zip(scan.angles_rad, scan.ranges_m, scan.hit_flags):
            if not hit:
                continue
            ang = pose.theta + rel
            hx = pose.x + dist * math.cos(ang)
            hy = pose.y + dist * math.sin(ang)
            gx = int(hx * inv_res)
            gy = int(hy * inv_res)
            if not (0 <= gx < cols and 0 <= gy < rows):
                continue
            lo = grid[gy][gx]
            if lo > 0.2:
                score += min(lo, 3.0)
            else:
                best_nb = 0.0
                for dx, dy, w in ((1, 0, 0.55), (-1, 0, 0.55), (0, 1, 0.55), (0, -1, 0.55),
                                  (1, 1, 0.28), (1, -1, 0.28), (-1, 1, 0.28), (-1, -1, 0.28)):
                    nx, ny = gx + dx, gy + dy
                    if 0 <= nx < cols and 0 <= ny < rows and grid[ny][nx] > 0.2:
                        val = w * min(grid[ny][nx], 3.0)
                        if val > best_nb:
                            best_nb = val
                score += best_nb
        return score

    def refine_pose(self, odom_pose: Pose2D, scan: LidarScan) -> Pose2D:
        """Two-stage coarse-to-fine correlative scan-matching against accumulated occupancy grid."""
        if self.scans_integrated < 2:
            return odom_pose
        best_pose = odom_pose
        best_score = self._score_pose(odom_pose, scan)

        # Stage 1 (coarse) -> Stage 2 (fine)
        for step_xy, step_th, min_gain in ((0.05, 0.03, 0.08), (0.018, 0.010, 0.04)):
            base = best_pose
            for dx in (-step_xy, 0.0, step_xy):
                for dy in (-step_xy, 0.0, step_xy):
                    for dth in (-step_th, 0.0, step_th):
                        if dx == 0.0 and dy == 0.0 and dth == 0.0:
                            continue
                        cand = Pose2D(base.x + dx, base.y + dy, normalize_angle(base.theta + dth))
                        sc = self._score_pose(cand, scan)
                        if sc > best_score + min_gain:
                            best_score = sc
                            best_pose = cand
        return best_pose

    def update(self, est_pose: Pose2D, scan: LidarScan, true_pose: Pose2D | None = None) -> Pose2D:
        """Refines pose via scan-matching, integrates raycasts into log-odds grid, and logs RMSE."""
        refined = self.refine_pose(est_pose, scan)
        sx, sy = self.world_to_grid(refined.x, refined.y)
        for rel, dist, hit in zip(scan.angles_rad, scan.ranges_m, scan.hit_flags):
            ang = refined.theta + rel
            ex = refined.x + dist * math.cos(ang)
            ey = refined.y + dist * math.sin(ang)
            gx, gy = self.world_to_grid(ex, ey)
            ray_cells = bresenham(sx, sy, gx, gy)
            for cx, cy in ray_cells[:-1]:
                self.log_odds[cy][cx] = max(self.l_min, self.log_odds[cy][cx] + self.l_free)
            if hit:
                self.log_odds[gy][gx] = min(self.l_max, self.log_odds[gy][gx] + self.l_occ)
        self.scans_integrated += 1
        if true_pose is not None:
            err = math.hypot(refined.x - true_pose.x, refined.y - true_pose.y)
            self.rmse_history.append(err)
        return refined

    def mean_pose_rmse(self) -> float:
        if not self.rmse_history:
            return 0.0
        return (sum(e * e for e in self.rmse_history) / len(self.rmse_history)) ** 0.5

    def mapped_coverage_ratio(self) -> float:
        known = sum(1 for row in self.log_odds for v in row if abs(v) > 0.2)
        return known / (self.cols * self.rows)
