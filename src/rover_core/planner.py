"""Nav2-style Inflation Costmap, 8-connected A* Global Planner, and Pure-Pursuit Local Controller."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

from .facility_env import IndustrialFacility
from .kinematics import Pose2D, Twist2D, normalize_angle
from .slam_lidar import OccupancyGridSLAM


class InflationCostmap:
    """2D navigation costmap combining lethal obstacle inflation and soft corridor-centering costs."""

    LETHAL = 254

    def __init__(
        self,
        width_m: float = 14.0,
        height_m: float = 10.0,
        resolution_m: float = 0.20,
        inflation_radius_m: float = 0.44,
        soft_radius_m: float = 0.90,
    ) -> None:
        self.width_m = width_m
        self.height_m = height_m
        self.resolution = resolution_m
        self.inflation_radius = inflation_radius_m
        self.soft_radius = soft_radius_m
        self.cols = int(round(width_m / resolution_m))
        self.rows = int(round(height_m / resolution_m))
        self.costs = [[0 for _ in range(self.cols)] for _ in range(self.rows)]

    def world_to_grid(self, x: float, y: float) -> tuple[int, int]:
        return (
            max(0, min(self.cols - 1, int(x / self.resolution))),
            max(0, min(self.rows - 1, int(y / self.resolution))),
        )

    def grid_to_world(self, gx: int, gy: int) -> tuple[float, float]:
        return ((gx + 0.5) * self.resolution, (gy + 0.5) * self.resolution)

    def rebuild(self, facility: IndustrialFacility, slam: OccupancyGridSLAM | None = None, include_dynamic: bool = True) -> None:
        """Build lethal + soft proximity costmap from static floorplan and live SLAM obstacles."""
        for gy in range(self.rows):
            wy = (gy + 0.5) * self.resolution
            for gx in range(self.cols):
                wx = (gx + 0.5) * self.resolution
                # Distance to walls & known obstacles
                d = min(wx, self.width_m - wx, wy, self.height_m - wy)
                for ob in facility.obstacles:
                    if ob.dynamic and not include_dynamic:
                        continue
                    dx = max(ob.x0 - wx, 0.0, wx - ob.x1)
                    dy = max(ob.y0 - wy, 0.0, wy - ob.y1)
                    od = math.hypot(dx, dy)
                    if od < d:
                        d = od

                if d <= self.inflation_radius:
                    self.costs[gy][gx] = self.LETHAL
                elif d < self.soft_radius:
                    ratio = (self.soft_radius - d) / (self.soft_radius - self.inflation_radius)
                    self.costs[gy][gx] = int(120 * ratio * ratio)
                else:
                    self.costs[gy][gx] = 0

        # Fuse newly observed dynamic SLAM occupied cells (handles differing SLAM/costmap resolutions)
        if slam is not None:
            rad_cells = int(math.ceil(self.inflation_radius / self.resolution))
            for sy in range(slam.rows):
                wy = (sy + 0.5) * slam.resolution
                for sx in range(slam.cols):
                    if slam.is_occupied_cell(sx, sy, threshold=0.75):
                        wx = (sx + 0.5) * slam.resolution
                        cgx, cgy = self.world_to_grid(wx, wy)
                        for dy in range(-rad_cells, rad_cells + 1):
                            for dx in range(-rad_cells, rad_cells + 1):
                                nx, ny = cgx + dx, cgy + dy
                                if 0 <= nx < self.cols and 0 <= ny < self.rows:
                                    dist = math.hypot(dx, dy) * self.resolution
                                    if dist <= self.inflation_radius:
                                        self.costs[ny][nx] = self.LETHAL


class AStarPlanner:
    """8-connected A* planner with costmap proximity weighting and smooth path thinning."""

    NEIGHBORS = [
        (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
        (1, 1, 1.4142), (1, -1, 1.4142), (-1, 1, 1.4142), (-1, -1, 1.4142),
    ]

    def plan(
        self,
        costmap: InflationCostmap,
        start_xy: tuple[float, float],
        goal_xy: tuple[float, float],
    ) -> list[tuple[float, float]]:
        start = costmap.world_to_grid(*start_xy)
        goal = costmap.world_to_grid(*goal_xy)

        if costmap.costs[goal[1]][goal[0]] >= InflationCostmap.LETHAL:
            return []

        open_heap: list[tuple[float, tuple[int, int]]] = [(0.0, start)]
        came_from: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
        g_score: dict[tuple[int, int], float] = {start: 0.0}

        while open_heap:
            _, current = heapq.heappop(open_heap)
            if current == goal:
                break
            cx, cy = current
            cur_g = g_score[current]

            for dx, dy, step_cost in self.NEIGHBORS:
                nx, ny = cx + dx, cy + dy
                if not (0 <= nx < costmap.cols and 0 <= ny < costmap.rows):
                    continue
                cell_cost = costmap.costs[ny][nx]
                if cell_cost >= InflationCostmap.LETHAL:
                    continue
                # Prevent corner-cutting through diagonal lethal cells
                if dx != 0 and dy != 0:
                    if costmap.costs[cy][nx] >= InflationCostmap.LETHAL or costmap.costs[ny][cx] >= InflationCostmap.LETHAL:
                        continue

                tentative = cur_g + step_cost * (1.0 + cell_cost * 0.025)
                nxt = (nx, ny)
                if tentative < g_score.get(nxt, float("inf")):
                    came_from[nxt] = current
                    g_score[nxt] = tentative
                    h = math.hypot(goal[0] - nx, goal[1] - ny)
                    heapq.heappush(open_heap, (tentative + h, nxt))

        if goal not in came_from:
            return []

        raw_cells: list[tuple[int, int]] = []
        node: tuple[int, int] | None = goal
        while node is not None:
            raw_cells.append(node)
            node = came_from[node]
        raw_cells.reverse()

        world_pts = [costmap.grid_to_world(gx, gy) for gx, gy in raw_cells]
        world_pts[0] = start_xy
        world_pts[-1] = goal_xy
        return self._smooth_path(world_pts)

    @staticmethod
    def _smooth_path(pts: list[tuple[float, float]], iterations: int = 3) -> list[tuple[float, float]]:
        if len(pts) <= 2:
            return pts
        smoothed = list(pts)
        for _ in range(iterations):
            nxt = [smoothed[0]]
            for i in range(1, len(smoothed) - 1):
                x = 0.25 * smoothed[i - 1][0] + 0.5 * smoothed[i][0] + 0.25 * smoothed[i + 1][0]
                y = 0.25 * smoothed[i - 1][1] + 0.5 * smoothed[i][1] + 0.25 * smoothed[i + 1][1]
                nxt.append((x, y))
            nxt.append(smoothed[-1])
            smoothed = nxt
        return smoothed


@dataclass
class PurePursuitController:
    """Closed-loop Pure-Pursuit local trajectory tracker with curvature speed regulation."""

    lookahead_m: float = 0.65
    cruise_speed_mps: float = 0.88
    max_angular_radps: float = 1.45
    goal_tolerance_m: float = 0.16

    def compute_cmd(self, pose: Pose2D, path: list[tuple[float, float]]) -> tuple[Twist2D, bool]:
        if not path:
            return Twist2D(0.0, 0.0), True

        gx, gy = path[-1]
        dist_goal = pose.distance_to(gx, gy)
        if dist_goal <= self.goal_tolerance_m:
            return Twist2D(0.0, 0.0), True

        # Find closest index then advance along path to lookahead point
        closest_idx = min(range(len(path)), key=lambda i: pose.distance_to(path[i][0], path[i][1]))
        target = path[-1]
        for i in range(closest_idx, len(path)):
            if pose.distance_to(path[i][0], path[i][1]) >= self.lookahead_m:
                target = path[i]
                break

        dx = target[0] - pose.x
        dy = target[1] - pose.y
        desired_heading = math.atan2(dy, dx)
        heading_err = normalize_angle(desired_heading - pose.theta)

        # Turn in place if sharply misaligned
        if abs(heading_err) > 0.75:
            w = max(-self.max_angular_radps, min(self.max_angular_radps, 2.0 * heading_err))
            return Twist2D(0.08, w), False

        ld = max(math.hypot(dx, dy), 0.2)
        curvature = 2.0 * math.sin(heading_err) / ld
        speed_scale = max(0.30, 1.0 - 0.55 * abs(heading_err))
        if dist_goal < 0.8:
            speed_scale *= max(0.28, dist_goal / 0.8)
        v = self.cruise_speed_mps * speed_scale
        w = max(-self.max_angular_radps, min(self.max_angular_radps, v * curvature + 0.65 * heading_err))
        return Twist2D(v, w), False
