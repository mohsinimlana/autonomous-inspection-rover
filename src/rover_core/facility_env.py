"""Simulated industrial inspection facility with equipment skids, gauge/thermal stations, and dynamic hazards."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ObstacleBox:
    name: str
    x0: float
    y0: float
    x1: float
    y1: float
    dynamic: bool = False

    def contains_point(self, x: float, y: float, margin: float = 0.0) -> bool:
        return (self.x0 - margin) <= x <= (self.x1 + margin) and (self.y0 - margin) <= y <= (self.y1 + margin)


@dataclass
class InspectionStation:
    station_id: str
    label: str
    zone: str
    standoff_x: float
    standoff_y: float
    standoff_theta: float
    asset_type: str  # "pressure_gauge" | "thermal_bearing" | "combined"
    true_pressure_bar: float  # nominal <= 5.5 bar, overpressure > 5.8 bar
    true_temp_c: float        # nominal <= 55 C, anomaly > 65 C


@dataclass
class IndustrialFacility:
    """14m x 10m industrial utility plant shared by Python sim and Gazebo SDF."""

    width: float = 14.0
    height: float = 10.0
    dock_pose: tuple[float, float, float] = (1.3, 1.3, 0.0)
    obstacles: list[ObstacleBox] = field(default_factory=list)
    stations: list[InspectionStation] = field(default_factory=list)

    @classmethod
    def default_plant(cls, inject_corridor_hazard: bool = False) -> "IndustrialFacility":
        obstacles = [
            ObstacleBox("boiler_skid_a", 2.8, 2.4, 5.8, 4.2),
            ObstacleBox("compressor_skid_b", 8.0, 2.2, 11.2, 4.1),
            ObstacleBox("pump_manifold_c", 3.0, 6.0, 6.2, 7.9),
            ObstacleBox("heat_exchanger_d", 8.4, 5.9, 11.4, 7.8),
        ]
        if inject_corridor_hazard:
            # Temporary maintenance barricade blocking the central horizontal corridor
            obstacles.append(ObstacleBox("temp_maintenance_barrier", 6.2, 4.45, 7.7, 5.55, dynamic=True))

        stations = [
            InspectionStation("ST-01", "Boiler Feed Valve", "ZONE-A", 2.1, 3.3, 0.0, "combined", 4.20, 44.5),
            InspectionStation("ST-02", "North Pump Manifold", "ZONE-A", 4.6, 8.7, -1.57, "pressure_gauge", 4.85, 41.0),
            InspectionStation("ST-03", "High-Press Relief Valve", "ZONE-B", 9.6, 8.7, -1.57, "combined", 6.85, 51.2),
            InspectionStation("ST-04", "East Exchanger Outlet", "ZONE-B", 12.4, 6.8, 3.14, "thermal_bearing", 3.90, 48.0),
            InspectionStation("ST-05", "Compressor Bearing #2", "ZONE-C", 12.4, 3.1, 3.14, "combined", 4.60, 78.4),
            InspectionStation("ST-06", "South Return Header", "ZONE-C", 7.0, 1.3, 1.57, "pressure_gauge", 4.10, 39.5),
        ]
        return cls(obstacles=obstacles, stations=stations)

    def get_station(self, station_id: str) -> InspectionStation | None:
        for st in self.stations:
            if st.station_id == station_id:
                return st
        return None

    def add_dynamic_hazard(self, box: ObstacleBox) -> None:
        self.obstacles.append(box)

    def all_raycast_boxes(self) -> list[tuple[float, float, float, float]]:
        boxes = [(o.x0, o.y0, o.x1, o.y1) for o in self.obstacles]
        t = 0.5
        # Perimeter boundary walls
        boxes.extend([
            (-t, -t, 0.0, self.height + t),
            (self.width, -t, self.width + t, self.height + t),
            (-t, -t, self.width + t, 0.0),
            (-t, self.height, self.width + t, self.height + t),
        ])
        return boxes

    def min_obstacle_clearance(self, x: float, y: float) -> float:
        """Exact Euclidean distance from point (x, y) to nearest wall or obstacle."""
        best = min(x, self.width - x, y, self.height - y)
        for o in self.obstacles:
            dx = max(o.x0 - x, 0.0, x - o.x1)
            dy = max(o.y0 - y, 0.0, y - o.y1)
            d = (dx * dx + dy * dy) ** 0.5
            if d < best:
                best = d
        return best
