"""Calibrated LWIR thermal anomaly detector using adaptive thresholding and BFS blob clustering."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass


@dataclass
class ThermalBlob:
    bbox_xyxy: tuple[int, int, int, int]
    centroid_xy: tuple[float, float]
    area_px: int
    peak_temp_c: float
    mean_temp_c: float
    severity: str  # "WARNING" | "CRITICAL"


@dataclass
class ThermalInspectionResult:
    max_temp_c: float
    ambient_mean_c: float
    status: str  # "NOMINAL" | "WARNING" | "CRITICAL"
    blobs: list[ThermalBlob]


class ThermalAnomalyDetector:
    """Segments localized overheating components from calibrated thermal matrices."""

    def __init__(
        self,
        warning_temp_c: float = 60.0,
        critical_temp_c: float = 68.0,
        min_blob_px: int = 20,
    ) -> None:
        self.warning_temp_c = warning_temp_c
        self.critical_temp_c = critical_temp_c
        self.min_blob_px = min_blob_px

    def detect(self, temp_grid: list[list[float]]) -> ThermalInspectionResult:
        rows = len(temp_grid)
        cols = len(temp_grid[0]) if rows else 0
        if not rows or not cols:
            return ThermalInspectionResult(0.0, 0.0, "NOMINAL", [])

        flat = [t for row in temp_grid for t in row]
        max_temp = max(flat)
        mean_temp = sum(flat) / len(flat)

        visited = [[False for _ in range(cols)] for _ in range(rows)]
        blobs: list[ThermalBlob] = []

        for y in range(rows):
            for x in range(cols):
                if visited[y][x] or temp_grid[y][x] < self.warning_temp_c:
                    continue
                q = deque([(x, y)])
                visited[y][x] = True
                pixels: list[tuple[int, int, float]] = []
                min_x = max_x = x
                min_y = max_y = y

                while q:
                    cx, cy = q.popleft()
                    tval = temp_grid[cy][cx]
                    pixels.append((cx, cy, tval))
                    if cx < min_x: min_x = cx
                    if cx > max_x: max_x = cx
                    if cy < min_y: min_y = cy
                    if cy > max_y: max_y = cy
                    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        nx, ny = cx + dx, cy + dy
                        if 0 <= nx < cols and 0 <= ny < rows and not visited[ny][nx]:
                            if temp_grid[ny][nx] >= self.warning_temp_c:
                                visited[ny][nx] = True
                                q.append((nx, ny))

                if len(pixels) >= self.min_blob_px:
                    peak = max(p[2] for p in pixels)
                    avg = sum(p[2] for p in pixels) / len(pixels)
                    cent_x = sum(p[0] for p in pixels) / len(pixels)
                    cent_y = sum(p[1] for p in pixels) / len(pixels)
                    sev = "CRITICAL" if peak >= self.critical_temp_c else "WARNING"
                    blobs.append(
                        ThermalBlob(
                            bbox_xyxy=(min_x, min_y, max_x, max_y),
                            centroid_xy=(round(cent_x, 1), round(cent_y, 1)),
                            area_px=len(pixels),
                            peak_temp_c=round(peak, 1),
                            mean_temp_c=round(avg, 1),
                            severity=sev,
                        )
                    )

        blobs.sort(key=lambda b: b.peak_temp_c, reverse=True)
        if any(b.severity == "CRITICAL" for b in blobs):
            status = "CRITICAL"
        elif blobs:
            status = "WARNING"
        else:
            status = "NOMINAL"

        return ThermalInspectionResult(
            max_temp_c=round(max_temp, 1),
            ambient_mean_c=round(mean_temp, 1),
            status=status,
            blobs=blobs,
        )
