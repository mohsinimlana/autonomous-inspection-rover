"""Pixel-level computer vision pressure gauge reader via dial segmentation and polar needle projection."""

from __future__ import annotations

import math
from dataclasses import dataclass
from PIL import Image

from .synthetic_camera import GAUGE_START_DEG, GAUGE_SWEEP_DEG, angle_deg_to_pressure


@dataclass
class GaugeReading:
    pressure_bar: float
    needle_angle_deg: float
    dial_center_xy: tuple[float, float]
    dial_radius_px: float
    needle_tip_xy: tuple[float, float]
    confidence: float
    status: str  # "NOMINAL" | "WARNING" | "OVERPRESSURE"


class GaugeReaderCV:
    """
    Pure pixel-processing dial gauge reader:
      1. Segments bright circular dial face from dark metallic housing.
      2. Computes dial centroid & radius from foreground moments.
      3. Performs polar radial projection across [135 deg .. 405 deg] searching for
         high red-chromaticity indicator needle response.
      4. Refines sub-degree peak via quadratic interpolation and maps to calibrated bar.
    """

    def __init__(self, warning_bar: float = 5.5, overpressure_bar: float = 5.8) -> None:
        self.warning_bar = warning_bar
        self.overpressure_bar = overpressure_bar

    def read_gauge(self, image: Image.Image) -> GaugeReading:
        rgb = image.convert("RGB")
        w, h = rgb.size
        px = rgb.load()

        # Step 1: Segment bright dial face pixels (high luminance, low saturation)
        sum_x = 0.0
        sum_y = 0.0
        count = 0
        min_x, max_x = w, 0
        min_y, max_y = h, 0
        for y in range(h):
            for x in range(w):
                r, g, b = px[x, y]
                lum = 0.299 * r + 0.587 * g + 0.114 * b
                sat = max(r, g, b) - min(r, g, b)
                if lum > 205 and sat < 35:
                    sum_x += x
                    sum_y += y
                    count += 1
                    if x < min_x: min_x = x
                    if x > max_x: max_x = x
                    if y < min_y: min_y = y
                    if y > max_y: max_y = y

        if count < 200:
            return GaugeReading(0.0, GAUGE_START_DEG, (w * 0.5, h * 0.5), 1.0, (w * 0.5, h * 0.5), 0.0, "NOMINAL")

        cx = sum_x / count
        cy = sum_y / count
        radius = 0.25 * ((max_x - min_x) + (max_y - min_y))

        # Step 2: Polar ray needle score sweep across calibrated [135 .. 405] deg
        r_start = max(10, int(radius * 0.22))
        r_end = max(r_start + 8, int(radius * 0.78))
        angles = [GAUGE_START_DEG + k for k in range(int(GAUGE_SWEEP_DEG) + 1)]
        scores: list[float] = []

        for deg in angles:
            rad = math.radians(deg)
            ca, sa = math.cos(rad), math.sin(rad)
            ray_score = 0.0
            samples = 0
            for rr in range(r_start, r_end, 2):
                sx = int(round(cx + rr * ca))
                sy = int(round(cy + rr * sa))
                if 0 <= sx < w and 0 <= sy < h:
                    r, g, b = px[sx, sy]
                    # Crimson needle stands out strongly in red excess over green/blue
                    redness = r - 0.5 * (g + b)
                    if redness > 50:
                        ray_score += redness
                    samples += 1
            scores.append(ray_score / max(samples, 1))

        best_idx = max(range(len(scores)), key=lambda i: scores[i])
        best_score = scores[best_idx]

        # Step 3: Parabolic sub-degree peak interpolation
        refined_deg = angles[best_idx]
        if 0 < best_idx < len(scores) - 1:
            y0, y1, y2 = scores[best_idx - 1], scores[best_idx], scores[best_idx + 1]
            denom = (y0 - 2.0 * y1 + y2)
            if abs(denom) > 1e-6:
                delta = 0.5 * (y0 - y2) / denom
                refined_deg += max(-0.5, min(0.5, delta))

        mean_score = sum(scores) / max(len(scores), 1)
        snr = best_score / max(mean_score, 1.0)
        confidence = max(0.0, min(0.99, 1.0 - 1.0 / max(snr, 1.01)))

        pressure = round(angle_deg_to_pressure(refined_deg), 2)
        if pressure >= self.overpressure_bar:
            status = "OVERPRESSURE"
        elif pressure >= self.warning_bar:
            status = "WARNING"
        else:
            status = "NOMINAL"

        tip_rad = math.radians(refined_deg)
        tip_x = cx + (radius * 0.80) * math.cos(tip_rad)
        tip_y = cy + (radius * 0.80) * math.sin(tip_rad)

        return GaugeReading(
            pressure_bar=pressure,
            needle_angle_deg=round(refined_deg, 2),
            dial_center_xy=(round(cx, 1), round(cy, 1)),
            dial_radius_px=round(radius, 1),
            needle_tip_xy=(round(tip_x, 1), round(tip_y, 1)),
            confidence=round(confidence, 3),
            status=status,
        )
