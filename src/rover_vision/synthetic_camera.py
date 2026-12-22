"""Synthetic onboard RGB & LWIR thermal camera renderer for closed-loop CV testing."""

from __future__ import annotations

import math
import random
from PIL import Image, ImageDraw

GAUGE_MIN_BAR = 0.0
GAUGE_MAX_BAR = 8.0
# Calibration angles in standard image coordinates (0 deg = +X right, 90 deg = +Y down):
# 0 bar sits at bottom-left (135 deg), sweeping 270 deg clockwise through top (270 deg) to 8 bar at bottom-right (405 deg).
GAUGE_START_DEG = 135.0
GAUGE_SWEEP_DEG = 270.0


def pressure_to_angle_deg(pressure_bar: float) -> float:
    clamped = max(GAUGE_MIN_BAR, min(GAUGE_MAX_BAR, pressure_bar))
    frac = (clamped - GAUGE_MIN_BAR) / (GAUGE_MAX_BAR - GAUGE_MIN_BAR)
    return GAUGE_START_DEG + frac * GAUGE_SWEEP_DEG


def angle_deg_to_pressure(angle_deg: float) -> float:
    # Unwrap relative to GAUGE_START_DEG
    rel = (angle_deg - GAUGE_START_DEG) % 360.0
    if rel > 315.0:
        rel -= 360.0
    frac = max(0.0, min(1.0, rel / GAUGE_SWEEP_DEG))
    return GAUGE_MIN_BAR + frac * (GAUGE_MAX_BAR - GAUGE_MIN_BAR)


def render_pressure_gauge_frame(
    true_pressure_bar: float,
    width: int = 320,
    height: int = 240,
    seed: int = 42,
) -> Image.Image:
    """Render an industrial dial pressure gauge RGB camera frame with slight sensor variation."""
    rng = random.Random(seed)
    img = Image.new("RGB", (width, height), (36, 42, 49))
    draw = ImageDraw.Draw(img)

    # Subtle industrial pipe background
    draw.rectangle([0, height // 2 - 22, width, height // 2 + 22], fill=(54, 62, 72))
    draw.line([0, height // 2 - 22, width, height // 2 - 22], fill=(78, 88, 100), width=2)
    draw.line([0, height // 2 + 22, width, height // 2 + 22], fill=(26, 30, 36), width=2)

    cx = width // 2 + rng.randint(-6, 6)
    cy = height // 2 + rng.randint(-5, 5)
    r_outer = 84
    r_face = 72

    # Metallic bezel rings
    draw.ellipse([cx - r_outer, cy - r_outer, cx + r_outer, cy + r_outer], fill=(122, 130, 140), outline=(72, 78, 86), width=3)
    draw.ellipse([cx - r_face - 4, cy - r_face - 4, cx + r_face + 4, cy + r_face + 4], fill=(44, 48, 54))
    # Bright dial face
    draw.ellipse([cx - r_face, cy - r_face, cx + r_face, cy + r_face], fill=(244, 243, 238))

    # Red danger zone arc (5.8 bar -> 8.0 bar) along outer perimeter (keeps inner annulus clean for needle)
    danger_start = pressure_to_angle_deg(5.8)
    danger_end = pressure_to_angle_deg(8.0)
    draw.arc(
        [cx - r_face + 4, cy - r_face + 4, cx + r_face - 4, cy + r_face - 4],
        start=danger_start,
        end=danger_end,
        fill=(196, 64, 48),
        width=6,
    )

    # Major & minor tick marks
    for step in range(17):
        bar = step * 0.5
        ang = math.radians(pressure_to_angle_deg(bar))
        is_major = (step % 2 == 0)
        r0 = r_face - (13 if is_major else 8)
        r1 = r_face - 3
        draw.line(
            [cx + r0 * math.cos(ang), cy + r0 * math.sin(ang), cx + r1 * math.cos(ang), cy + r1 * math.sin(ang)],
            fill=(42, 46, 52),
            width=2 if is_major else 1,
        )

    # High-contrast crimson indicator needle
    ang_rad = math.radians(pressure_to_angle_deg(true_pressure_bar))
    tip_x = cx + (r_face - 12) * math.cos(ang_rad)
    tip_y = cy + (r_face - 12) * math.sin(ang_rad)
    tail_x = cx - 14 * math.cos(ang_rad)
    tail_y = cy - 14 * math.sin(ang_rad)
    perp_x = -math.sin(ang_rad) * 3.2
    perp_y = math.cos(ang_rad) * 3.2
    needle_poly = [
        (tip_x, tip_y),
        (cx + perp_x, cy + perp_y),
        (tail_x, tail_y),
        (cx - perp_x, cy - perp_y),
    ]
    draw.polygon(needle_poly, fill=(214, 38, 28))

    # Center pivot cap
    draw.ellipse([cx - 8, cy - 8, cx + 8, cy + 8], fill=(38, 42, 48), outline=(140, 146, 156), width=1)
    return img


def temp_to_ironbow_rgb(temp_c: float, t_min: float = 20.0, t_max: float = 95.0) -> tuple[int, int, int]:
    """Map calibrated temperature (C) to ironbow false-color RGB."""
    u = max(0.0, min(1.0, (temp_c - t_min) / (t_max - t_min)))
    stops = [
        (0.00, (18, 20, 48)),
        (0.25, (64, 34, 118)),
        (0.50, (168, 48, 86)),
        (0.75, (232, 126, 38)),
        (0.92, (250, 214, 86)),
        (1.00, (255, 252, 232)),
    ]
    for i in range(len(stops) - 1):
        u0, c0 = stops[i]
        u1, c1 = stops[i + 1]
        if u <= u1:
            f = (u - u0) / max(u1 - u0, 1e-6)
            return (
                int(c0[0] + (c1[0] - c0[0]) * f),
                int(c0[1] + (c1[1] - c0[1]) * f),
                int(c0[2] + (c1[2] - c0[2]) * f),
            )
    return stops[-1][1]


def render_thermal_frame(
    true_temp_c: float,
    width: int = 160,
    height: int = 120,
    seed: int = 42,
) -> tuple[Image.Image, list[list[float]]]:
    """
    Render a calibrated LWIR thermal camera image AND raw temperature matrix (deg C)
    of an industrial bearing/valve housing.
    """
    rng = random.Random(seed)
    ambient = 28.0
    pipe_temp = min(46.0, max(35.0, true_temp_c * 0.58))
    hx = width * 0.56 + rng.uniform(-10.0, 10.0)
    hy = height * 0.48 + rng.uniform(-8.0, 8.0)
    sigma = 13.5

    temp_grid: list[list[float]] = []
    img = Image.new("RGB", (width, height))
    px = img.load()

    for y in range(height):
        row: list[float] = []
        in_pipe = abs(y - height * 0.50) < 22
        for x in range(width):
            t = pipe_temp if in_pipe else ambient
            # Gaussian bearing thermal plume
            d2 = (x - hx) ** 2 + (y - hy) ** 2
            plume = max(0.0, true_temp_c - t) * math.exp(-d2 / (2.0 * sigma * sigma))
            t += plume + rng.uniform(-0.35, 0.35)
            row.append(t)
            px[x, y] = temp_to_ironbow_rgb(t)
        temp_grid.append(row)

    return img, temp_grid
