"""Onboard computer vision perception: pressure gauge needle reader, thermal hotspot detector, and scene graph."""

from .synthetic_camera import render_pressure_gauge_frame, render_thermal_frame
from .gauge_reader import GaugeReading, GaugeReaderCV
from .thermal_detector import ThermalBlob, ThermalInspectionResult, ThermalAnomalyDetector
from .scene_graph import build_scene_graph

__all__ = [
    "render_pressure_gauge_frame",
    "render_thermal_frame",
    "GaugeReading",
    "GaugeReaderCV",
    "ThermalBlob",
    "ThermalInspectionResult",
    "ThermalAnomalyDetector",
    "build_scene_graph",
]
