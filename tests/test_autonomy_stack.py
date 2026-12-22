"""End-to-end unit and integration tests spanning CAD/URDF, Kinematics, SLAM, CV, Safety, and Agentic AI."""

from __future__ import annotations

import json
import math
import struct
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from rover_agent.safety_envelope import SafetyEnvelope
from rover_agent.supervisor import MissionSupervisor
from rover_agent.tools import RoverSimulationRuntime
from rover_core.facility_env import IndustrialFacility
from rover_core.kinematics import DifferentialDriveKinematics, Pose2D, Twist2D
from rover_core.planner import AStarPlanner, InflationCostmap
from rover_core.slam_lidar import LidarScan, LidarSimulator, OccupancyGridSLAM
from rover_vision.gauge_reader import GaugeReaderCV
from rover_vision.synthetic_camera import render_pressure_gauge_frame, render_thermal_frame
from rover_vision.thermal_detector import ThermalAnomalyDetector


class TestCADAndURDFSync(unittest.TestCase):
    def test_cad_exports_and_urdf_consistency(self):
        params = json.loads((ROOT / "cad/rover_params.json").read_text(encoding="utf-8"))
        glb = (ROOT / "cad/exports/autonomous_inspection_rover.glb").read_bytes()
        stl = (ROOT / "cad/exports/autonomous_inspection_rover.stl").read_bytes()
        step = (ROOT / "cad/exports/autonomous_inspection_rover.step").read_text(encoding="utf-8")
        bom = json.loads((ROOT / "cad/exports/bom_inertia.json").read_text(encoding="utf-8"))

        # Valid GLB header (magic "glTF", version 2)
        magic, version, total_len = struct.unpack("<III", glb[:12])
        self.assertEqual(magic, 0x46546C67)
        self.assertEqual(version, 2)
        self.assertEqual(total_len, len(glb))

        # Valid Binary STL byte length
        tri_count = struct.unpack("<I", stl[80:84])[0]
        self.assertGreater(tri_count, 4000)
        self.assertEqual(len(stl), 84 + tri_count * 50)

        # Valid ISO 10303-21 AP214 STEP structure
        self.assertTrue(step.startswith("ISO-10303-21;"))
        self.assertIn("FACETED_BREP('UPPER_CNC_DECK'", step)
        self.assertIn("END-ISO-10303-21;", step)

        # Valid positive mass & inertia tensors
        self.assertGreater(bom["total_mass_kg"], 10.0)
        for link, props in bom["inertias"].items():
            self.assertGreater(props["ixx"], 0.0, link)
            self.assertGreater(props["iyy"], 0.0, link)
            self.assertGreater(props["izz"], 0.0, link)

        # Valid URDF XML synchronized with drivetrain params
        urdf_xml = (ROOT / "ros2_ws/src/rover_description/urdf/rover.urdf.xacro").read_text(encoding="utf-8")
        root = ET.fromstring(urdf_xml)
        self.assertEqual(root.tag, "robot")
        self.assertIn(str(params["drivetrain"]["wheel_radius"]), urdf_xml)
        self.assertIn(str(params["drivetrain"]["track_width"]), urdf_xml)


class TestKinematicsSLAMAndPlanner(unittest.TestCase):
    def test_differential_kinematics_roundtrip(self):
        kin = DifferentialDriveKinematics.from_cad_params(ROOT / "cad/rover_params.json")
        cmd = Twist2D(linear_x=0.75, angular_z=-0.55)
        wheels = kin.inverse_kinematics(cmd)
        recovered = kin.forward_kinematics(wheels)
        self.assertAlmostEqual(recovered.linear_x, cmd.linear_x, places=6)
        self.assertAlmostEqual(recovered.angular_z, cmd.angular_z, places=6)

        p1 = kin.step_pose(Pose2D(0.0, 0.0, 0.0), Twist2D(1.0, 0.0), dt=0.5)
        self.assertAlmostEqual(p1.x, 0.5, places=5)
        self.assertAlmostEqual(p1.y, 0.0, places=5)

    def test_lidar_slam_and_astar_detour(self):
        fac = IndustrialFacility.default_plant(inject_corridor_hazard=True)
        lidar = LidarSimulator(num_beams=72, max_range_m=8.0, range_noise_std=0.0)
        slam = OccupancyGridSLAM(fac.width, fac.height, resolution_m=0.20)
        pose = Pose2D(1.3, 1.3, 0.0)
        scan = lidar.scan(pose, fac)
        self.assertEqual(len(scan.ranges_m), 72)
        self.assertGreater(scan.min_range(), 0.5)

        slam.update(pose, scan, true_pose=pose)
        self.assertGreater(slam.mapped_coverage_ratio(), 0.15)

        costmap = InflationCostmap(fac.width, fac.height, resolution_m=0.20)
        costmap.rebuild(fac, slam=slam, include_dynamic=True)
        path = AStarPlanner().plan(costmap, (1.3, 1.3), (12.4, 6.8))
        self.assertGreater(len(path), 10)
        for px, py in path:
            self.assertGreater(fac.min_obstacle_clearance(px, py), 0.25)


class TestComputerVisionInspection(unittest.TestCase):
    def test_gauge_reader_accuracy_across_range(self):
        reader = GaugeReaderCV()
        for true_bar, expected_status in [(1.4, "NOMINAL"), (4.2, "NOMINAL"), (5.6, "WARNING"), (6.85, "OVERPRESSURE")]:
            img = render_pressure_gauge_frame(true_bar, seed=int(true_bar * 100))
            res = reader.read_gauge(img)
            self.assertLess(abs(res.pressure_bar - true_bar), 0.18, f"True={true_bar}, Read={res.pressure_bar}")
            self.assertGreater(res.confidence, 0.70)
            self.assertEqual(res.status, expected_status)

    def test_thermal_hotspot_detector(self):
        det = ThermalAnomalyDetector()
        _, nom_grid = render_thermal_frame(44.0, seed=11)
        nom_res = det.detect(nom_grid)
        self.assertEqual(nom_res.status, "NOMINAL")
        self.assertEqual(len(nom_res.blobs), 0)

        _, hot_grid = render_thermal_frame(78.4, seed=22)
        hot_res = det.detect(hot_grid)
        self.assertEqual(hot_res.status, "CRITICAL")
        self.assertGreaterEqual(len(hot_res.blobs), 1)
        self.assertGreater(hot_res.blobs[0].peak_temp_c, 74.0)


class TestSafetyEnvelopeAndAgenticMission(unittest.TestCase):
    def test_safety_guardrails_block_unsafe_requests(self):
        fac = IndustrialFacility.default_plant()
        env = SafetyEnvelope()

        # Unknown station blocked
        r1 = env.validate_tool_call("navigate_to_station", {"station_id": "ST-999"}, fac, battery_pct=90.0)
        self.assertFalse(r1.allowed)

        # Low-battery station navigation blocked
        r2 = env.validate_tool_call("navigate_to_station", {"station_id": "ST-01"}, fac, battery_pct=15.0)
        self.assertFalse(r2.allowed)

        # Emergency forward stop when front LiDAR detects obstacle < 0.35m
        close_scan = LidarScan(angles_rad=[-0.2, 0.0, 0.2], ranges_m=[0.24, 0.22, 0.26], max_range_m=8.0, hit_flags=[True, True, True])
        r3 = env.filter_twist(Twist2D(0.9, 0.0), close_scan)
        self.assertFalse(r3.allowed)
        self.assertEqual(r3.clamped_twist.linear_x, 0.0)

    def test_full_end_to_end_agentic_mission(self):
        runtime = RoverSimulationRuntime(seed=7, record_frames=False)
        supervisor = MissionSupervisor(runtime)
        report = supervisor.run_mission(
            "Inspect all 6 industrial plant stations, detect pressure or thermal anomalies, avoid blocked corridors, and return to DOCK-0."
        )
        self.assertTrue(report.completed)
        self.assertEqual(len(report.stations_inspected), 6)
        self.assertEqual(report.collisions, 0)
        self.assertLess(report.slam_pose_rmse_m, 0.15)
        self.assertGreaterEqual(report.map_coverage_pct, 75.0)

        # Verify CV + Agent caught BOTH planted anomalies (ST-03 overpressure & ST-05 thermal hotspot)
        flagged_stations = {inc["station_id"] for inc in report.incidents}
        self.assertIn("ST-03", flagged_stations)
        self.assertIn("ST-05", flagged_stations)
        self.assertEqual(len(flagged_stations), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
