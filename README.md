# Autonomous Industrial Inspection Rover

End-to-end autonomous ground vehicle spanning **Parametric CAD**, **Python Robotics Control & SLAM**, **ROS2 Jazzy / Nav2**, **Computer Vision**, and **Agentic AI**—built 100% with free, open-source tools.

![Autonomous Mission Replay](docs/demos/mission_autonomy_replay.gif)

![Onboard Computer Vision Inspection](docs/demos/cv_inspection_anomaly.gif)

---

## Verified End-to-End Mission Benchmarks

Every metric below is measured directly from running `python3 scripts/run_mission_demo.py` and verified in CI (`tests/test_autonomy_stack.py`):

| Subsystem | Metric | Measured Result |
|---|---|---|
| **Parametric CAD** | Assembly Mesh / Mass / Exports | `4,612 tris` · `11.65 kg` · `.GLB` / `.STL` / `.STEP (AP214)` / `URDF` |
| **LiDAR SLAM** | Coarse-to-Fine Localization RMSE (`0.10 m` grid) | **`0.0694 m`** over `37.37 m` plant loop (`85.4%` mapped) |
| **Navigation & Safety** | Stations Inspected / Collisions | **`6 / 6` stations** · **`0` collisions** · dynamic hazard avoidance |
| **Computer Vision (RGB)** | Analog Dial Gauge Reader (`ST-03`) | Read **`6.83 bar`** vs `6.85 bar` ground truth (`0.02 bar` err, `0.97` conf) |
| **Computer Vision (LWIR)** | Thermal Hotspot Clustering (`ST-05`) | Localized **`78.7 °C`** bearing hotspot (1 BFS cluster, `CRITICAL`) |
| **Agentic AI Supervisor** | ReAct Tool Execution & Safety Guard | Logged **`2 / 2`** anomalies (`INC-001`, `INC-002`) & returned to `DOCK-0` |

---

## Five-Layer System Architecture

```text
cad/rover_params.json  (Single Source of Truth)
   ├──► cad/build_cad.py ──► .GLB (Web 3D) | .STL | .STEP AP214 (SolidWorks/FreeCAD) | BOM/Inertia
   └──► ros2_ws/src/rover_description/urdf/rover.urdf.xacro  (Auto-synced links & inertia tensors)

src/rover_core/        (Kinematics, 72-beam 360° LiDAR, Bayesian SLAM, Inflation Costmap, A*, Pure Pursuit)
   │
   ▼  /scan + odometry + costmap
src/rover_vision/      (Polar Dial Gauge Reader CV + BFS LWIR Thermal Hotspot Detector -> Scene Graph JSON)
   │
   ▼  Semantic Scene Graph
src/rover_agent/       (ReAct Mission Supervisor: Deterministic Policy / Free Local Ollama Tool-Calling)
   │
   ▼  Every tool call & velocity command gated by independent SafetyEnvelope
ros2_ws/src/rover_nav/ (ROS2 Jazzy SafetyGuardNode + AgentSupervisorNode + Nav2 Params + Gazebo SDF)
```

---

## Repository Layout

- [`cad/`](cad/) — Single-source [`rover_params.json`](cad/rover_params.json), zero-dependency [`build_cad.py`](cad/build_cad.py), optional OpenCASCADE [`rover_cadquery.py`](cad/rover_cadquery.py), and generated `.glb`, `.stl`, `.step`, and [`bom_inertia.md`](cad/exports/bom_inertia.md).
- [`src/rover_core/`](src/rover_core/) — 4WD differential kinematics (`kinematics.py`), 14 m × 10 m industrial facility (`facility_env.py`), 72-beam LiDAR + coarse-to-fine Bayesian Occupancy Grid SLAM (`slam_lidar.py`), and Inflation Costmap + A* + Pure-Pursuit controller (`planner.py`).
- [`src/rover_vision/`](src/rover_vision/) — Synthetic onboard RGB/LWIR camera simulator (`synthetic_camera.py`), polar needle projection gauge reader (`gauge_reader.py`), BFS thermal hotspot detector (`thermal_detector.py`), and Semantic Scene Graph builder (`scene_graph.py`).
- [`src/rover_agent/`](src/rover_agent/) — Independent `SafetyEnvelope` (`safety_envelope.py`), JSON-schema robotics tool runtime (`tools.py`), and ReAct `MissionSupervisor` supporting both deterministic CI policy and free local Ollama tool calling (`supervisor.py`).
- [`ros2_ws/`](ros2_ws/) — Colcon ROS2 Jazzy workspace (`rover_description`, `rover_nav`, `rover_bringup`) with synchronized URDF/Xacro, Nav2 parameters, Gazebo Harmonic plant world, and ROS2 Python nodes.
- [`docker/`](docker/) — Reproducible `ros:jazzy-ros-base` Dockerfile and `docker-compose.yml`.
- [`tests/`](tests/) — Automated unit & end-to-end mission verification suite.

---

## Quick Start (Zero Paid Tools)

### 1. Regenerate CAD, STEP, STL, GLB, BOM, and URDF
```bash
python3 cad/build_cad.py
```

### 2. Run Full 5-Layer Test Suite
```bash
python3 -m unittest discover -s tests -v
```

### 3. Run End-to-End Autonomous Mission & Render Replay GIFs
```bash
python3 scripts/run_mission_demo.py
```
Outputs [`docs/mission_report.md`](docs/mission_report.md), [`docs/mission_metrics.json`](docs/mission_metrics.json), and both demo GIFs under `docs/demos/`.

### 4. Launch ROS2 Jazzy Autonomy Stack in Docker
```bash
cd docker && docker compose up --build
```
