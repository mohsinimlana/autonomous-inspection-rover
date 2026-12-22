#!/usr/bin/env python3
"""
Optional OpenCASCADE / CadQuery B-Rep generator companion.
Reads the same `cad/rover_params.json` file to export exact curved NURBS STEP
assemblies for SolidWorks / FreeCAD machining workflows when `cadquery` is installed:

    pip install cadquery
    python3 cad/rover_cadquery.py
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PARAMS = json.loads((ROOT / "cad" / "rover_params.json").read_text(encoding="utf-8"))
OUT_STEP = ROOT / "cad" / "exports" / "autonomous_inspection_rover_nurbs.step"


def build_cadquery_assembly():
    try:
        import cadquery as cq
    except ImportError as exc:
        raise SystemExit(
            "cadquery is optional and not installed in this environment. "
            "Use `python3 cad/build_cad.py` for zero-dependency GLB/STL/STEP/URDF export, "
            "or install CadQuery (`pip install cadquery`) for NURBS STEP export."
        ) from exc

    ch = PARAMS["chassis"]
    dt = PARAMS["drivetrain"]
    sn = PARAMS["sensors"]
    cp = PARAMS["compute"]

    def mm(v):
        return v * 1000.0

    assy = cq.Assembly(name="AutonomousInspectionRover")

    # Lower chassis tub with chamfered edges
    tub = (
        cq.Workplane("XY")
        .box(mm(ch["lower_length"]), mm(ch["lower_width"]), mm(ch["lower_height"]))
        .edges("|Z")
        .fillet(10.0)
        .edges(">Z or <Z")
        .chamfer(4.0)
    )
    assy.add(tub, name="lower_chassis_tub", loc=cq.Location((0, 0, mm(0.145))))

    # Upper CNC 6061-T6 aluminum deck
    deck = (
        cq.Workplane("XY")
        .box(mm(ch["deck_length"]), mm(ch["deck_width"]), mm(ch["deck_height"]))
        .edges("|Z")
        .fillet(12.0)
        .edges(">Z")
        .chamfer(3.0)
    )
    assy.add(deck, name="upper_cnc_deck", loc=cq.Location((0, 0, mm(0.206))))

    # 4 Wheels
    wr, ww = mm(dt["wheel_radius"]), mm(dt["wheel_width"])
    hwb, htr = mm(dt["wheelbase"] * 0.5), mm(dt["track_width"] * 0.5)
    wheel = cq.Workplane("XZ").circle(wr).extrude(ww, both=True).edges().chamfer(3.0)
    for label, sx, sy in [("fl", hwb, htr), ("fr", hwb, -htr), ("rl", -hwb, htr), ("rr", -hwb, -htr)]:
        assy.add(wheel, name=f"wheel_{label}", loc=cq.Location((sx, sy, wr)))

    # 360-degree LiDAR puck
    lidar = cq.Workplane("XY").circle(mm(sn["lidar_radius"])).extrude(mm(sn["lidar_height"]), both=True)
    lx, ly, lz = sn["lidar_pos_xyz"]
    assy.add(lidar, name="lidar_360", loc=cq.Location((mm(lx), mm(ly), mm(lz))))

    # Edge AI compute box
    cpx, cpy, cpz = cp["box_pos_xyz"]
    csx, csy, csz = cp["box_size_xyz"]
    comp = cq.Workplane("XY").box(mm(csx), mm(csy), mm(csz)).edges("|Z").fillet(6.0)
    assy.add(comp, name="compute_enclosure", loc=cq.Location((mm(cpx), mm(cpy), mm(cpz))))

    OUT_STEP.parent.mkdir(parents=True, exist_ok=True)
    assy.save(str(OUT_STEP))
    print(f"Exported NURBS B-Rep STEP -> {OUT_STEP}")


if __name__ == "__main__":
    build_cadquery_assembly()
