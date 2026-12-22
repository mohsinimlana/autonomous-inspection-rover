#!/usr/bin/env python3
"""
Single-Source Parametric CAD -> Exports (GLB, STL, STEP AP214) -> Mass/Inertia BOM -> ROS2 URDF/Xacro.

Reads `cad/rover_params.json` and generates synchronized mechanical, visual, and
physics artifacts using only the Python standard library (100% free, zero paid tools).

Coordinate Conventions:
  - CAD / ROS2 REP-103 (`rover_params.json`, URDF, STEP): +X forward, +Y left, +Z up
  - glTF 2.0 / WebGL viewer (`GLB`, `STL`):               +X right,   +Y up,   +Z forward
"""

import datetime
import json
import math
import os
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PARAMS_PATH = ROOT / "cad" / "rover_params.json"
EXPORTS_DIR = ROOT / "cad" / "exports"
URDF_PATH = ROOT / "ros2_ws" / "src" / "rover_description" / "urdf" / "rover.urdf.xacro"


def vec_sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def vec_cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def vec_norm(v):
    l = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    return (0.0, 1.0, 0.0) if l < 1e-12 else (v[0] / l, v[1] / l, v[2] / l)


def rot_x(p, a):
    c, s = math.cos(a), math.sin(a)
    return (p[0], p[1] * c - p[2] * s, p[1] * s + p[2] * c)


def rot_y(p, a):
    c, s = math.cos(a), math.sin(a)
    return (p[0] * c + p[2] * s, p[1], -p[0] * s + p[2] * c)


def rot_z(p, a):
    c, s = math.cos(a), math.sin(a)
    return (p[0] * c - p[1] * s, p[0] * s + p[1] * c, p[2])


def translate(p, t):
    return (p[0] + t[0], p[1] + t[1], p[2] + t[2])


class MeshBuilder:
    """Parametric triangle mesh builder in Y-up glTF coordinates."""

    def __init__(self):
        self.positions = []
        self.normals = []

    def add_tri(self, a, b, c, na=None, nb=None, nc=None):
        if na is None:
            n = vec_norm(vec_cross(vec_sub(b, a), vec_sub(c, a)))
            na = nb = nc = n
        self.positions.extend([*a, *b, *c])
        self.normals.extend([*na, *nb, *nc])

    def add_quad(self, a, b, c, d, na=None, nb=None, nc=None, nd=None):
        if na is None:
            n = vec_norm(vec_cross(vec_sub(b, a), vec_sub(c, a)))
            na = nb = nc = nd = n
        self.add_tri(a, b, c, na, nb, nc)
        self.add_tri(a, c, d, na, nc, nd)

    def add_box(self, cx, cy, cz, sx, sy, sz, rx=0.0, ry=0.0, rz=0.0):
        hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
        raw = [
            (-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
            (-hx, -hy,  hz), (hx, -hy,  hz), (hx, hy,  hz), (-hx, hy,  hz),
        ]
        verts = []
        for p in raw:
            if rx:
                p = rot_x(p, rx)
            if ry:
                p = rot_y(p, ry)
            if rz:
                p = rot_z(p, rz)
            verts.append(translate(p, (cx, cy, cz)))
        for i0, i1, i2, i3 in [(4, 5, 6, 7), (1, 0, 3, 2), (5, 1, 2, 6), (0, 4, 7, 3), (7, 6, 2, 3), (0, 1, 5, 4)]:
            self.add_quad(verts[i0], verts[i1], verts[i2], verts[i3])

    def add_beveled_box(self, cx, cy, cz, sx, sy, sz, bevel=0.012):
        b = min(bevel, sx * 0.2, sy * 0.25, sz * 0.2)
        hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
        levels = [
            (-hy,     hx - b, hz - b),
            (-hy + b, hx,     hz),
            ( hy - b, hx,     hz),
            ( hy,     hx - b, hz - b),
        ]
        rings = [
            [(cx - rx, cy + y, cz - rz), (cx + rx, cy + y, cz - rz),
             (cx + rx, cy + y, cz + rz), (cx - rx, cy + y, cz + rz)]
            for y, rx, rz in levels
        ]
        self.add_quad(rings[0][0], rings[0][1], rings[0][2], rings[0][3])
        self.add_quad(rings[3][3], rings[3][2], rings[3][1], rings[3][0])
        for k in range(3):
            lo, hi = rings[k], rings[k + 1]
            for i in range(4):
                j = (i + 1) % 4
                self.add_quad(lo[j], lo[i], hi[i], hi[j])

    def add_cylinder(self, cx, cy, cz, radius, height, segs=28, axis="y", r_top=None):
        if r_top is None:
            r_top = radius
        h2 = height * 0.5
        flip = axis in ("x", "z")
        slope_y = (radius - r_top) / max(height, 1e-6)

        def to_world(x, y, z):
            if axis == "x":
                p = (y, x, z)
            elif axis == "z":
                p = (x, z, y)
            else:
                p = (x, y, z)
            return translate(p, (cx, cy, cz))

        def norm_world(nx, ny, nz):
            if axis == "x":
                return vec_norm((ny, nx, nz))
            if axis == "z":
                return vec_norm((nx, nz, ny))
            return vec_norm((nx, ny, nz))

        bot_c, top_c = to_world(0, -h2, 0), to_world(0, h2, 0)
        n_bot, n_top = norm_world(0, -1, 0), norm_world(0, 1, 0)

        for i in range(segs):
            a0 = 2.0 * math.pi * i / segs
            a1 = 2.0 * math.pi * ((i + 1) % segs) / segs
            c0, s0, c1, s1 = math.cos(a0), math.sin(a0), math.cos(a1), math.sin(a1)
            b0, b1 = to_world(radius * c0, -h2, radius * s0), to_world(radius * c1, -h2, radius * s1)
            t0, t1 = to_world(r_top * c0,   h2, r_top * s0),  to_world(r_top * c1,   h2, r_top * s1)
            ns0, ns1 = norm_world(c0, slope_y, s0), norm_world(c1, slope_y, s1)
            if not flip:
                self.add_quad(b1, b0, t0, t1, ns1, ns0, ns0, ns1)
                self.add_tri(bot_c, b0, b1, n_bot, n_bot, n_bot)
                self.add_tri(top_c, t1, t0, n_top, n_top, n_top)
            else:
                self.add_quad(b0, b1, t1, t0, ns0, ns1, ns1, ns0)
                self.add_tri(bot_c, b1, b0, n_bot, n_bot, n_bot)
                self.add_tri(top_c, t0, t1, n_top, n_top, n_top)

    def add_ring_cylinder(self, cx, cy, cz, r_outer, r_inner, height, segs=28, axis="y"):
        h2 = height * 0.5
        flip = axis in ("x", "z")

        def to_world(x, y, z):
            if axis == "x":
                p = (y, x, z)
            elif axis == "z":
                p = (x, z, y)
            else:
                p = (x, y, z)
            return translate(p, (cx, cy, cz))

        def norm_world(nx, ny, nz):
            if axis == "x":
                return vec_norm((ny, nx, nz))
            if axis == "z":
                return vec_norm((nx, nz, ny))
            return vec_norm((nx, ny, nz))

        n_top, n_bot = norm_world(0, 1, 0), norm_world(0, -1, 0)
        for i in range(segs):
            a0 = 2.0 * math.pi * i / segs
            a1 = 2.0 * math.pi * ((i + 1) % segs) / segs
            c0, s0, c1, s1 = math.cos(a0), math.sin(a0), math.cos(a1), math.sin(a1)
            ob0, ob1 = to_world(r_outer * c0, -h2, r_outer * s0), to_world(r_outer * c1, -h2, r_outer * s1)
            ot0, ot1 = to_world(r_outer * c0,  h2, r_outer * s0), to_world(r_outer * c1,  h2, r_outer * s1)
            ib0, ib1 = to_world(r_inner * c0, -h2, r_inner * s0), to_world(r_inner * c1, -h2, r_inner * s1)
            it0, it1 = to_world(r_inner * c0,  h2, r_inner * s0), to_world(r_inner * c1,  h2, r_inner * s1)
            no0, no1 = norm_world(c0, 0, s0), norm_world(c1, 0, s1)
            ni0, ni1 = norm_world(-c0, 0, -s0), norm_world(-c1, 0, -s1)
            if not flip:
                self.add_quad(ob1, ob0, ot0, ot1, no1, no0, no0, no1)
                self.add_quad(ib0, ib1, it1, it0, ni0, ni1, ni1, ni0)
                self.add_quad(ot1, ot0, it0, it1, n_top, n_top, n_top, n_top)
                self.add_quad(ob0, ob1, ib1, ib0, n_bot, n_bot, n_bot, n_bot)
            else:
                self.add_quad(ob0, ob1, ot1, ot0, no0, no1, no1, no0)
                self.add_quad(ib1, ib0, it0, it1, ni1, ni0, ni0, ni1)
                self.add_quad(ot0, ot1, it1, it0, n_top, n_top, n_top, n_top)
                self.add_quad(ob1, ob0, ib0, ib1, n_bot, n_bot, n_bot, n_bot)


def build_rover_meshes(params):
    """Build parameterized rover CAD sub-assemblies directly from rover_params.json."""
    ch = params["chassis"]
    dt = params["drivetrain"]
    sn = params["sensors"]
    cp = params["compute"]

    aluminum = MeshBuilder()
    dark_frame = MeshBuilder()
    rubber = MeshBuilder()
    accent = MeshBuilder()
    slate = MeshBuilder()
    optics = MeshBuilder()

    wheel_r = dt["wheel_radius"]
    wheel_w = dt["wheel_width"]
    half_track = dt["track_width"] * 0.5
    half_wb = dt["wheelbase"] * 0.5
    axle_y = wheel_r

    # 4WD Wheels + Tread Cleats + Hub Motors
    for sx in (-half_track, half_track):
        for sz in (-half_wb, half_wb):
            rubber.add_cylinder(sx, axle_y, sz, wheel_r, wheel_w, segs=30, axis="x")
            for k in range(14):
                ang = 2.0 * math.pi * k / 14
                ly = axle_y + (wheel_r + 0.004) * math.cos(ang)
                lz = sz + (wheel_r + 0.004) * math.sin(ang)
                rubber.add_box(sx, ly, lz, wheel_w * 0.88, 0.009, 0.014, rx=-ang)
            aluminum.add_cylinder(sx + (0.004 if sx > 0 else -0.004), axle_y, sz, wheel_r * 0.56, wheel_w + 0.004, segs=22, axis="x")
            accent.add_cylinder(sx + (0.009 if sx > 0 else -0.009), axle_y, sz, wheel_r * 0.22, wheel_w + 0.008, segs=16, axis="x")
            inward = sx - (0.045 if sx > 0 else -0.045)
            dark_frame.add_cylinder(inward, axle_y, sz, 0.028, 0.055, segs=18, axis="x")

    # Articulated Rocker-Bogie Suspension Arms
    rocker_x = half_track - 0.040
    for sx in (-rocker_x, rocker_x):
        accent.add_box(sx, axle_y + 0.052, -half_wb * 0.5, 0.018, 0.024, half_wb * 1.05, rx=-0.34)
        accent.add_box(sx, axle_y + 0.052,  half_wb * 0.5, 0.018, 0.024, half_wb * 1.05, rx=0.34)
        dark_frame.add_cylinder(sx, axle_y + 0.095, 0.0, 0.026, 0.030, segs=18, axis="x")
        aluminum.add_cylinder(sx, axle_y + 0.045, -half_wb, 0.010, 0.090, segs=12, axis="y")
        aluminum.add_cylinder(sx, axle_y + 0.045,  half_wb, 0.010, 0.090, segs=12, axis="y")

    # Lower Battery Chassis Tub & Bumpers
    dark_frame.add_beveled_box(0.0, 0.145, 0.0, ch["lower_width"], ch["lower_height"], ch["lower_length"], bevel=0.014)
    dark_frame.add_box(0.0, 0.140,  ch["lower_length"] * 0.55, ch["lower_width"] + 0.025, 0.022, 0.022)
    dark_frame.add_box(0.0, 0.140, -ch["lower_length"] * 0.55, ch["lower_width"] + 0.025, 0.022, 0.022)
    accent.add_box(0.0, 0.140, ch["lower_length"] * 0.58, 0.210, 0.012, 0.008)

    # Upper 6061-T6 CNC Electronics Deck
    aluminum.add_beveled_box(0.0, 0.206, 0.0, ch["deck_width"], ch["deck_height"], ch["deck_length"], bevel=0.015)

    # Edge AI Compute Enclosure (mapped from ROS +X fwd -> glTF +Z fwd)
    cpx, cpy, cpz = cp["box_pos_xyz"]
    csx, csy, csz = cp["box_size_xyz"]
    slate.add_beveled_box(-cpy, cpz, cpx, csy, csz, csx, bevel=0.009)
    for fi in range(-4, 5):
        aluminum.add_box(fi * 0.020, cpz + csz * 0.5 + 0.005, cpx, 0.006, 0.016, csx * 0.89)

    # Dual Telemetry / RTK GNSS Antennas
    for ax in (-0.125, 0.125):
        dark_frame.add_cylinder(ax, 0.252, -0.210, 0.012, 0.036, segs=14, axis="y")
        dark_frame.add_cylinder(ax, 0.340, -0.210, 0.0045, 0.155, segs=10, axis="y")
        accent.add_cylinder(ax, 0.420, -0.210, 0.007, 0.014, segs=12, axis="y")

    # Sensor Mast & 360-Degree LiDAR Puck
    lx, ly, lz = sn["lidar_pos_xyz"]  # ROS (+X fwd, +Y left, +Z up)
    lr = sn["lidar_radius"]
    dark_frame.add_box(-0.048, 0.290, lx, 0.016, 0.125, 0.026)
    dark_frame.add_box( 0.048, 0.290, lx, 0.016, 0.125, 0.026)
    accent.add_beveled_box(0.0, 0.356, lx, 0.136, 0.018, 0.115, bevel=0.004)
    aluminum.add_cylinder(-ly, lz - 0.029, lx, lr, 0.024, segs=32, axis="y")
    optics.add_cylinder(-ly, lz, lx, lr - 0.003, 0.036, segs=32, axis="y")
    aluminum.add_cylinder(-ly, lz + 0.027, lx, lr, 0.018, segs=32, axis="y", r_top=lr - 0.006)
    accent.add_ring_cylinder(-ly, lz + 0.033, lx, lr - 0.006, lr - 0.020, 0.006, segs=28, axis="y")

    # Front Stereo RGB-D + Thermal Inspection Camera Bar
    cmx, cmy, cmz = sn["camera_pos_xyz"]
    cmsx, cmsy, cmsz = sn["camera_size_xyz"]
    slate.add_beveled_box(-cmy, cmz, cmx, cmsy, cmsz, cmsx, bevel=0.006)
    for ox in (-0.046, 0.0, 0.046):
        r = 0.012 if ox != 0 else 0.008
        aluminum.add_ring_cylinder(ox, cmz, cmx + cmsx * 0.54, r + 0.003, r, 0.008, segs=20, axis="z")
        optics.add_cylinder(ox, cmz, cmx + cmsx * 0.50, r, 0.006, segs=20, axis="z")

    # Side Safety Grab Rails
    for rx in (-0.155, 0.155):
        aluminum.add_cylinder(rx, 0.246, 0.0, 0.007, 0.360, segs=12, axis="z")
        for rz in (-0.160, 0.160):
            aluminum.add_cylinder(rx, 0.236, rz, 0.008, 0.022, segs=10, axis="y")

    return [
        ("MachinedAluminum", aluminum,   (0.80, 0.82, 0.85, 1.0), 0.72, 0.28),
        ("AnodizedFrame",    dark_frame, (0.15, 0.17, 0.20, 1.0), 0.45, 0.48),
        ("RubberTread",      rubber,     (0.11, 0.12, 0.14, 1.0), 0.05, 0.88),
        ("TerracottaAccent", accent,     (0.78, 0.29, 0.14, 1.0), 0.35, 0.38),
        ("SlateEnclosure",   slate,      (0.16, 0.31, 0.45, 1.0), 0.50, 0.36),
        ("OpticalGlass",     optics,     (0.05, 0.08, 0.12, 1.0), 0.90, 0.10),
    ]


def export_glb(filepath, parts):
    bin_chunks = bytearray()
    buffer_views, accessors, materials, primitives = [], [], [], []
    for name, mesh, rgba, metallic, roughness in parts:
        pos, nrm = mesh.positions, mesh.normals
        vcount = len(pos) // 3
        if not vcount:
            continue
        pmin = [min(pos[0::3]), min(pos[1::3]), min(pos[2::3])]
        pmax = [max(pos[0::3]), max(pos[1::3]), max(pos[2::3])]

        while len(bin_chunks) % 4:
            bin_chunks.append(0)
        pos_off = len(bin_chunks)
        pos_b = struct.pack(f"<{len(pos)}f", *pos)
        bin_chunks.extend(pos_b)
        pos_bv = len(buffer_views)
        buffer_views.append({"buffer": 0, "byteOffset": pos_off, "byteLength": len(pos_b), "target": 34962})
        pos_acc = len(accessors)
        accessors.append({"bufferView": pos_bv, "componentType": 5126, "count": vcount, "type": "VEC3", "min": pmin, "max": pmax})

        while len(bin_chunks) % 4:
            bin_chunks.append(0)
        nrm_off = len(bin_chunks)
        nrm_b = struct.pack(f"<{len(nrm)}f", *nrm)
        bin_chunks.extend(nrm_b)
        nrm_bv = len(buffer_views)
        buffer_views.append({"buffer": 0, "byteOffset": nrm_off, "byteLength": len(nrm_b), "target": 34962})
        nrm_acc = len(accessors)
        accessors.append({"bufferView": nrm_bv, "componentType": 5126, "count": vcount, "type": "VEC3"})

        mat_idx = len(materials)
        materials.append({"name": name, "pbrMetallicRoughness": {"baseColorFactor": list(rgba), "metallicFactor": metallic, "roughnessFactor": roughness}})
        primitives.append({"attributes": {"POSITION": pos_acc, "NORMAL": nrm_acc}, "material": mat_idx, "mode": 4})

    while len(bin_chunks) % 4:
        bin_chunks.append(0)

    gltf = {
        "asset": {"version": "2.0", "generator": "AutonomousInspectionRoverCAD/1.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "InspectionRoverRoot", "mesh": 0}],
        "meshes": [{"name": "InspectionRoverAssembly", "primitives": primitives}],
        "materials": materials,
        "bufferViews": buffer_views,
        "accessors": accessors,
        "buffers": [{"byteLength": len(bin_chunks)}],
    }
    json_b = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_b) % 4:
        json_b += b" "
    total_len = 12 + 8 + len(json_b) + 8 + len(bin_chunks)
    with open(filepath, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total_len))
        f.write(struct.pack("<II", len(json_b), 0x4E4F534A))
        f.write(json_b)
        f.write(struct.pack("<II", len(bin_chunks), 0x004E4942))
        f.write(bin_chunks)


def export_stl(filepath, parts):
    all_pos = []
    for _, mesh, _, _, _ in parts:
        all_pos.extend(mesh.positions)
    tri_count = len(all_pos) // 9
    header = b"Autonomous Industrial Inspection Rover Parametric CAD Assembly".ljust(80, b"\x00")
    with open(filepath, "wb") as f:
        f.write(header)
        f.write(struct.pack("<I", tri_count))
        for i in range(tri_count):
            b = i * 9
            pa = (all_pos[b], all_pos[b + 1], all_pos[b + 2])
            pb = (all_pos[b + 3], all_pos[b + 4], all_pos[b + 5])
            pc = (all_pos[b + 6], all_pos[b + 7], all_pos[b + 8])
            n = vec_norm(vec_cross(vec_sub(pb, pa), vec_sub(pc, pa)))
            f.write(struct.pack("<12fH", *n, *pa, *pb, *pc, 0))


def export_step_ap214(filepath, params):
    """
    Exports a standards-compliant ISO 10303-21 AP214 faceted B-Rep STEP envelope
    of the rover's structural assemblies (millimeters, +X fwd, +Y left, +Z up)
    compatible with SolidWorks, FreeCAD, Onshape, and Fusion 360.
    """
    ch = params["chassis"]
    dt = params["drivetrain"]
    sn = params["sensors"]
    cp = params["compute"]

    # Primary structural solid boxes (name, cx, cy, cz, sx, sy, sz) in millimeters (ROS Z-up)
    def mm(v):
        return v * 1000.0

    half_t = dt["track_width"] * 0.5
    half_wb = dt["wheelbase"] * 0.5
    wr = dt["wheel_radius"]
    ww = dt["wheel_width"]

    solids = [
        ("LOWER_CHASSIS_TUB", 0.0, 0.0, mm(0.145), mm(ch["lower_length"]), mm(ch["lower_width"]), mm(ch["lower_height"])),
        ("UPPER_CNC_DECK", 0.0, 0.0, mm(0.206), mm(ch["deck_length"]), mm(ch["deck_width"]), mm(ch["deck_height"])),
        ("COMPUTE_ENCLOSURE", mm(cp["box_pos_xyz"][0]), mm(cp["box_pos_xyz"][1]), mm(cp["box_pos_xyz"][2]),
         mm(cp["box_size_xyz"][0]), mm(cp["box_size_xyz"][1]), mm(cp["box_size_xyz"][2])),
        ("LIDAR_MODULE", mm(sn["lidar_pos_xyz"][0]), mm(sn["lidar_pos_xyz"][1]), mm(sn["lidar_pos_xyz"][2]),
         mm(sn["lidar_radius"] * 2), mm(sn["lidar_radius"] * 2), mm(sn["lidar_height"])),
        ("STEREO_CAMERA_BAR", mm(sn["camera_pos_xyz"][0]), mm(sn["camera_pos_xyz"][1]), mm(sn["camera_pos_xyz"][2]),
         mm(sn["camera_size_xyz"][0]), mm(sn["camera_size_xyz"][1]), mm(sn["camera_size_xyz"][2])),
        ("WHEEL_FL", mm( half_wb), mm( half_t), mm(wr), mm(wr * 2), mm(ww), mm(wr * 2)),
        ("WHEEL_FR", mm( half_wb), mm(-half_t), mm(wr), mm(wr * 2), mm(ww), mm(wr * 2)),
        ("WHEEL_RL", mm(-half_wb), mm( half_t), mm(wr), mm(wr * 2), mm(ww), mm(wr * 2)),
        ("WHEEL_RR", mm(-half_wb), mm(-half_t), mm(wr), mm(wr * 2), mm(ww), mm(wr * 2)),
    ]

    eid = 10
    lines = []

    def add(entity):
        nonlocal eid
        cur = eid
        lines.append(f"#{cur}={entity};")
        eid += 1
        return cur

    # Application & Product Context
    ctx = add("APPLICATION_CONTEXT('automotive design')")
    add(f"APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,#{ctx})")
    pctx = add(f"PRODUCT_CONTEXT('',#{ctx},'mechanical')")
    prod = add(f"PRODUCT('AUTONOMOUS_INSPECTION_ROVER','Autonomous Inspection Rover Assembly','',(#{pctx}))")
    pdf = add(f"PRODUCT_DEFINITION_FORMATION('1.0','',#{prod})")
    pdctx = add(f"PRODUCT_DEFINITION_CONTEXT('part definition',#{ctx},'design')")
    pdef = add(f"PRODUCT_DEFINITION('design','',#{pdf},#{pdctx})")
    pds = add(f"PRODUCT_DEFINITION_SHAPE('','',#{pdef})")

    u_len = add("(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.))")
    u_ang = add("(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.))")
    u_sol = add("(NAMED_UNIT(*)SOLID_ANGLE_UNIT()SI_UNIT($,.STERADIAN.))")
    unc = add(f"UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(0.01),#{u_len},'distance_accuracy_value','confusion accuracy')")
    geom_ctx = add(f"(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#{unc}))GLOBAL_UNIT_ASSIGNED_CONTEXT((#{u_len},#{u_ang},#{u_sol}))REPRESENTATION_CONTEXT('3D','CAD'))")

    origin_pt = add("CARTESIAN_POINT('',(0.,0.,0.))")
    axis_z = add("DIRECTION('',(0.,0.,1.))")
    axis_x = add("DIRECTION('',(1.,0.,0.))")
    placement = add(f"AXIS2_PLACEMENT_3D('',#{origin_pt},#{axis_z},#{axis_x})")

    brep_ids = [placement]
    face_quads = [
        (0, 3, 2, 1),  # -Z
        (4, 5, 6, 7),  # +Z
        (0, 1, 5, 4),  # -Y
        (2, 3, 7, 6),  # +Y
        (1, 2, 6, 5),  # +X
        (3, 0, 4, 7),  # -X
    ]
    for name, cx, cy, cz, sx, sy, sz in solids:
        hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
        corners = [
            (cx - hx, cy - hy, cz - hz), (cx + hx, cy - hy, cz - hz),
            (cx + hx, cy + hy, cz - hz), (cx - hx, cy + hy, cz - hz),
            (cx - hx, cy - hy, cz + hz), (cx + hx, cy - hy, cz + hz),
            (cx + hx, cy + hy, cz + hz), (cx - hx, cy + hy, cz + hz),
        ]
        pt_ids = [add(f"CARTESIAN_POINT('',({x:.3f},{y:.3f},{z:.3f}))") for x, y, z in corners]
        face_ids = []
        for q in face_quads:
            poly = add(f"POLY_LOOP('',(#{pt_ids[q[0]]},#{pt_ids[q[1]]},#{pt_ids[q[2]]},#{pt_ids[q[3]]}))")
            bound = add(f"FACE_OUTER_BOUND('',#{poly},.T.)")
            face_ids.append(add(f"FACE_SURFACE('',(#{bound}),#{add(f'PLANE(\'\',#{placement})')},.T.)"))
        shell = add(f"CLOSED_SHELL('{name}',({','.join(f'#{fid}' for fid in face_ids)}))")
        brep_ids.append(add(f"FACETED_BREP('{name}',#{shell})"))

    shape_rep = add(f"FACETED_BREP_SHAPE_REPRESENTATION('AUTONOMOUS_INSPECTION_ROVER',({','.join(f'#{b}' for b in brep_ids)}),#{geom_ctx})")
    add(f"SHAPE_DEFINITION_REPRESENTATION(#{pds},#{shape_rep})")

    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    content = "\n".join([
        "ISO-10303-21;",
        "HEADER;",
        "FILE_DESCRIPTION(('Autonomous Industrial Inspection Rover Structural Assembly'),'2;1');",
        f"FILE_NAME('autonomous_inspection_rover.step','{stamp}',('Mohsin Khan'),('Autonomous Systems Portfolio'),'build_cad.py','Parametric Python CAD','');",
        "FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));",
        "ENDSEC;",
        "DATA;",
        *lines,
        "ENDSEC;",
        "END-ISO-10303-21;",
        "",
    ])
    Path(filepath).write_text(content, encoding="utf-8")


def box_inertia(m, lx, ly, lz):
    return {
        "ixx": round(m * (ly * ly + lz * lz) / 12.0, 6),
        "iyy": round(m * (lx * lx + lz * lz) / 12.0, 6),
        "izz": round(m * (lx * lx + ly * ly) / 12.0, 6),
    }


def cyl_inertia_y_axis(m, r, h):
    """Cylinder aligned along Y axis (robot wheel axis in ROS REP-103)."""
    ixz = round(m * (3 * r * r + h * h) / 12.0, 6)
    iyy = round(0.5 * m * r * r, 6)
    return {"ixx": ixz, "iyy": iyy, "izz": ixz}


def cyl_inertia_z_axis(m, r, h):
    ixy = round(m * (3 * r * r + h * h) / 12.0, 6)
    izz = round(0.5 * m * r * r, 6)
    return {"ixx": ixy, "iyy": ixy, "izz": izz}


def compute_bom_and_inertia(params):
    ch = params["chassis"]
    dt = params["drivetrain"]
    sn = params["sensors"]
    cp = params["compute"]

    base_mass = ch["lower_mass_kg"] + ch["deck_mass_kg"]
    base_inertia = box_inertia(base_mass, ch["deck_length"], ch["deck_width"], ch["lower_height"] + ch["deck_height"])
    wheel_inertia = cyl_inertia_y_axis(dt["wheel_mass_kg"], dt["wheel_radius"], dt["wheel_width"])
    lidar_inertia = cyl_inertia_z_axis(sn["lidar_mass_kg"], sn["lidar_radius"], sn["lidar_height"])
    cam_inertia = box_inertia(sn["camera_mass_kg"], *sn["camera_size_xyz"])
    comp_inertia = box_inertia(cp["box_mass_kg"], *cp["box_size_xyz"])

    items = [
        {"part": "Lower Chassis Tub + Battery Pack", "qty": 1, "mass_kg": ch["lower_mass_kg"], "com_xyz_m": [0.0, 0.0, 0.145], "material": "Anodized 6061-T6 + LiFePO4"},
        {"part": "Upper CNC Electronics Deck", "qty": 1, "mass_kg": ch["deck_mass_kg"], "com_xyz_m": [0.0, 0.0, 0.206], "material": "6061-T6 Aluminum"},
        {"part": "4WD Hub-Motor Drive Wheels", "qty": 4, "mass_kg": dt["wheel_mass_kg"], "com_xyz_m": [0.0, 0.0, dt["wheel_radius"]], "material": "Rubber Tread + Al Hub"},
        {"part": "Edge AI Compute Enclosure", "qty": 1, "mass_kg": cp["box_mass_kg"], "com_xyz_m": cp["box_pos_xyz"], "material": "Finned Cast Aluminum"},
        {"part": "360° 3D LiDAR Sensor Head", "qty": 1, "mass_kg": sn["lidar_mass_kg"], "com_xyz_m": sn["lidar_pos_xyz"], "material": "Al Housing + IR Optics"},
        {"part": "Stereo RGB-D + Thermal Camera Bar", "qty": 1, "mass_kg": sn["camera_mass_kg"], "com_xyz_m": sn["camera_pos_xyz"], "material": "Anodized Al + Glass"},
    ]

    total_mass = sum(i["qty"] * i["mass_kg"] for i in items)
    com_x = sum(i["qty"] * i["mass_kg"] * i["com_xyz_m"][0] for i in items) / total_mass
    com_y = sum(i["qty"] * i["mass_kg"] * i["com_xyz_m"][1] for i in items) / total_mass
    com_z = sum(i["qty"] * i["mass_kg"] * i["com_xyz_m"][2] for i in items) / total_mass

    return {
        "total_mass_kg": round(total_mass, 3),
        "assembly_com_xyz_m": [round(com_x, 4), round(com_y, 4), round(com_z, 4)],
        "inertias": {
            "base_link": {"mass_kg": round(base_mass, 3), **base_inertia},
            "wheel": {"mass_kg": dt["wheel_mass_kg"], **wheel_inertia},
            "lidar_link": {"mass_kg": sn["lidar_mass_kg"], **lidar_inertia},
            "camera_link": {"mass_kg": sn["camera_mass_kg"], **cam_inertia},
            "compute_link": {"mass_kg": cp["box_mass_kg"], **comp_inertia},
        },
        "bom": items,
    }


def write_urdf_xacro(params, bom):
    ch = params["chassis"]
    dt = params["drivetrain"]
    sn = params["sensors"]
    cp = params["compute"]
    in_b = bom["inertias"]["base_link"]
    in_w = bom["inertias"]["wheel"]
    in_l = bom["inertias"]["lidar_link"]
    in_c = bom["inertias"]["camera_link"]
    in_p = bom["inertias"]["compute_link"]

    half_wb = dt["wheelbase"] * 0.5
    half_tr = dt["track_width"] * 0.5
    wr = dt["wheel_radius"]
    ww = dt["wheel_width"]

    urdf = f"""<?xml version="1.0"?>
<!-- Auto-generated from cad/rover_params.json by cad/build_cad.py — do not hand-edit inertia values -->
<robot xmlns:xacro="http://www.ros.org/wiki/xacro" name="{params['name']}">

  <xacro:property name="wheel_radius" value="{wr}"/>
  <xacro:property name="wheel_width" value="{ww}"/>
  <xacro:property name="wheelbase" value="{dt['wheelbase']}"/>
  <xacro:property name="track_width" value="{dt['track_width']}"/>

  <material name="aluminum"><color rgba="0.80 0.82 0.85 1.0"/></material>
  <material name="dark_frame"><color rgba="0.15 0.17 0.20 1.0"/></material>
  <material name="rubber"><color rgba="0.11 0.12 0.14 1.0"/></material>
  <material name="terracotta"><color rgba="0.78 0.29 0.14 1.0"/></material>
  <material name="slate"><color rgba="0.16 0.31 0.45 1.0"/></material>

  <link name="base_footprint"/>

  <joint name="base_footprint_joint" type="fixed">
    <parent link="base_footprint"/>
    <child link="base_link"/>
    <origin xyz="0 0 {wr}" rpy="0 0 0"/>
  </joint>

  <link name="base_link">
    <inertial>
      <origin xyz="0 0 0.088" rpy="0 0 0"/>
      <mass value="{in_b['mass_kg']}"/>
      <inertia ixx="{in_b['ixx']}" ixy="0" ixz="0" iyy="{in_b['iyy']}" iyz="0" izz="{in_b['izz']}"/>
    </inertial>
    <visual name="lower_tub">
      <origin xyz="0 0 {0.145 - wr:.4f}" rpy="0 0 0"/>
      <geometry><box size="{ch['lower_length']} {ch['lower_width']} {ch['lower_height']}"/></geometry>
      <material name="dark_frame"/>
    </visual>
    <visual name="upper_deck">
      <origin xyz="0 0 {0.206 - wr:.4f}" rpy="0 0 0"/>
      <geometry><box size="{ch['deck_length']} {ch['deck_width']} {ch['deck_height']}"/></geometry>
      <material name="aluminum"/>
    </visual>
    <collision>
      <origin xyz="0 0 {0.175 - wr:.4f}" rpy="0 0 0"/>
      <geometry><box size="{ch['deck_length']} {ch['deck_width']} {ch['lower_height'] + ch['deck_height']:.4f}"/></geometry>
    </collision>
  </link>

  <!-- 4WD Wheel Macro -->
  <xacro:macro name="rover_wheel" params="prefix x_pos y_pos">
    <link name="${{prefix}}_wheel_link">
      <inertial>
        <origin xyz="0 0 0" rpy="0 0 0"/>
        <mass value="{in_w['mass_kg']}"/>
        <inertia ixx="{in_w['ixx']}" ixy="0" ixz="0" iyy="{in_w['iyy']}" iyz="0" izz="{in_w['izz']}"/>
      </inertial>
      <visual>
        <origin xyz="0 0 0" rpy="${{pi/2}} 0 0"/>
        <geometry><cylinder radius="${{wheel_radius}}" length="${{wheel_width}}"/></geometry>
        <material name="rubber"/>
      </visual>
      <collision>
        <origin xyz="0 0 0" rpy="${{pi/2}} 0 0"/>
        <geometry><cylinder radius="${{wheel_radius}}" length="${{wheel_width}}"/></geometry>
      </collision>
    </link>
    <joint name="${{prefix}}_wheel_joint" type="continuous">
      <parent link="base_link"/>
      <child link="${{prefix}}_wheel_link"/>
      <origin xyz="${{x_pos}} ${{y_pos}} 0" rpy="0 0 0"/>
      <axis xyz="0 1 0"/>
      <dynamics damping="0.2" friction="0.1"/>
    </joint>
  </xacro:macro>

  <xacro:rover_wheel prefix="front_left"  x_pos="{ half_wb:.4f}" y_pos="{ half_tr:.4f}"/>
  <xacro:rover_wheel prefix="front_right" x_pos="{ half_wb:.4f}" y_pos="{-half_tr:.4f}"/>
  <xacro:rover_wheel prefix="rear_left"   x_pos="{-half_wb:.4f}" y_pos="{ half_tr:.4f}"/>
  <xacro:rover_wheel prefix="rear_right"  x_pos="{-half_wb:.4f}" y_pos="{-half_tr:.4f}"/>

  <!-- 360-Degree LiDAR Sensor Link -->
  <link name="lidar_link">
    <inertial>
      <mass value="{in_l['mass_kg']}"/>
      <inertia ixx="{in_l['ixx']}" ixy="0" ixz="0" iyy="{in_l['iyy']}" iyz="0" izz="{in_l['izz']}"/>
    </inertial>
    <visual>
      <geometry><cylinder radius="{sn['lidar_radius']}" length="{sn['lidar_height']}"/></geometry>
      <material name="dark_frame"/>
    </visual>
  </link>
  <joint name="lidar_joint" type="fixed">
    <parent link="base_link"/>
    <child link="lidar_link"/>
    <origin xyz="{sn['lidar_pos_xyz'][0]} {sn['lidar_pos_xyz'][1]} {sn['lidar_pos_xyz'][2] - wr:.4f}" rpy="0 0 0"/>
  </joint>

  <!-- Stereo RGB-D + Thermal Camera Link -->
  <link name="camera_link">
    <inertial>
      <mass value="{in_c['mass_kg']}"/>
      <inertia ixx="{in_c['ixx']}" ixy="0" ixz="0" iyy="{in_c['iyy']}" iyz="0" izz="{in_c['izz']}"/>
    </inertial>
    <visual>
      <geometry><box size="{sn['camera_size_xyz'][0]} {sn['camera_size_xyz'][1]} {sn['camera_size_xyz'][2]}"/></geometry>
      <material name="slate"/>
    </visual>
  </link>
  <joint name="camera_joint" type="fixed">
    <parent link="base_link"/>
    <child link="camera_link"/>
    <origin xyz="{sn['camera_pos_xyz'][0]} {sn['camera_pos_xyz'][1]} {sn['camera_pos_xyz'][2] - wr:.4f}" rpy="0 0 0"/>
  </joint>

  <!-- Edge Compute Enclosure -->
  <link name="compute_link">
    <inertial>
      <mass value="{in_p['mass_kg']}"/>
      <inertia ixx="{in_p['ixx']}" ixy="0" ixz="0" iyy="{in_p['iyy']}" iyz="0" izz="{in_p['izz']}"/>
    </inertial>
    <visual>
      <geometry><box size="{cp['box_size_xyz'][0]} {cp['box_size_xyz'][1]} {cp['box_size_xyz'][2]}"/></geometry>
      <material name="slate"/>
    </visual>
  </link>
  <joint name="compute_joint" type="fixed">
    <parent link="base_link"/>
    <child link="compute_link"/>
    <origin xyz="{cp['box_pos_xyz'][0]} {cp['box_pos_xyz'][1]} {cp['box_pos_xyz'][2] - wr:.4f}" rpy="0 0 0"/>
  </joint>

  <!-- Gazebo Harmonic Differential-Drive & Lidar Plugins -->
  <gazebo>
    <plugin filename="gz-sim-diff-drive-system" name="gz::sim::systems::DiffDrive">
      <left_joint>front_left_wheel_joint</left_joint>
      <left_joint>rear_left_wheel_joint</left_joint>
      <right_joint>front_right_wheel_joint</right_joint>
      <right_joint>rear_right_wheel_joint</right_joint>
      <wheel_separation>{dt['track_width']}</wheel_separation>
      <wheel_radius>{wr}</wheel_radius>
      <odom_publish_frequency>30</odom_publish_frequency>
      <topic>cmd_vel</topic>
    </plugin>
  </gazebo>

  <gazebo reference="lidar_link">
    <sensor name="gpu_lidar" type="gpu_lidar">
      <update_rate>20</update_rate>
      <topic>scan</topic>
      <ray>
        <scan><horizontal><samples>{sn['lidar_beams']}</samples><min_angle>-3.14159</min_angle><max_angle>3.14159</max_angle></horizontal></scan>
        <range><min>0.18</min><max>{sn['lidar_range_m']}</max></range>
      </ray>
    </sensor>
  </gazebo>
</robot>
"""
    URDF_PATH.parent.mkdir(parents=True, exist_ok=True)
    URDF_PATH.write_text(urdf, encoding="utf-8")


def main():
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    params = json.loads(PARAMS_PATH.read_text(encoding="utf-8"))
    parts = build_rover_meshes(params)
    bom = compute_bom_and_inertia(params)

    glb_path = EXPORTS_DIR / "autonomous_inspection_rover.glb"
    stl_path = EXPORTS_DIR / "autonomous_inspection_rover.stl"
    step_path = EXPORTS_DIR / "autonomous_inspection_rover.step"
    bom_json = EXPORTS_DIR / "bom_inertia.json"
    bom_md = EXPORTS_DIR / "bom_inertia.md"

    export_glb(glb_path, parts)
    export_stl(stl_path, parts)
    export_step_ap214(step_path, params)
    bom_json.write_text(json.dumps(bom, indent=2) + "\n", encoding="utf-8")

    md_lines = [
        "# Bill of Materials & Mass Properties",
        "",
        f"- **Total Assembly Mass**: `{bom['total_mass_kg']} kg`",
        f"- **Center of Mass (REP-103 XYZ)**: `{bom['assembly_com_xyz_m']} m`",
        "",
        "| Component | Qty | Unit Mass (kg) | Subtotal (kg) | Material |",
        "|---|---:|---:|---:|---|",
    ]
    for item in bom["bom"]:
        md_lines.append(
            f"| {item['part']} | {item['qty']} | {item['mass_kg']:.2f} | {item['qty'] * item['mass_kg']:.2f} | {item['material']} |"
        )
    bom_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    write_urdf_xacro(params, bom)

    tris = sum(len(m.positions) // 9 for _, m, _, _, _ in parts)
    print(f"CAD Pipeline Complete ({tris} triangles):")
    print(f"  GLB  -> {glb_path} ({glb_path.stat().st_size:,} bytes)")
    print(f"  STL  -> {stl_path} ({stl_path.stat().st_size:,} bytes)")
    print(f"  STEP -> {step_path} ({step_path.stat().st_size:,} bytes)")
    print(f"  BOM  -> {bom_json} (Total mass: {bom['total_mass_kg']} kg)")
    print(f"  URDF -> {URDF_PATH}")


if __name__ == "__main__":
    main()
