#!/usr/bin/env python3
"""
Runs the full end-to-end Autonomous Industrial Inspection Rover mission simulation
(real kinematics + 72-beam LiDAR SLAM + A* dynamic replanning + pixel-level CV
gauge/thermal inspection + ReAct Agentic AI Supervisor), writes `docs/mission_report.md`
and `docs/mission_metrics.json`, and renders two real simulation demo GIFs:
  1. docs/demos/mission_autonomy_replay.gif
  2. docs/demos/cv_inspection_anomaly.gif
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from rover_agent.supervisor import MissionSupervisor
from rover_agent.tools import RoverSimulationRuntime

OUT_DEMOS = ROOT / "docs" / "demos"
OUT_DEMOS.mkdir(parents=True, exist_ok=True)

W, H = 800, 450
FONT_SM = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 11)
FONT_MD = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 12)
FONT_B = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 13)

BG_DARK = (17, 20, 24)
BG_PANEL = (24, 28, 34)
BORDER = (46, 53, 64)
TEXT_PRI = (236, 239, 244)
TEXT_MUTED = (142, 152, 166)
TERRACOTTA = (218, 94, 52)
SLATE_BLUE = (74, 152, 206)
TEAL = (62, 184, 156)
AMBER = (232, 174, 62)


def draw_header(draw: ImageDraw.ImageDraw, title: str, badge: str, col: tuple[int, int, int]) -> None:
    draw.rectangle([0, 0, W, 36], fill=(13, 15, 19))
    draw.line([0, 36, W, 36], fill=BORDER, width=1)
    draw.text((16, 10), title, font=FONT_B, fill=TEXT_PRI)
    rx = W - draw.textlength(badge, font=FONT_SM) - 20
    draw.ellipse([rx - 14, 14, rx - 6, 22], fill=col)
    draw.text((rx, 11), badge, font=FONT_SM, fill=TEXT_MUTED)


def render_mission_replay_gif(runtime: RoverSimulationRuntime, report) -> Path:
    """Render live mission replay directly from recorded simulation frames."""
    fac = runtime.facility
    map_x0, map_y0, map_x1, map_y1 = 16, 48, 524, 434
    sx = (map_x1 - map_x0) / fac.width
    sy = (map_y1 - map_y0) / fac.height

    def w2p(wx: float, wy: float) -> tuple[float, float]:
        return (map_x0 + wx * sx, map_y1 - wy * sy)

    # Sample up to 64 evenly distributed frames across the full mission
    raw_frames = runtime.frames
    step = max(1, len(raw_frames) // 62)
    sampled = raw_frames[::step]
    if sampled[-1] is not raw_frames[-1]:
        sampled.append(raw_frames[-1])

    gif_frames: list[Image.Image] = []
    trail: list[tuple[float, float]] = []

    for fi, fr in enumerate(sampled):
        img = Image.new("RGB", (W, H), BG_DARK)
        draw = ImageDraw.Draw(img, "RGBA")
        draw_header(
            draw,
            "AUTONOMOUS ROVER // LIVE LIDAR SLAM + A* NAV + AGENTIC SUPERVISOR",
            f"RMSE {report.slam_pose_rmse_m:.3f}m | {report.collisions} COLLISIONS",
            TEAL,
        )

        # Map frame
        draw.rectangle([map_x0, map_y0, map_x1, map_y1], fill=(20, 24, 30), outline=BORDER, width=1)
        for gx in range(1, int(fac.width)):
            px = map_x0 + gx * sx
            draw.line([px, map_y0 + 1, px, map_y1 - 1], fill=(27, 32, 40), width=1)
        for gy in range(1, int(fac.height)):
            py = map_y1 - gy * sy
            draw.line([map_x0 + 1, py, map_x1 - 1, py], fill=(27, 32, 40), width=1)

        # Draw facility obstacles + dynamic hazard
        for ob in fac.obstacles:
            p0 = w2p(ob.x0, ob.y1)
            p1 = w2p(ob.x1, ob.y0)
            if ob.dynamic:
                draw.rectangle([p0[0] - 5, p0[1] - 5, p1[0] + 5, p1[1] + 5], fill=(232, 174, 62, 32), outline=AMBER, width=1)
                draw.rectangle([p0[0], p0[1], p1[0], p1[1]], fill=(92, 68, 28), outline=AMBER, width=2)
                draw.text((p0[0] + 4, p0[1] + 4), "HAZARD", font=FONT_SM, fill=AMBER)
            else:
                draw.rectangle([p0[0] - 4, p0[1] - 4, p1[0] + 4, p1[1] + 4], fill=(218, 94, 52, 18), outline=(218, 94, 52, 60), width=1)
                draw.rectangle([p0[0], p0[1], p1[0], p1[1]], fill=(42, 49, 59), outline=(88, 100, 118), width=1)

        # Draw dock
        dk = w2p(fac.dock_pose[0], fac.dock_pose[1])
        draw.rectangle([dk[0] - 10, dk[1] - 10, dk[0] + 10, dk[1] + 10], outline=SLATE_BLUE, width=2)
        draw.text((dk[0] - 18, dk[1] + 12), "DOCK", font=FONT_SM, fill=SLATE_BLUE)

        # Draw 6 inspection stations with live state colors
        for st in fac.stations:
            sp = w2p(st.standoff_x, st.standoff_y)
            if st.station_id in fr.anomaly_stations:
                sc = TERRACOTTA
            elif st.station_id in fr.visited_stations:
                sc = TEAL
            else:
                sc = SLATE_BLUE
            draw.ellipse([sp[0] - 5, sp[1] - 5, sp[0] + 5, sp[1] + 5], fill=sc, outline=TEXT_PRI, width=1)
            draw.text((sp[0] + 8, sp[1] - 6), st.station_id, font=FONT_SM, fill=sc)

        # Draw rover trajectory trail
        rp = w2p(fr.true_pose.x, fr.true_pose.y)
        trail.append(rp)
        if len(trail) > 1:
            draw.line(trail, fill=(62, 184, 156, 120), width=2)

        # Draw active A* planned path
        if len(fr.path) > 1:
            p_pts = [w2p(x, y) for x, y in fr.path]
            draw.line(p_pts, fill=(74, 152, 206, 200), width=2)

        # Draw real 72-beam 360° LiDAR scan rays & hits
        for rel, dist, hit in zip(fr.scan.angles_rad, fr.scan.ranges_m, fr.scan.hit_flags):
            ang = fr.true_pose.theta + rel
            hx = fr.true_pose.x + dist * math.cos(ang)
            hy = fr.true_pose.y + dist * math.sin(ang)
            ep = w2p(hx, hy)
            draw.line([rp, ep], fill=(62, 184, 156, 26), width=1)
            if hit:
                draw.ellipse([ep[0] - 2, ep[1] - 2, ep[0] + 2, ep[1] + 2], fill=TEAL)

        # Draw rover footprint oriented by heading
        ch, sh = math.cos(fr.true_pose.theta), math.sin(fr.true_pose.theta)
        def to_r(lx: float, ly: float) -> tuple[float, float]:
            wx = fr.true_pose.x + lx * ch - ly * sh
            wy = fr.true_pose.y + lx * sh + ly * ch
            return w2p(wx, wy)
        hull = [to_r(0.28, -0.20), to_r(0.28, 0.20), to_r(-0.26, 0.20), to_r(-0.26, -0.20)]
        draw.polygon(hull, fill=TERRACOTTA, outline=TEXT_PRI)
        draw.line([to_r(0.0, 0.0), to_r(0.42, 0.0)], fill=TEXT_PRI, width=2)

        # Right Telemetry + Agentic Trace Panel
        px0, py0, px1, py1 = 538, 48, 784, 434
        draw.rectangle([px0, py0, px1, py1], fill=BG_PANEL, outline=BORDER, width=1)
        draw.text((px0 + 12, py0 + 10), "REALTIME TELEMETRY", font=FONT_B, fill=TEXT_PRI)
        draw.line([px0 + 10, py0 + 32, px1 - 10, py0 + 32], fill=BORDER, width=1)

        rows = [
            ("SIM TIME", f"{fr.sim_time_s:05.1f} s"),
            ("EST POSE", f"({fr.est_pose.x:04.1f}, {fr.est_pose.y:04.1f})m"),
            ("BATTERY ", f"{fr.battery_pct:05.1f} %"),
            ("STATIONS", f"{len(fr.visited_stations)} / {len(fac.stations)} done"),
            ("ANOMALY ", f"{len(fr.anomaly_stations)} logged"),
            ("REPLANS ", f"{report.dynamic_replans} hazard"),
        ]
        yc = py0 + 42
        for k, v in rows:
            draw.text((px0 + 12, yc), k, font=FONT_SM, fill=TEXT_MUTED)
            vc = TERRACOTTA if (k.strip() == "ANOMALY" and fr.anomaly_stations) else TEXT_PRI
            draw.text((px0 + 96, yc), v, font=FONT_SM, fill=vc)
            yc += 22

        yc += 8
        draw.line([px0 + 10, yc, px1 - 10, yc], fill=BORDER, width=1)
        yc += 10
        draw.text((px0 + 12, yc), "AGENT TOOL DISPATCH", font=FONT_B, fill=TEXT_PRI)
        yc += 24
        draw.rectangle([px0 + 10, yc, px1 - 10, yc + 42], fill=(32, 38, 48), outline=TERRACOTTA, width=1)
        draw.text((px0 + 16, yc + 6), f"> {fr.active_tool}()", font=FONT_SM, fill=TERRACOTTA)
        draw.text((px0 + 16, yc + 22), fr.status_line[:28], font=FONT_SM, fill=TEXT_PRI)

        yc += 54
        draw.text((px0 + 12, yc), "DETECTED INCIDENTS", font=FONT_B, fill=TEXT_PRI)
        yc += 22
        if not fr.anomaly_stations:
            draw.text((px0 + 12, yc), "Scanning stations...", font=FONT_SM, fill=TEXT_MUTED)
        else:
            for inc in report.incidents:
                if inc["station_id"] in fr.anomaly_stations:
                    draw.rectangle([px0 + 10, yc, px1 - 10, yc + 34], fill=(42, 26, 24), outline=TERRACOTTA, width=1)
                    draw.text((px0 + 16, yc + 4), f"{inc['station_id']} [{inc['severity']}]", font=FONT_SM, fill=TERRACOTTA)
                    draw.text((px0 + 16, yc + 18), inc["summary"][:28], font=FONT_SM, fill=TEXT_PRI)
                    yc += 40

        gif_frames.append(img)

    out_path = OUT_DEMOS / "mission_autonomy_replay.gif"
    base_pal = gif_frames[-1].quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    q_frames = [f.quantize(palette=base_pal, dither=Image.Dither.NONE) for f in gif_frames]
    q_frames[0].save(out_path, save_all=True, append_images=q_frames[1:], optimize=True, duration=105, loop=0)
    return out_path


def render_cv_inspection_gif(runtime: RoverSimulationRuntime) -> Path:
    """Render live CV inspection GIF cycling through actual captured station frames & detections."""
    gif_frames: list[Image.Image] = []

    for cap in runtime.captured_inspections:
        g_img = cap.gauge_image.resize((276, 207), Image.Resampling.LANCZOS)
        t_img = cap.thermal_image.resize((276, 207), Image.Resampling.NEAREST)
        gx_scale = 276.0 / cap.gauge_image.width
        gy_scale = 207.0 / cap.gauge_image.height
        tx_scale = 276.0 / cap.thermal_image.width
        ty_scale = 207.0 / cap.thermal_image.height

        # Render 5 animated frames per station (live scan sweep + status pulse)
        for sub in range(5):
            img = Image.new("RGB", (W, H), BG_DARK)
            img.paste(g_img, (16, 62))
            img.paste(t_img, (304, 62))
            draw = ImageDraw.Draw(img, "RGBA")

            has_anom = bool(cap.scene_graph["active_anomalies"])
            draw_header(
                draw,
                f"CV INSPECTION // {cap.station_id} — {cap.station_label.upper()}",
                "ANOMALY DETECTED" if has_anom else "STATION NOMINAL",
                TERRACOTTA if has_anom else TEAL,
            )

            # Panel labels
            draw.text((16, 44), "RGB DIAL GAUGE READER (POLAR CV)", font=FONT_SM, fill=TEXT_MUTED)
            draw.text((304, 44), "LWIR THERMAL BLOB DETECTOR (BFS)", font=FONT_SM, fill=TEXT_MUTED)

            # Draw REAL CV gauge detections onto RGB view
            gr = cap.gauge_reading
            cx = 16 + gr.dial_center_xy[0] * gx_scale
            cy = 62 + gr.dial_center_xy[1] * gy_scale
            rad = gr.dial_radius_px * gx_scale
            tx = 16 + gr.needle_tip_xy[0] * gx_scale
            ty = 62 + gr.needle_tip_xy[1] * gy_scale
            g_col = TERRACOTTA if gr.status == "OVERPRESSURE" else (AMBER if gr.status == "WARNING" else TEAL)
            draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], outline=g_col, width=2)
            draw.line([(cx, cy), (tx, ty)], fill=g_col, width=3)
            draw.ellipse([tx - 4, ty - 4, tx + 4, ty + 4], fill=g_col, outline=TEXT_PRI, width=1)
            draw.rectangle([16, 62, 16 + 276, 62 + 207], outline=g_col if gr.status != "NOMINAL" else BORDER, width=2)

            # Draw REAL CV thermal hotspot bounding boxes onto LWIR view
            tr = cap.thermal_result
            t_col = TERRACOTTA if tr.status == "CRITICAL" else (AMBER if tr.status == "WARNING" else TEAL)
            for blob in tr.blobs:
                bx0, by0, bx1, by1 = blob.bbox_xyxy
                rx0 = 304 + bx0 * tx_scale
                ry0 = 62 + by0 * ty_scale
                rx1 = 304 + bx1 * tx_scale
                ry1 = 62 + by1 * ty_scale
                draw.rectangle([rx0 - 3, ry0 - 3, rx1 + 3, ry1 + 3], outline=TERRACOTTA, width=2)
                draw.rectangle([rx0 - 3, max(64, ry0 - 18), rx0 + 106, ry0 - 2], fill=(17, 20, 24, 220), outline=TERRACOTTA, width=1)
                draw.text((rx0 + 2, max(66, ry0 - 16)), f"PEAK {blob.peak_temp_c:.1f}C", font=FONT_SM, fill=TEXT_PRI)
            draw.rectangle([304, 62, 304 + 276, 62 + 207], outline=t_col if tr.status != "NOMINAL" else BORDER, width=2)

            # Subtle animated scanline indicator
            scan_y = 62 + int(((sub + 0.5) / 5.0) * 207)
            draw.line([16, scan_y, 292, scan_y], fill=(74, 152, 206, 90), width=1)
            draw.line([304, scan_y, 580, scan_y], fill=(74, 152, 206, 90), width=1)

            # Bottom CV measurement strips
            draw.rectangle([16, 278, 292, 434], fill=BG_PANEL, outline=BORDER, width=1)
            draw.text((28, 290), "GAUGE CV OUTPUT", font=FONT_B, fill=TEXT_PRI)
            draw.text((28, 316), f"PRESSURE   : {gr.pressure_bar:.2f} bar", font=FONT_MD, fill=g_col)
            draw.text((28, 340), f"NEEDLE ANG : {gr.needle_angle_deg:.1f} deg", font=FONT_SM, fill=TEXT_PRI)
            draw.text((28, 362), f"CONFIDENCE : {gr.confidence:.3f}", font=FONT_SM, fill=TEXT_PRI)
            draw.text((28, 384), f"STATUS     : {gr.status}", font=FONT_B, fill=g_col)

            draw.rectangle([304, 278, 580, 434], fill=BG_PANEL, outline=BORDER, width=1)
            draw.text((316, 290), "THERMAL CV OUTPUT", font=FONT_B, fill=TEXT_PRI)
            draw.text((316, 316), f"PEAK TEMP  : {tr.max_temp_c:.1f} C", font=FONT_MD, fill=t_col)
            draw.text((316, 340), f"AMBIENT    : {tr.ambient_mean_c:.1f} C", font=FONT_SM, fill=TEXT_PRI)
            draw.text((316, 362), f"HOTSPOTS   : {len(tr.blobs)} cluster(s)", font=FONT_SM, fill=TEXT_PRI)
            draw.text((316, 384), f"STATUS     : {tr.status}", font=FONT_B, fill=t_col)

            # Right Panel: Live Semantic Scene Graph + Agent Action
            rx0, ry0, rx1, ry1 = 594, 44, 786, 434
            draw.rectangle([rx0, ry0, rx1, ry1], fill=BG_PANEL, outline=BORDER, width=1)
            draw.text((rx0 + 12, ry0 + 12), "SCENE GRAPH JSON", font=FONT_B, fill=TEXT_PRI)
            draw.line([rx0 + 10, ry0 + 34, rx1 - 10, ry0 + 34], fill=BORDER, width=1)
            sg = cap.scene_graph
            lines = [
                f"station : {sg['station_id']}",
                f"pose_x  : {sg['robot_pose']['x_m']:.2f} m",
                f"pose_y  : {sg['robot_pose']['y_m']:.2f} m",
                f"clear_f : {sg['lidar_clearances_m']['front']:.2f} m",
                f"clear_m : {sg['lidar_clearances_m']['min_all']:.2f} m",
                f"bar_cv  : {gr.pressure_bar:.2f} bar",
                f"temp_cv : {tr.max_temp_c:.1f} C",
                f"alerts  : {len(sg['active_anomalies'])}",
            ]
            yc = ry0 + 46
            for ln in lines:
                draw.text((rx0 + 12, yc), ln, font=FONT_SM, fill=TEXT_PRI)
                yc += 22

            yc += 10
            draw.line([rx0 + 10, yc, rx1 - 10, yc], fill=BORDER, width=1)
            yc += 12
            draw.text((rx0 + 12, yc), "AGENTIC ACTION", font=FONT_B, fill=TEXT_PRI)
            yc += 24
            if has_anom:
                draw.rectangle([rx0 + 10, yc, rx1 - 10, yc + 66], fill=(42, 26, 24), outline=TERRACOTTA, width=1)
                draw.text((rx0 + 16, yc + 8), "> log_incident()", font=FONT_SM, fill=TERRACOTTA)
                anom = sg["active_anomalies"][0]
                draw.text((rx0 + 16, yc + 26), f"type: {anom['type'][:13]}", font=FONT_SM, fill=TEXT_PRI)
                draw.text((rx0 + 16, yc + 44), f"sev : {anom['severity']}", font=FONT_SM, fill=TERRACOTTA)
            else:
                draw.rectangle([rx0 + 10, yc, rx1 - 10, yc + 52], fill=(22, 38, 34), outline=TEAL, width=1)
                draw.text((rx0 + 16, yc + 8), "> station_verified", font=FONT_SM, fill=TEAL)
                draw.text((rx0 + 16, yc + 28), "proceed -> next wp", font=FONT_SM, fill=TEXT_PRI)

            gif_frames.append(img)

    out_path = OUT_DEMOS / "cv_inspection_anomaly.gif"
    base_pal = gif_frames[len(gif_frames) // 2].quantize(colors=144, method=Image.Quantize.MEDIANCUT)
    q_frames = [f.quantize(palette=base_pal, dither=Image.Dither.NONE) for f in gif_frames]
    q_frames[0].save(out_path, save_all=True, append_images=q_frames[1:], optimize=True, duration=210, loop=0)
    return out_path


def main() -> None:
    runtime = RoverSimulationRuntime(seed=7, record_frames=True)
    supervisor = MissionSupervisor(runtime)
    report = supervisor.run_mission(
        "Inspect all 6 industrial plant stations, detect pressure or thermal anomalies, avoid blocked corridors, and return to DOCK-0."
    )

    report_md = ROOT / "docs" / "mission_report.md"
    metrics_json = ROOT / "docs" / "mission_metrics.json"
    report_md.write_text(report.to_markdown(), encoding="utf-8")
    metrics = {
        "completed": report.completed,
        "stations_inspected": len(report.stations_inspected),
        "anomalies_logged": len(report.incidents),
        "distance_traveled_m": report.distance_traveled_m,
        "sim_duration_s": report.sim_duration_s,
        "slam_pose_rmse_m": report.slam_pose_rmse_m,
        "map_coverage_pct": report.map_coverage_pct,
        "dynamic_replans": report.dynamic_replans,
        "collisions": report.collisions,
        "final_battery_pct": report.final_battery_pct,
        "incidents": report.incidents,
    }
    metrics_json.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    gif1 = render_mission_replay_gif(runtime, report)
    gif2 = render_cv_inspection_gif(runtime)

    print("End-to-End Autonomous Mission Summary:")
    print(json.dumps(metrics, indent=2))
    print(f"Rendered GIF 1 -> {gif1} ({gif1.stat().st_size:,} bytes)")
    print(f"Rendered GIF 2 -> {gif2} ({gif2.stat().st_size:,} bytes)")
    print(f"Report         -> {report_md}")


if __name__ == "__main__":
    main()
