"""Generate three dedicated synthetic Indian highway warning-distance videos
and machine-readable ground-truth JSON under `data/sample/warning_distance/`.

Does NOT overwrite or delete any existing sample videos.
All generated outputs are clearly labelled SYNTHETIC DEMONSTRATION DATA.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


OUT_DIR = Path("data/sample/warning_distance")
W, H = 1280, 720
FPS = 24
DURATION_S = 6.0
TOTAL_FRAMES = int(FPS * DURATION_S)  # 144 frames

# Matches models/model_config/warning_distance_rules.yaml (unverified demo placeholder)
ILLUSTRATIVE_THRESHOLD_M = 120.0
ROAD_TYPE = "national_highway"
SPEED_KMH = 80


def _project_road_point(lateral_m: float, ahead_m: float, curve_offset_m: float = 0.0) -> Optional[tuple[int, int, float]]:
    """Simple pinhole projection from road coordinates to 1280x720 dashcam pixels."""
    if ahead_m <= 2.5 or ahead_m > 260.0:
        return None
    f_px = 760.0
    cam_h = 1.45
    horizon_y = int(H * 0.44)
    scale = f_px / ahead_m
    cx = W * 0.5 + (lateral_m + curve_offset_m) * scale
    cy = horizon_y + cam_h * scale
    return int(round(cx)), int(round(cy)), scale


def _draw_sharp_curve_sign(frame: np.ndarray, base_x: int, base_y: int, scale: float, visibility: float = 1.0) -> None:
    """Draw a post-mounted Indian IRC-style red-border triangular sharp-curve warning sign."""
    sign_h = max(10, int(round(1.05 * scale)))
    post_h = max(18, int(round(2.4 * scale)))
    if sign_h < 8 or base_x < -120 or base_x > W + 120:
        return

    overlay = frame.copy()
    post_w = max(2, int(round(0.11 * scale)))
    top_y = base_y - post_h
    cv2.rectangle(overlay, (base_x - post_w // 2, top_y), (base_x + post_w // 2, base_y), (75, 80, 88), -1)

    half_w = int(round(sign_h * 0.58))
    apex = (base_x, top_y - int(round(sign_h * 0.15)))
    left = (base_x - half_w, top_y + sign_h - int(round(sign_h * 0.15)))
    right = (base_x + half_w, top_y + sign_h - int(round(sign_h * 0.15)))
    tri = np.array([apex, right, left], dtype=np.int32)

    cv2.fillPoly(overlay, [tri], (242, 242, 242))
    border_t = max(2, int(round(sign_h * 0.12)))
    cv2.polylines(overlay, [tri], True, (30, 35, 205), border_t, cv2.LINE_AA)

    # Curved black arrow inside triangle
    if sign_h >= 20:
        arr_t = max(2, int(round(sign_h * 0.08)))
        mid_y = (apex[1] + left[1]) // 2 + int(sign_h * 0.12)
        p1 = (base_x - int(half_w * 0.18), mid_y + int(sign_h * 0.18))
        p2 = (base_x - int(half_w * 0.18), mid_y - int(sign_h * 0.02))
        p3 = (base_x + int(half_w * 0.22), mid_y - int(sign_h * 0.18))
        pts = np.array([p1, p2, p3], dtype=np.int32)
        cv2.polylines(overlay, [pts], False, (18, 18, 18), arr_t, cv2.LINE_AA)
        cv2.arrowedLine(overlay, p2, p3, (18, 18, 18), arr_t, tipLength=0.55)

    cv2.addWeighted(overlay, visibility, frame, 1.0 - visibility, 0, frame)


def _draw_curve_hazard_chevron(frame: np.ndarray, base_x: int, base_y: int, scale: float) -> None:
    """Draw black-and-yellow curve hazard chevron marker board at road bend."""
    bw = max(10, int(round(0.95 * scale)))
    bh = max(8, int(round(0.62 * scale)))
    post_h = max(10, int(round(1.1 * scale)))
    if base_x < -120 or base_x > W + 120:
        return
    cv2.rectangle(frame, (base_x - 2, base_y - post_h), (base_x + 2, base_y), (65, 70, 75), -1)
    x1, y1 = base_x - bw // 2, base_y - post_h - bh // 2
    x2, y2 = base_x + bw // 2, base_y - post_h + bh // 2
    cv2.rectangle(frame, (x1, y1), (x2, y2), (18, 200, 245), -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (25, 25, 25), max(1, bw // 18))
    mid_y = (y1 + y2) // 2
    chev = np.array([[x1 + bw // 4, y1 + 2], [x2 - bw // 6, mid_y], [x1 + bw // 4, y2 - 2]], dtype=np.int32)
    cv2.polylines(frame, [chev], False, (15, 15, 15), max(2, bw // 9), cv2.LINE_AA)


def _render_scenario_video(
    out_path: Path,
    title: str,
    badge_text: str,
    sign_s_m: Optional[float],
    hazard_s_m: Optional[float],
    fog_alpha: float = 0.0,
    cam_start_m: float = 0.0,
    cam_speed_mps: float = 22.0,
) -> list[float]:
    """Render a synthetic dashcam MP4 and return key frame timestamps (seconds)."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, FPS, (W, H))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open VideoWriter for {out_path}")

    horizon_y = int(H * 0.44)
    key_ts: list[float] = []
    sign_recorded = False
    hazard_recorded = False

    for fi in range(TOTAL_FRAMES):
        t = fi / float(FPS)
        cam_s = cam_start_m + cam_speed_mps * t

        # Sky gradient + hills
        frame = np.zeros((H, W, 3), dtype=np.uint8)
        for y in range(horizon_y):
            alpha = y / max(1, horizon_y)
            frame[y, :] = (
                int(215 - 35 * alpha),
                int(190 - 20 * alpha),
                int(155 - 10 * alpha),
            )
        # Distant Indian plateau ridge
        ridge = np.array([
            [0, horizon_y], [180, horizon_y - 36], [390, horizon_y - 18],
            [620, horizon_y - 48], [860, horizon_y - 24], [1100, horizon_y - 42],
            [W, horizon_y - 14], [W, horizon_y + 10], [0, horizon_y + 10]
        ], dtype=np.int32)
        cv2.fillPoly(frame, [ridge], (138, 134, 128))

        # Ground shoulder (dry grass/earth)
        frame[horizon_y:, :] = (78, 108, 92)

        # Asphalt highway polygon with gentle curve beyond hazard_s_m
        def _curve_dx(dist_ahead: float) -> float:
            if hazard_s_m is None:
                return 0.0
            world_s = cam_s + dist_ahead
            if world_s <= hazard_s_m:
                return 0.0
            ds = world_s - hazard_s_m
            return 0.0085 * ds * ds

        left_edge = []
        right_edge = []
        for dist in np.linspace(3.0, 220.0, 40):
            cdx = _curve_dx(float(dist))
            lp = _project_road_point(-5.2, float(dist), cdx)
            rp = _project_road_point(5.2, float(dist), cdx)
            if lp and rp:
                left_edge.append((lp[0], lp[1]))
                right_edge.append((rp[0], rp[1]))
        if len(left_edge) >= 2:
            poly = np.array(left_edge + right_edge[::-1], dtype=np.int32)
            cv2.fillPoly(frame, [poly], (76, 78, 82))
            cv2.polylines(frame, [np.array(left_edge, dtype=np.int32)], False, (235, 235, 235), 3, cv2.LINE_AA)
            cv2.polylines(frame, [np.array(right_edge, dtype=np.int32)], False, (235, 235, 235), 3, cv2.LINE_AA)

        # Dashed lane center markings scrolling toward camera
        dash_start = math.floor(cam_s / 8.0) * 8.0
        for s_mark in np.arange(dash_start, cam_s + 210.0, 8.0):
            d1 = s_mark - cam_s
            d2 = s_mark + 3.2 - cam_s
            if d1 > 3.0 and d2 > 3.5:
                p1 = _project_road_point(0.0, float(d1), _curve_dx(float(d1)))
                p2 = _project_road_point(0.0, float(d2), _curve_dx(float(d2)))
                if p1 and p2:
                    cv2.line(frame, (p1[0], p1[1]), (p2[0], p2[1]), (220, 225, 228), max(2, int(p1[2] * 0.08)))

        # Draw hazard chevron markers (start of sharp curve)
        if hazard_s_m is not None:
            for offset_m in (0.0, 12.0, 24.0, 36.0):
                d_haz = (hazard_s_m + offset_m) - cam_s
                if 4.0 < d_haz < 220.0:
                    hp = _project_road_point(-5.6, d_haz, _curve_dx(d_haz))
                    if hp:
                        _draw_curve_hazard_chevron(frame, hp[0], hp[1], hp[2])
                        if offset_m == 0.0 and not hazard_recorded and 28.0 <= d_haz <= 65.0:
                            key_ts.append(round(t, 2))
                            hazard_recorded = True

        # Draw warning sign ahead on left shoulder
        if sign_s_m is not None:
            d_sign = sign_s_m - cam_s
            if 4.0 < d_sign < 220.0:
                sp = _project_road_point(-5.8, d_sign, _curve_dx(d_sign))
                if sp:
                    _draw_sharp_curve_sign(frame, sp[0], sp[1], sp[2], visibility=1.0 - 0.65 * fog_alpha)
                    if not sign_recorded and 24.0 <= d_sign <= 52.0:
                        key_ts.append(round(t, 2))
                        sign_recorded = True

        # Heavy fog/low-visibility veil for Scenario C
        if fog_alpha > 0.0:
            fog = np.full_like(frame, (192, 198, 202))
            frame = cv2.addWeighted(fog, fog_alpha, frame, 1.0 - fog_alpha, 0)

        # Subtle dashboard hood
        hood = np.array([[0, H], [0, H - 56], [W // 2, H - 72], [W, H - 56], [W, H]], dtype=np.int32)
        cv2.fillPoly(frame, [hood], (28, 32, 38))

        # Top banner clearly marking synthetic demonstration data
        cv2.rectangle(frame, (0, 0), (W, 58), (15, 23, 42), -1)
        cv2.putText(frame, f"SYNTHETIC DEMONSTRATION DATA  |  {title}", (24, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, badge_text, (W - 350, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (80, 210, 255), 2, cv2.LINE_AA)

        # Bottom telemetry bar (simulated chainage — never real GPS)
        cv2.putText(
            frame,
            f"Sim Chainage: {cam_s:5.1f} m  |  t = {t:4.2f} s  |  Speed: {SPEED_KMH} km/h (Simulated)",
            (24, H - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (215, 225, 235),
            2,
            cv2.LINE_AA,
        )

        writer.write(frame)

    writer.release()
    if not key_ts:
        key_ts = [round(DURATION_S * 0.35, 2), round(DURATION_S * 0.70, 2)]
    return sorted(set(key_ts))


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    scenarios = [
        {
            "scenario_id": "SCENARIO_A_PASS",
            "display_label": "Adequate Warning Distance – PASS demo",
            "video_filename": "warning_distance_pass.mp4",
            "title": "Scenario A: Sharp Curve Advance Warning",
            "badge_text": "SIMULATED | DEMO A",
            "sign_type": "sharp_curve",
            "hazard_type": "sharp_curve",
            "road_type": ROAD_TYPE,
            "speed_kmh": SPEED_KMH,
            "sign_position_m": 45.0,
            "hazard_position_m": 190.0,
            "cam_start_m": 0.0,
            "cam_speed_mps": 27.0,
            "fog_alpha": 0.0,
            "reference_threshold_m": ILLUSTRATIVE_THRESHOLD_M,
            "is_verified_standard": False,
            "expected_result": "PASS",
            "notes": (
                "SYNTHETIC DEMONSTRATION DATA. Sign placed at s=45.0 m ahead of "
                "sharp-curve hazard start at s=190.0 m (simulated advance distance = 145.0 m)."
            ),
        },
        {
            "scenario_id": "SCENARIO_B_FAIL",
            "display_label": "Inadequate Warning Distance – FAIL demo",
            "video_filename": "warning_distance_fail.mp4",
            "title": "Scenario B: Short Warning Distance",
            "badge_text": "SIMULATED | DEMO B",
            "sign_type": "sharp_curve",
            "hazard_type": "sharp_curve",
            "road_type": ROAD_TYPE,
            "speed_kmh": SPEED_KMH,
            "sign_position_m": 115.0,
            "hazard_position_m": 170.0,
            "cam_start_m": 45.0,
            "cam_speed_mps": 20.0,
            "fog_alpha": 0.0,
            "reference_threshold_m": ILLUSTRATIVE_THRESHOLD_M,
            "is_verified_standard": False,
            "expected_result": "FAIL",
            "notes": (
                "SYNTHETIC DEMONSTRATION DATA. Sign placed at s=115.0 m ahead of "
                "sharp-curve hazard start at s=170.0 m (simulated advance distance = 55.0 m)."
            ),
        },
        {
            "scenario_id": "SCENARIO_C_INSUFFICIENT",
            "display_label": "Insufficient Evidence – verification demo",
            "video_filename": "warning_distance_insufficient_evidence.mp4",
            "title": "Scenario C: Heavy Fog / Missing Measurement",
            "badge_text": "SIMULATED | DEMO C",
            "sign_type": "sharp_curve",
            "hazard_type": "sharp_curve",
            "road_type": ROAD_TYPE,
            "speed_kmh": SPEED_KMH,
            "sign_position_m": None,
            "hazard_position_m": None,
            "cam_start_m": 0.0,
            "cam_speed_mps": 18.0,
            "fog_alpha": 0.86,
            "reference_threshold_m": ILLUSTRATIVE_THRESHOLD_M,
            "is_verified_standard": False,
            "expected_result": "NEEDS VERIFICATION",
            "notes": (
                "SYNTHETIC DEMONSTRATION DATA. Dense fog prevents reliable sign/hazard "
                "localization; no valid longitudinal coordinates or calibration exist."
            ),
        },
    ]

    gt_records = []
    for sc in scenarios:
        out_mp4 = OUT_DIR / sc["video_filename"]
        ts_list = _render_scenario_video(
            out_path=out_mp4,
            title=sc["title"],
            badge_text=sc["badge_text"],
            sign_s_m=sc["sign_position_m"],
            hazard_s_m=sc["hazard_position_m"],
            fog_alpha=sc["fog_alpha"],
            cam_start_m=sc["cam_start_m"],
            cam_speed_mps=sc["cam_speed_mps"],
        )
        adv_m = (
            round(float(sc["hazard_position_m"]) - float(sc["sign_position_m"]), 2)
            if (sc["sign_position_m"] is not None and sc["hazard_position_m"] is not None)
            else None
        )
        gt_records.append(
            {
                "video_filename": sc["video_filename"],
                "video_path": str(out_mp4.as_posix()),
                "scenario_id": sc["scenario_id"],
                "display_label": sc["display_label"],
                "sign_type": sc["sign_type"],
                "hazard_type": sc["hazard_type"],
                "road_type": sc["road_type"],
                "speed_kmh": sc["speed_kmh"],
                "sign_position_m": sc["sign_position_m"],
                "hazard_position_m": sc["hazard_position_m"],
                "simulated_advance_distance_m": adv_m,
                "reference_threshold_m": sc["reference_threshold_m"],
                "reference_source": "DEMO_PLACEHOLDER_NOT_OFFICIAL_STANDARD",
                "is_verified_standard": sc["is_verified_standard"],
                "expected_result": sc["expected_result"],
                "key_frame_timestamps_s": ts_list,
                "fps": FPS,
                "duration_seconds": DURATION_S,
                "resolution": f"{W}x{H}",
                "is_synthetic_demo": True,
                "notes": sc["notes"],
            }
        )
        print(f"Generated {out_mp4} ({out_mp4.stat().st_size // 1024} KB) | advance={adv_m} m | key_ts={ts_list}")

    gt_path = OUT_DIR / "warning_distance_ground_truth.json"
    gt_payload = {
        "schema_version": "1.0",
        "data_classification": "SYNTHETIC DEMONSTRATION DATA (NOT REAL ROAD EVIDENCE)",
        "reference_notice": (
            "Illustrative placeholder threshold (120.0 m for sharp_curve, national_highway, "
            "80 km/h) — NOT an official Indian road-authority standard."
        ),
        "scenarios": gt_records,
    }
    gt_path.write_text(json.dumps(gt_payload, indent=2), encoding="utf-8")
    print(f"Saved ground truth: {gt_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
