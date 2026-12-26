"""Generate 4 dedicated synthetic Indian road Missing-Sign demo MP4 videos,
a demo inventory JSON, and a ground-truth JSON under `data/sample/missing_sign/`.

Preserves all existing sample videos. Clearly marks every asset as
SYNTHETIC DEMONSTRATION DATA (not authoritative road-authority inventory).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np


OUT_DIR = Path("data/sample/missing_sign")
W, H = 1280, 720
FPS = 24


def _project(lat_m: float, ahead_m: float) -> Optional[tuple[int, int, float]]:
    if ahead_m <= 2.5 or ahead_m > 220.0:
        return None
    f_px = 760.0
    cam_h = 1.45
    horizon_y = int(H * 0.44)
    scale = f_px / ahead_m
    cx = W * 0.5 + lat_m * scale
    cy = horizon_y + cam_h * scale
    return int(round(cx)), int(round(cy)), scale


def _draw_sign(
    frame: np.ndarray,
    sign_type: str,
    base_x: int,
    base_y: int,
    scale: float,
    obstructed: bool = False,
) -> None:
    sign_h = max(12, int(round(1.05 * scale)))
    post_h = max(20, int(round(2.45 * scale)))
    if sign_h < 10 or base_x < -140 or base_x > W + 140:
        return

    post_w = max(2, int(round(0.11 * scale)))
    top_y = base_y - post_h
    cv2.rectangle(frame, (base_x - post_w // 2, top_y), (base_x + post_w // 2, base_y), (72, 78, 86), -1)

    if sign_type == "speed_limit":
        r = max(8, int(round(sign_h * 0.48)))
        cy = top_y + int(r * 0.25)
        cv2.circle(frame, (base_x, cy), r, (242, 242, 242), -1, cv2.LINE_AA)
        cv2.circle(frame, (base_x, cy), r, (28, 32, 208), max(2, int(r * 0.19)), cv2.LINE_AA)
        if r >= 16:
            fs = max(0.35, r / 34.0)
            cv2.putText(frame, "60", (base_x - int(r * 0.55), cy + int(r * 0.28)), cv2.FONT_HERSHEY_SIMPLEX, fs, (20, 20, 20), max(1, int(r / 14)), cv2.LINE_AA)
    else:
        hw = int(round(sign_h * 0.58))
        apex = (base_x, top_y - int(round(sign_h * 0.15)))
        left = (base_x - hw, top_y + sign_h - int(round(sign_h * 0.15)))
        right = (base_x + hw, top_y + sign_h - int(round(sign_h * 0.15)))
        tri = np.array([apex, right, left], dtype=np.int32)
        cv2.fillPoly(frame, [tri], (242, 242, 242))
        cv2.polylines(frame, [tri], True, (28, 32, 208), max(2, int(round(sign_h * 0.12))), cv2.LINE_AA)
        if sign_h >= 22:
            mid_y = (apex[1] + left[1]) // 2 + int(sign_h * 0.12)
            t = max(2, int(sign_h * 0.08))
            if sign_type == "sharp_curve":
                pts = np.array([
                    (base_x - int(hw * 0.18), mid_y + int(sign_h * 0.18)),
                    (base_x - int(hw * 0.18), mid_y - int(sign_h * 0.02)),
                    (base_x + int(hw * 0.22), mid_y - int(sign_h * 0.18)),
                ], dtype=np.int32)
                cv2.polylines(frame, [pts], False, (18, 18, 18), t, cv2.LINE_AA)
                cv2.arrowedLine(frame, tuple(pts[1]), tuple(pts[2]), (18, 18, 18), t, tipLength=0.55)
            elif sign_type == "narrow_bridge":
                for sx in (-1, 1):
                    bx = base_x + sx * int(hw * 0.20)
                    cv2.line(frame, (bx, mid_y - int(sign_h * 0.20)), (bx, mid_y + int(sign_h * 0.20)), (18, 18, 18), t, cv2.LINE_AA)
                    cv2.line(frame, (bx, mid_y - int(sign_h * 0.20)), (bx + sx * int(hw * 0.14), mid_y - int(sign_h * 0.30)), (18, 18, 18), t, cv2.LINE_AA)

    if obstructed and sign_h >= 16:
        # Draw overhanging green tree branches across right/lower half of the sign face
        branch_color = (34, 88, 36)
        leaf_colors = [(38, 118, 42), (48, 138, 48), (28, 96, 36)]
        ox = base_x + int(sign_h * 0.35)
        oy = top_y + int(sign_h * 0.25)
        cv2.line(frame, (ox + int(sign_h * 0.9), oy - int(sign_h * 0.5)), (base_x - int(sign_h * 0.18), oy + int(sign_h * 0.2)), (48, 62, 42), max(2, int(sign_h * 0.08)))
        for idx, (dx, dy, rr) in enumerate([(0.22, -0.05, 0.26), (0.05, 0.10, 0.24), (0.34, 0.15, 0.28), (-0.08, 0.22, 0.20), (0.18, 0.28, 0.23)]):
            cv2.circle(
                frame,
                (base_x + int(dx * sign_h), top_y + int(dy * sign_h) + int(sign_h * 0.1)),
                max(4, int(rr * sign_h)),
                leaf_colors[idx % len(leaf_colors)],
                -1,
                cv2.LINE_AA,
            )


def _render_clip(
    out_path: Path,
    title: str,
    badge: str,
    signs: List[dict],
    duration_s: float = 6.0,
    cam_speed_mps: float = 18.0,
) -> dict:
    total_frames = int(round(duration_s * FPS))
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter: {out_path}")

    horizon_y = int(H * 0.44)
    key_ts: dict[str, list[float]] = {s["sign_type"]: [] for s in signs}

    for fi in range(total_frames):
        t = fi / float(FPS)
        cam_s = cam_speed_mps * t

        frame = np.zeros((H, W, 3), dtype=np.uint8)
        for y in range(horizon_y):
            a = y / max(1, horizon_y)
            frame[y, :] = (int(215 - 32 * a), int(192 - 20 * a), int(158 - 10 * a))
        ridge = np.array([
            [0, horizon_y], [220, horizon_y - 34], [520, horizon_y - 46],
            [860, horizon_y - 26], [1140, horizon_y - 40], [W, horizon_y - 12],
            [W, horizon_y + 8], [0, horizon_y + 8],
        ], dtype=np.int32)
        cv2.fillPoly(frame, [ridge], (138, 134, 128))
        frame[horizon_y:, :] = (76, 108, 90)

        left_e, right_e = [], []
        for d in np.linspace(3.0, 210.0, 36):
            lp, rp = _project(-5.2, float(d)), _project(5.2, float(d))
            if lp and rp:
                left_e.append((lp[0], lp[1]))
                right_e.append((rp[0], rp[1]))
        if len(left_e) >= 2:
            cv2.fillPoly(frame, [np.array(left_e + right_e[::-1], dtype=np.int32)], (76, 78, 82))
            cv2.polylines(frame, [np.array(left_e, dtype=np.int32)], False, (235, 235, 235), 3, cv2.LINE_AA)
            cv2.polylines(frame, [np.array(right_e, dtype=np.int32)], False, (235, 235, 235), 3, cv2.LINE_AA)

        dash0 = math.floor(cam_s / 8.0) * 8.0
        for sm in np.arange(dash0, cam_s + 200.0, 8.0):
            d1, d2 = sm - cam_s, sm + 3.2 - cam_s
            if d1 > 3.0 and d2 > 3.5:
                p1, p2 = _project(0.0, float(d1)), _project(0.0, float(d2))
                if p1 and p2:
                    cv2.line(frame, (p1[0], p1[1]), (p2[0], p2[1]), (220, 224, 228), max(2, int(p1[2] * 0.08)))

        for s in signs:
            d_s = float(s["pos_m"]) - cam_s
            if 4.0 < d_s < 180.0:
                sp = _project(float(s.get("lat_m", -5.8)), d_s)
                if sp:
                    _draw_sign(frame, s["sign_type"], sp[0], sp[1], sp[2], obstructed=bool(s.get("obstructed", False)))
                    if 16.0 <= d_s <= 42.0 and not key_ts[s["sign_type"]]:
                        key_ts[s["sign_type"]].append(round(t, 2))

        hood = np.array([[0, H], [0, H - 54], [W // 2, H - 70], [W, H - 54], [W, H]], dtype=np.int32)
        cv2.fillPoly(frame, [hood], (28, 32, 38))
        cv2.rectangle(frame, (0, 0), (W, 56), (15, 23, 42), -1)
        cv2.putText(frame, f"SYNTHETIC DEMONSTRATION DATA  |  {title}", (24, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.74, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, badge, (W - 310, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (80, 210, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, f"Sim Distance: {cam_s:5.1f} m  |  t = {t:4.2f} s  |  Frames: {fi+1}/{total_frames}", (24, H - 19), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (215, 225, 235), 2, cv2.LINE_AA)
        writer.write(frame)

    writer.release()
    return {"total_frames": total_frames, "duration_seconds": duration_s, "key_timestamps": key_ts}


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    inventory_segments = [
        {
            "segment_id": "MS_DEMO_A",
            "road_name": "Demo Highway Corridor A (All Signs Present)",
            "description": "Synthetic demonstration segment illustrating complete signage presence across sharp curve, narrow bridge, and speed-limit zones.",
            "start_lat": None,
            "start_lon": None,
            "end_lat": None,
            "end_lon": None,
            "road_category": "National Highway (Demo Template)",
            "known_hazards": ["sharp_curve", "narrow_bridge"],
            "expected_warning_signs": ["sharp_curve", "narrow_bridge"],
            "expected_regulatory_signs": ["speed_limit"],
            "expected_temporary_signs": [],
            "inventory_source": "DEMO_DATA_NOT_AUTHORITATIVE",
            "last_verification_date": "2026-12-26",
            "is_sample_data": True,
            "notes": "DEMO DATA – Illustrative sample information, not verified road-authority inventory.",
        },
        {
            "segment_id": "MS_DEMO_B",
            "road_name": "Demo Highway Corridor B (Potentially Missing Sign)",
            "description": "Synthetic demonstration segment where Narrow Bridge warning sign is expected but omitted from the video clip.",
            "start_lat": None,
            "start_lon": None,
            "end_lat": None,
            "end_lon": None,
            "road_category": "National Highway (Demo Template)",
            "known_hazards": ["sharp_curve", "narrow_bridge"],
            "expected_warning_signs": ["sharp_curve", "narrow_bridge"],
            "expected_regulatory_signs": ["speed_limit"],
            "expected_temporary_signs": [],
            "inventory_source": "DEMO_DATA_NOT_AUTHORITATIVE",
            "last_verification_date": "2026-12-26",
            "is_sample_data": True,
            "notes": "DEMO DATA – Illustrative sample information, not verified road-authority inventory.",
        },
        {
            "segment_id": "MS_DEMO_C",
            "road_name": "Demo Highway Corridor C (Partially Obstructed Sign)",
            "description": "Synthetic demonstration segment showing one clear sign and one partially foliage-obstructed warning sign.",
            "start_lat": None,
            "start_lon": None,
            "end_lat": None,
            "end_lon": None,
            "road_category": "State Highway (Demo Template)",
            "known_hazards": ["sharp_curve", "narrow_bridge"],
            "expected_warning_signs": ["sharp_curve", "narrow_bridge"],
            "expected_regulatory_signs": [],
            "expected_temporary_signs": [],
            "inventory_source": "DEMO_DATA_NOT_AUTHORITATIVE",
            "last_verification_date": "2026-12-26",
            "is_sample_data": True,
            "notes": "DEMO DATA – Illustrative sample information, not verified road-authority inventory.",
        },
        {
            "segment_id": "MS_DEMO_D",
            "road_name": "Demo Highway Corridor D (Insufficient Coverage)",
            "description": "Short partial clip demonstrating insufficient road-segment footage; unobserved signs must remain Uncertain.",
            "start_lat": None,
            "start_lon": None,
            "end_lat": None,
            "end_lon": None,
            "road_category": "National Highway (Demo Template)",
            "known_hazards": ["sharp_curve", "narrow_bridge"],
            "expected_warning_signs": ["sharp_curve", "narrow_bridge"],
            "expected_regulatory_signs": ["speed_limit"],
            "expected_temporary_signs": [],
            "inventory_source": "DEMO_DATA_NOT_AUTHORITATIVE",
            "last_verification_date": "2026-12-26",
            "is_sample_data": True,
            "notes": "DEMO DATA – Illustrative sample information, not verified road-authority inventory.",
        },
    ]

    inv_path = OUT_DIR / "missing_sign_demo_inventory.json"
    inv_path.write_text(
        json.dumps({"schema_version": "1.0", "is_sample_data": True, "segments": inventory_segments}, indent=2),
        encoding="utf-8",
    )

    clip_defs = [
        {
            "scenario_id": "SCENARIO_A_ALL_OBSERVED",
            "display_label": "Scenario A — All Expected Signs Present (Demo)",
            "segment_id": "MS_DEMO_A",
            "video_filename": "missing_sign_all_observed.mp4",
            "title": "Scenario A: All Expected Signs Visible",
            "badge": "SIMULATED | DEMO A",
            "duration_s": 6.0,
            "signs": [
                {"sign_type": "sharp_curve", "pos_m": 32.0, "lat_m": -5.8, "obstructed": False},
                {"sign_type": "narrow_bridge", "pos_m": 66.0, "lat_m": -5.8, "obstructed": False},
                {"sign_type": "speed_limit", "pos_m": 96.0, "lat_m": 5.8, "obstructed": False},
            ],
            "expected_demo_outcome": "All expected signs visually present across adequately covered footage.",
            "coverage_adequate": True,
        },
        {
            "scenario_id": "SCENARIO_B_POTENTIALLY_MISSING",
            "display_label": "Scenario B — Potentially Missing Narrow Bridge Sign (Demo)",
            "segment_id": "MS_DEMO_B",
            "video_filename": "missing_sign_potentially_missing.mp4",
            "title": "Scenario B: Narrow Bridge Sign Absent",
            "badge": "SIMULATED | DEMO B",
            "duration_s": 6.0,
            "signs": [
                {"sign_type": "sharp_curve", "pos_m": 34.0, "lat_m": -5.8, "obstructed": False},
                {"sign_type": "speed_limit", "pos_m": 92.0, "lat_m": 5.8, "obstructed": False},
            ],
            "expected_demo_outcome": "Narrow Bridge unobserved despite adequate coverage (Potentially Missing if inventory verified; Inventory Not Verified under sample data).",
            "coverage_adequate": True,
        },
        {
            "scenario_id": "SCENARIO_C_PARTIALLY_OBSTRUCTED",
            "display_label": "Scenario C — Partially Obstructed Sign (Demo)",
            "segment_id": "MS_DEMO_C",
            "video_filename": "missing_sign_partially_obstructed.mp4",
            "title": "Scenario C: Partially Obstructed Sign",
            "badge": "SIMULATED | DEMO C",
            "duration_s": 6.0,
            "signs": [
                {"sign_type": "sharp_curve", "pos_m": 36.0, "lat_m": -5.8, "obstructed": False},
                {"sign_type": "narrow_bridge", "pos_m": 74.0, "lat_m": -5.8, "obstructed": True},
            ],
            "expected_demo_outcome": "Sharp Curve clear; Narrow Bridge partially obstructed (Partially Observed / Needs Inspector Verification).",
            "coverage_adequate": True,
        },
        {
            "scenario_id": "SCENARIO_D_INSUFFICIENT_COVERAGE",
            "display_label": "Scenario D — Insufficient Video Coverage (Demo)",
            "segment_id": "MS_DEMO_D",
            "video_filename": "missing_sign_insufficient_coverage.mp4",
            "title": "Scenario D: Partial / Short Footage",
            "badge": "SIMULATED | DEMO D",
            "duration_s": 1.2,
            "signs": [],
            "expected_demo_outcome": "Uncertain – Insufficient Footage (do not flag unobserved signs as missing).",
            "coverage_adequate": False,
        },
    ]

    gt_scenarios = []
    for cd in clip_defs:
        out_mp4 = OUT_DIR / cd["video_filename"]
        meta = _render_clip(
            out_path=out_mp4,
            title=cd["title"],
            badge=cd["badge"],
            signs=cd["signs"],
            duration_s=cd["duration_s"],
        )
        seg = next(s for s in inventory_segments if s["segment_id"] == cd["segment_id"])
        expected_signs = seg["expected_warning_signs"] + seg["expected_regulatory_signs"] + seg["expected_temporary_signs"]
        gt_scenarios.append(
            {
                "scenario_id": cd["scenario_id"],
                "display_label": cd["display_label"],
                "segment_id": cd["segment_id"],
                "video_filename": cd["video_filename"],
                "video_path": str(out_mp4.as_posix()),
                "expected_sign_inventory": expected_signs,
                "signs_included_in_video": [s["sign_type"] for s in cd["signs"]],
                "sign_visibility_status": {
                    s["sign_type"]: ("partially_obstructed" if s["obstructed"] else "clear")
                    for s in cd["signs"]
                },
                "frame_timestamps_s": meta["key_timestamps"],
                "coverage_info": {
                    "duration_seconds": meta["duration_seconds"],
                    "total_frames": meta["total_frames"],
                    "coverage_adequate": cd["coverage_adequate"],
                },
                "expected_demo_outcome": cd["expected_demo_outcome"],
                "is_synthetic_demo": True,
            }
        )
        print(f"Generated {out_mp4} ({out_mp4.stat().st_size // 1024} KB) | frames={meta['total_frames']}")

    gt_path = OUT_DIR / "missing_sign_ground_truth.json"
    gt_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "data_classification": "SYNTHETIC DEMONSTRATION DATA (SEPARATE FROM MODEL PREDICTIONS)",
                "scenarios": gt_scenarios,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved {inv_path}")
    print(f"Saved {gt_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
