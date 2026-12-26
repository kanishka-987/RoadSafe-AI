"""Generate a comprehensive, organised library of SYNTHETIC road-inspection sample videos.

Creates 39 distinct, continuous, moving 1280x720 MP4 demonstration videos under
`data/sample/` across all RoadSafe AI categories, plus:
  - Preserves existing `data/sample/synthetic_road_demo.mp4` untouched.
  - Matching DEMO DATA CSV inventories in `data/sample/inventory/`.
  - Simulated ground-truth distance & risk metadata in `data/sample/metadata/`.
  - Thumbnails for every clip in `data/sample/thumbnails/`.
  - Machine-readable `data/sample/metadata/sample_video_manifest.json`.
  - Human-readable `data/sample/SAMPLE_VIDEO_CATALOG.md`.
  - OpenCV decode, metadata, and temporal-motion validation for every video.

All generated clips are clearly watermarked as SYNTHETIC DEMONSTRATION footage
and never claim to be real-world road inspections or real model accuracy proof.
"""

from __future__ import annotations

import csv
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np


SAMPLE_ROOT = Path("data/sample")
EXISTING_VIDEO = SAMPLE_ROOT / "synthetic_road_demo.mp4"
THUMB_DIR = SAMPLE_ROOT / "thumbnails"
META_DIR = SAMPLE_ROOT / "metadata"
INV_DIR = SAMPLE_ROOT / "inventory"

W, H = 1280, 720
FPS = 24.0
HORIZON = int(H * 0.44)


# ---------------------------------------------------------------------------
# Sign rendering helpers (IRC:67-inspired shapes, clear pictograms)
# ---------------------------------------------------------------------------


def _draw_pole(img: np.ndarray, cx: int, bottom_y: int, scale: float) -> None:
    pw = max(2, int(5 * scale))
    ph = max(12, int(135 * scale))
    y_end = min(H, bottom_y + ph)
    cv2.rectangle(img, (cx - pw, bottom_y), (cx + pw, y_end), (92, 96, 102), -1)


def _draw_triangle_warning(
    img: np.ndarray,
    cx: int,
    cy: int,
    scale: float,
    kind: str = "curve_right",
    fade: float = 0.0,
    contrast: float = 1.0,
) -> Tuple[int, int, int, int]:
    side = max(18, int(120 * scale))
    tri_h = int(side * 0.866)
    top = (cx, cy - tri_h // 2)
    left = (cx - side // 2, cy + tri_h // 2)
    right = (cx + side // 2, cy + tri_h // 2)
    _draw_pole(img, cx, cy + tri_h // 2, scale)

    bg = (242, 244, 245)
    red = (28, 28, 212)
    ink = (22, 22, 24)
    if fade > 0:
        bg = tuple(int(c * (1 - fade) + 195 * fade) for c in bg)
        red = tuple(int(c * (1 - fade) + 175 * fade) for c in red)
        ink = tuple(int(c * (1 - fade) + 145 * fade) for c in ink)
    if contrast < 1.0:
        bg = tuple(int(138 + (c - 138) * contrast) for c in bg)
        red = tuple(int(138 + (c - 138) * contrast) for c in red)
        ink = tuple(int(138 + (c - 138) * contrast) for c in ink)

    pts = np.array([top, left, right], dtype=np.int32)
    cv2.fillPoly(img, [pts], bg)
    cv2.polylines(img, [pts], True, red, max(2, int(9 * scale)), cv2.LINE_AA)

    lw = max(2, int(5 * scale))
    if kind in ("curve_right", "sharp_curve"):
        cv2.ellipse(img, (cx + int(side * 0.07), cy + int(tri_h * 0.14)), (max(3, int(side * 0.16)), max(4, int(side * 0.22))), 0, 180, 290, ink, lw)
    elif kind == "curve_left":
        cv2.ellipse(img, (cx - int(side * 0.07), cy + int(tri_h * 0.14)), (max(3, int(side * 0.16)), max(4, int(side * 0.22))), 0, 250, 360, ink, lw)
    elif kind == "pedestrian":
        r = max(2, int(5 * scale))
        cv2.circle(img, (cx, cy - int(tri_h * 0.06)), r, ink, -1)
        cv2.line(img, (cx, cy), (cx, cy + int(tri_h * 0.18)), ink, lw)
        cv2.line(img, (cx - int(side * 0.12), cy + int(tri_h * 0.30)), (cx + int(side * 0.12), cy + int(tri_h * 0.30)), ink, max(1, lw - 1))
    elif kind == "school":
        r = max(2, int(4 * scale))
        cv2.circle(img, (cx - int(side * 0.08), cy), r, ink, -1)
        cv2.circle(img, (cx + int(side * 0.09), cy + int(side * 0.03)), max(2, r - 1), ink, -1)
        cv2.line(img, (cx - int(side * 0.08), cy + r), (cx - int(side * 0.08), cy + int(tri_h * 0.24)), ink, max(1, lw - 1))
        cv2.line(img, (cx + int(side * 0.09), cy + r), (cx + int(side * 0.09), cy + int(tri_h * 0.24)), ink, max(1, lw - 1))
    elif kind == "narrow":
        cv2.line(img, (cx - int(side * 0.12), cy + int(tri_h * 0.25)), (cx - int(side * 0.05), cy - int(tri_h * 0.10)), ink, lw)
        cv2.line(img, (cx + int(side * 0.12), cy + int(tri_h * 0.25)), (cx + int(side * 0.05), cy - int(tri_h * 0.10)), ink, lw)
    elif kind == "crossroad":
        cv2.line(img, (cx, cy - int(tri_h * 0.12)), (cx, cy + int(tri_h * 0.26)), ink, lw)
        cv2.line(img, (cx - int(side * 0.15), cy + int(tri_h * 0.07)), (cx + int(side * 0.15), cy + int(tri_h * 0.07)), ink, lw)
    elif kind == "bump":
        cv2.ellipse(img, (cx, cy + int(tri_h * 0.22)), (max(4, int(side * 0.20)), max(3, int(tri_h * 0.15))), 0, 180, 360, ink, -1)
    elif kind == "steep":
        cv2.line(img, (cx - int(side * 0.18), cy - int(tri_h * 0.02)), (cx + int(side * 0.18), cy + int(tri_h * 0.22)), ink, lw)
    elif kind == "work":
        cv2.line(img, (cx - int(side * 0.12), cy + int(tri_h * 0.22)), (cx + int(side * 0.12), cy - int(tri_h * 0.04)), ink, lw)
        cv2.circle(img, (cx - int(side * 0.05), cy - int(tri_h * 0.06)), max(2, int(5 * scale)), ink, -1)
    return (left[0], top[1], right[0], left[1])


def _draw_circle_sign(
    img: np.ndarray,
    cx: int,
    cy: int,
    scale: float,
    kind: str = "speed_50",
    fade: float = 0.0,
) -> Tuple[int, int, int, int]:
    r = max(12, int(58 * scale))
    _draw_pole(img, cx, cy + r, scale)
    bg = (244, 244, 244)
    red = (26, 26, 212)
    ink = (22, 22, 22)
    if fade > 0:
        bg = tuple(int(c * (1 - fade) + 195 * fade) for c in bg)
        red = tuple(int(c * (1 - fade) + 175 * fade) for c in red)
        ink = tuple(int(c * (1 - fade) + 145 * fade) for c in ink)

    if kind == "no_entry":
        cv2.circle(img, (cx, cy), r, red, -1, cv2.LINE_AA)
        cv2.rectangle(img, (cx - int(r * 0.65), cy - max(2, int(r * 0.18))), (cx + int(r * 0.65), cy + max(2, int(r * 0.18))), bg, -1)
    elif kind == "no_overtaking":
        cv2.circle(img, (cx, cy), r, bg, -1, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), r, red, max(2, int(8 * scale)), cv2.LINE_AA)
        cv2.rectangle(img, (cx - int(r * 0.45), cy - int(r * 0.18)), (cx - int(r * 0.08), cy + int(r * 0.22)), ink, -1)
        cv2.rectangle(img, (cx + int(r * 0.08), cy - int(r * 0.18)), (cx + int(r * 0.45), cy + int(r * 0.22)), red, -1)
    else:
        lbl = kind.split("_")[-1] if "_" in kind else "50"
        cv2.circle(img, (cx, cy), r, bg, -1, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), r, red, max(2, int(8 * scale)), cv2.LINE_AA)
        fs = max(0.35, 1.35 * scale * (0.78 if len(lbl) >= 3 else 1.0))
        tw, th = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, fs, max(1, int(4 * scale)))[0]
        cv2.putText(img, lbl, (cx - tw // 2, cy + th // 2), cv2.FONT_HERSHEY_SIMPLEX, fs, ink, max(1, int(4 * scale)), cv2.LINE_AA)
    return (cx - r, cy - r, cx + r, cy + r)


def _draw_obstruction(
    img: np.ndarray,
    bbox: Tuple[int, int, int, int],
    mode: str,
    frame_idx: int,
) -> None:
    x1, y1, x2, y2 = bbox
    sw, sh = max(10, x2 - x1), max(10, y2 - y1)
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    sway = int(5 * math.sin(frame_idx * 0.18))
    if mode == "branches":
        # Swaying woody branch + sparse green leaf clusters across upper-right half
        cv2.line(img, (x2 + 80, y1 - 30), (cx - 8 + sway, cy + 12), (46, 62, 82), max(4, sw // 18))
        rng = np.random.default_rng(11)
        for ox in range(cx - 10, x2 + 60, max(10, sw // 6)):
            for oy in range(y1 - 8, cy + sh // 4, max(10, sh // 6)):
                cv2.ellipse(img, (ox + sway, oy), (max(6, sw // 7), max(4, sh // 10)), int(rng.integers(0, 180)), 0, 360, (24, int(rng.integers(95, 145)), 32), -1)
    elif mode == "dense_vegetation":
        rng = np.random.default_rng(21)
        for ox in range(x1 - 10, x2 + 45, max(8, sw // 7)):
            for oy in range(y1 - 10, y2 + 12, max(8, sh // 7)):
                cv2.ellipse(img, (ox + sway // 2, oy), (max(8, sw // 5), max(7, sh // 6)), int(rng.integers(0, 180)), 0, 360, (20, int(rng.integers(90, 150)), 28), -1)
    elif mode == "pole":
        # Thick utility pole crossing right through face
        px = cx - sw // 10
        cv2.rectangle(img, (px - max(6, sw // 9), max(0, y1 - 90)), (px + max(6, sw // 9), H), (75, 78, 84), -1)
    elif mode == "full_block":
        # Large roadside billboard completely obscuring sign from camera viewpoint
        cv2.rectangle(img, (x1 - 35, y1 - 25), (x2 + 55, y2 + 35), (65, 90, 120), -1)
        cv2.rectangle(img, (x1 - 35, y1 - 25), (x2 + 55, y2 + 35), (210, 215, 225), 3)
        cv2.putText(img, "BILLBOARD", (x1 - 20, cy + 8), cv2.FONT_HERSHEY_SIMPLEX, max(0.4, sw / 210.0), (235, 240, 245), 2, cv2.LINE_AA)


def _draw_passing_vehicle(img: np.ndarray, t: float) -> None:
    """Draw a moving truck/bus across the right lane temporarily blocking shoulder signs."""
    if 0.30 <= t <= 0.72:
        p = (t - 0.30) / 0.42
        vx = int(W * 0.48 + 380 * math.sin(p * math.pi * 0.9))
        vw = int(190 + 180 * math.sin(p * math.pi))
        vh = int(145 + 140 * math.sin(p * math.pi))
        vy = HORIZON + 45
        cv2.rectangle(img, (vx, vy - vh // 4), (vx + vw, vy + vh), (50, 62, 130), -1)
        cv2.rectangle(img, (vx + 8, vy - vh // 4 + 8), (vx + vw - 8, vy + vh // 2), (200, 205, 212), -1)
        cv2.circle(img, (vx + vw // 4, vy + vh), max(10, vw // 10), (28, 28, 30), -1)
        cv2.circle(img, (vx + 3 * vw // 4, vy + vh), max(10, vw // 10), (28, 28, 30), -1)


def _draw_base_road(
    frame_idx: int,
    total_frames: int,
    sky_bgr: Tuple[int, int, int] = (232, 202, 162),
    ground_bgr: Tuple[int, int, int] = (84, 128, 78),
    road_bgr: Tuple[int, int, int] = (72, 74, 78),
    curve_offset: float = 0.0,
    night: bool = False,
) -> np.ndarray:
    img = np.empty((H, W, 3), dtype=np.uint8)
    # Soft sky gradient
    for c in range(3):
        top_v = max(0, sky_bgr[c] - 28)
        col = np.linspace(top_v, sky_bgr[c], HORIZON, dtype=np.uint8)
        img[:HORIZON, :, c] = col[:, None]
    img[HORIZON:, :] = ground_bgr

    # Distant rolling hill band
    xs = np.arange(W)
    shift = (frame_idx * 1.4) % W
    hill_y = (HORIZON - 24 - 16 * np.sin((xs + shift) * 0.008)).astype(np.int32)
    hill_pts = np.vstack([np.column_stack([xs, hill_y]), [[W - 1, HORIZON], [0, HORIZON]]])
    hill_col = (42, 52, 46) if night else (80, 114, 92)
    cv2.fillPoly(img, [hill_pts], hill_col)

    # Road trapezoid with optional horizontal curve shift
    vp_x = int(W // 2 + curve_offset)
    road_pts = np.array([(vp_x - 76, HORIZON), (vp_x + 76, HORIZON), (W - 70, H), (70, H)], dtype=np.int32)
    cv2.fillPoly(img, [road_pts], road_bgr)

    # Shoulder lines
    line_col = (195, 198, 205) if not night else (140, 145, 152)
    cv2.line(img, (vp_x - 72, HORIZON), (92, H), line_col, 3, cv2.LINE_AA)
    cv2.line(img, (vp_x + 72, HORIZON), (W - 92, H), line_col, 3, cv2.LINE_AA)

    # Moving dashed centerline
    phase = (frame_idx * 0.085) % 1.0
    for d in range(9):
        p0 = (d + phase) / 9.0
        p1 = min(1.0, p0 + 0.062)
        y0 = int(HORIZON + (H - HORIZON) * (p0 ** 1.72))
        y1 = int(HORIZON + (H - HORIZON) * (p1 ** 1.72))
        x0 = int(vp_x + (W // 2 - vp_x) * p0)
        x1 = int(vp_x + (W // 2 - vp_x) * p1)
        if y1 > y0 + 2:
            cv2.line(img, (x0, y0), (x1, y1), (238, 238, 230) if not night else (180, 185, 170), max(2, int(2 + 7 * p0)))

    # Passing roadside trees / delineator posts for natural parallax
    for side in (-1, 1):
        for k in range(5):
            p = ((k / 5.0) + frame_idx * 0.032) % 1.0
            if p < 0.06:
                continue
            y = int(HORIZON + (H - HORIZON) * (p ** 1.6))
            x = int(vp_x + side * (115 + 560 * (p ** 1.15)))
            if 0 <= x < W:
                r = max(2, int(5 + 16 * p))
                cv2.rectangle(img, (x - max(1, r // 5), y - r), (x + max(1, r // 5), y + r // 2), (50, 44, 42) if night else (62, 54, 46), -1)
                cv2.circle(img, (x, y - r), r, (18, 42, 24) if night else (36, 98, 46), -1)

    if night:
        # Headlight beam cone overlay
        beam = np.zeros_like(img, dtype=np.uint8)
        pts_l = np.array([(W // 2 - 220, H), (vp_x - 120, HORIZON + 20), (vp_x + 120, HORIZON + 20), (W // 2 + 220, H)], dtype=np.int32)
        cv2.fillPoly(beam, [pts_l], (48, 52, 58))
        img = cv2.add(img, beam)
    return img


def _apply_weather_rain_haze(img: np.ndarray, frame_idx: int) -> np.ndarray:
    hazed = np.clip(img.astype(np.float32) * 0.62 + 88.0, 0, 255).astype(np.uint8)
    rng = np.random.default_rng(frame_idx + 1000)
    xs = rng.integers(0, W, size=90)
    ys = rng.integers(0, H, size=90)
    for x, y in zip(xs, ys):
        cv2.line(hazed, (int(x), int(y)), (int(x) - 6, int(y) + 22), (210, 220, 232), 1)
    return hazed


def _apply_glare(img: np.ndarray) -> np.ndarray:
    glow = np.zeros_like(img, dtype=np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    dist = np.sqrt((xx - W * 0.68) ** 2 + (yy - H * 0.25) ** 2)
    mask = np.clip(1.0 - dist / 460.0, 0.0, 1.0) ** 1.6
    glow[:, :, 0] = mask * 185
    glow[:, :, 1] = mask * 215
    glow[:, :, 2] = mask * 240
    return np.clip(img.astype(np.float32) * 0.9 + glow, 0, 255).astype(np.uint8)


def _stamp_header(img: np.ndarray, title: str, t_sec: float, extra_badge: str = "") -> None:
    cv2.rectangle(img, (0, 0), (W, 38), (11, 29, 54), -1)
    txt = f"SYNTHETIC DEMONSTRATION - NOT REAL ROAD FOOTAGE  |  {title}"
    cv2.putText(img, txt, (16, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
    right = f"{extra_badge}  t={t_sec:04.1f}s" if extra_badge else f"t={t_sec:04.1f}s"
    tw = cv2.getTextSize(right, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0][0]
    cv2.putText(img, right, (W - tw - 16, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (147, 197, 253), 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Video Specification & Writer
# ---------------------------------------------------------------------------


@dataclass
class VideoSpec:
    category: str
    subdir: str
    filename: str
    title: str
    duration_sec: float
    conditions: str
    supported_page: str
    renderer: Callable[[int, int], np.ndarray]
    inventory_file: Optional[str] = None
    metadata_file: Optional[str] = None
    limitations: str = "Procedural synthetic scene; validates workflow/heuristics, not real-world model accuracy."


def _sign_approach(
    frame: np.ndarray,
    t: float,
    draw_fn: Callable[[np.ndarray, int, int, float], Tuple[int, int, int, int]],
    side: int = 1,
    t_start: float = 0.0,
    t_end: float = 1.0,
    max_scale: float = 1.25,
    obs_mode: Optional[str] = None,
    frame_idx: int = 0,
    curve_offset: float = 0.0,
) -> Optional[Tuple[int, int, int, int]]:
    if not (t_start <= t <= t_end):
        return None
    p = (t - t_start) / max(1e-6, t_end - t_start)
    scale = 0.24 + (max_scale - 0.24) * (p ** 1.35)
    cx = int(W // 2 + curve_offset * (1 - p) + side * (110 + 380 * (p ** 1.22)))
    cy = int(HORIZON + 20 - 45 * p)
    bbox = draw_fn(frame, cx, cy, scale)
    if obs_mode:
        _draw_obstruction(frame, bbox, obs_mode, frame_idx)
    return bbox


def _build_specs() -> List[VideoSpec]:
    specs: List[VideoSpec] = []

    # --- A. Traffic Sign Detection (8 clips, 15s each) ---
    specs.append(VideoSpec(
        "Traffic Sign Detection", "traffic_sign_detection", "sign_detection_single_warning.mp4",
        "Single Clear Curve Warning Sign", 15.0, "Daylight, clear shoulder warning sign",
        "Traffic Sign Detection",
        lambda i, n: _draw_seq(i, n, "Single Curve Warning", lambda f, t, ii: _sign_approach(f, t, lambda im, x, y, s: _draw_triangle_warning(im, x, y, s, "curve_right"), side=1)),
    ))
    specs.append(VideoSpec(
        "Traffic Sign Detection", "traffic_sign_detection", "sign_detection_multiple_signs.mp4",
        "Multiple Different Traffic Signs", 15.0, "Daylight, curve, speed limit, and pedestrian signs",
        "Traffic Sign Detection",
        lambda i, n: _draw_seq(i, n, "Multiple Traffic Signs", lambda f, t, ii: (
            _sign_approach(f, t, lambda im, x, y, s: _draw_triangle_warning(im, x, y, s, "curve_right"), side=1, t_start=0.0, t_end=0.45),
            _sign_approach(f, t, lambda im, x, y, s: _draw_circle_sign(im, x, y, s, "speed_80"), side=-1, t_start=0.25, t_end=0.72),
            _sign_approach(f, t, lambda im, x, y, s: _draw_triangle_warning(im, x, y, s, "pedestrian"), side=1, t_start=0.55, t_end=1.0),
        )),
    ))
    specs.append(VideoSpec(
        "Traffic Sign Detection", "traffic_sign_detection", "sign_detection_speed_regulatory.mp4",
        "Speed-Limit & Regulatory Signs", 15.0, "Daylight, Speed 50, No Overtaking, No Entry",
        "Traffic Sign Detection",
        lambda i, n: _draw_seq(i, n, "Speed & Regulatory Signs", lambda f, t, ii: (
            _sign_approach(f, t, lambda im, x, y, s: _draw_circle_sign(im, x, y, s, "speed_50"), side=1, t_start=0.0, t_end=0.45),
            _sign_approach(f, t, lambda im, x, y, s: _draw_circle_sign(im, x, y, s, "no_overtaking"), side=-1, t_start=0.32, t_end=0.75),
            _sign_approach(f, t, lambda im, x, y, s: _draw_circle_sign(im, x, y, s, "no_entry"), side=1, t_start=0.62, t_end=1.0),
        )),
    ))
    specs.append(VideoSpec(
        "Traffic Sign Detection", "traffic_sign_detection", "sign_detection_pedestrian_school.mp4",
        "Pedestrian & School-Zone Signs", 15.0, "Daylight, urban crosswalk & school zone",
        "Traffic Sign Detection",
        lambda i, n: _draw_seq(i, n, "Pedestrian & School Zone", lambda f, t, ii: (
            _sign_approach(f, t, lambda im, x, y, s: _draw_triangle_warning(im, x, y, s, "pedestrian"), side=1, t_start=0.0, t_end=0.55),
            _sign_approach(f, t, lambda im, x, y, s: _draw_triangle_warning(im, x, y, s, "school"), side=-1, t_start=0.42, t_end=1.0),
        )),
    ))
    specs.append(VideoSpec(
        "Traffic Sign Detection", "traffic_sign_detection", "sign_detection_curve_narrow_intersection.mp4",
        "Curve, Narrow Road & Crossroad", 15.0, "Daylight, gentle road curve + 3 warning signs",
        "Traffic Sign Detection",
        lambda i, n: _draw_seq(i, n, "Geometry Warning Signs", lambda f, t, ii: (
            _sign_approach(f, t, lambda im, x, y, s: _draw_triangle_warning(im, x, y, s, "curve_left"), side=-1, t_start=0.0, t_end=0.40, curve_offset=-55),
            _sign_approach(f, t, lambda im, x, y, s: _draw_triangle_warning(im, x, y, s, "narrow"), side=1, t_start=0.35, t_end=0.72, curve_offset=-55),
            _sign_approach(f, t, lambda im, x, y, s: _draw_triangle_warning(im, x, y, s, "crossroad"), side=1, t_start=0.65, t_end=1.0, curve_offset=-55),
        ), curve_offset=-55),
    ))
    specs.append(VideoSpec(
        "Traffic Sign Detection", "traffic_sign_detection", "sign_detection_small_distant.mp4",
        "Small & Distant Traffic Signs", 15.0, "Daylight, distant small-scale signs (<1% frame area)",
        "Traffic Sign Detection",
        lambda i, n: _draw_seq(i, n, "Small Distant Signs", lambda f, t, ii: (
            _sign_approach(f, t, lambda im, x, y, s: _draw_circle_sign(im, x, y, s, "speed_100"), side=1, t_start=0.0, t_end=1.0, max_scale=0.50),
            _sign_approach(f, t, lambda im, x, y, s: _draw_triangle_warning(im, x, y, s, "bump"), side=-1, t_start=0.2, t_end=1.0, max_scale=0.44),
        )),
    ))
    specs.append(VideoSpec(
        "Traffic Sign Detection", "traffic_sign_detection", "sign_detection_partially_obscured.mp4",
        "Partially Obscured Sign Approach", 15.0, "Daylight, curve sign with swaying branches",
        "Traffic Sign Detection",
        lambda i, n: _draw_seq(i, n, "Partially Obscured Sign", lambda f, t, ii: _sign_approach(f, t, lambda im, x, y, s: _draw_triangle_warning(im, x, y, s, "curve_right"), side=1, obs_mode="branches", frame_idx=ii)),
    ))
    specs.append(VideoSpec(
        "Traffic Sign Detection", "traffic_sign_detection", "sign_detection_varied_positions.mp4",
        "Varied Positions & Distances", 15.0, "Daylight, left, right, and staggered distances",
        "Traffic Sign Detection",
        lambda i, n: _draw_seq(i, n, "Varied Positions", lambda f, t, ii: (
            _sign_approach(f, t, lambda im, x, y, s: _draw_circle_sign(im, x, y, s, "speed_30"), side=-1, t_start=0.0, t_end=0.5, max_scale=0.95),
            _sign_approach(f, t, lambda im, x, y, s: _draw_triangle_warning(im, x, y, s, "steep"), side=1, t_start=0.25, t_end=0.85, max_scale=1.15),
            _sign_approach(f, t, lambda im, x, y, s: _draw_triangle_warning(im, x, y, s, "work"), side=1, t_start=0.55, t_end=1.0, max_scale=0.72),
        )),
    ))

    # --- B. Sign Visibility & Condition (8 clips, 15s each) ---
    specs.append(VideoSpec(
        "Visibility & Condition", "visibility_condition", "visibility_clear_daylight.mp4",
        "Clear Sign in Bright Daylight", 15.0, "Clear bright daylight baseline",
        "Sign Visibility & Condition",
        lambda i, n: _draw_seq(i, n, "Clear Daylight Baseline", lambda f, t, ii: _sign_approach(f, t, lambda im, x, y, s: _draw_triangle_warning(im, x, y, s, "curve_right"), side=1)),
    ))
    specs.append(VideoSpec(
        "Visibility & Condition", "visibility_condition", "visibility_faded_sign.mp4",
        "Faded Sign Surface", 15.0, "Daylight, washed-out reduced saturation sign face",
        "Sign Visibility & Condition",
        lambda i, n: _draw_seq(i, n, "Faded Sign Condition", lambda f, t, ii: _sign_approach(f, t, lambda im, x, y, s: _draw_triangle_warning(im, x, y, s, "curve_right", fade=0.72), side=1)),
    ))
    specs.append(VideoSpec(
        "Visibility & Condition", "visibility_condition", "visibility_low_contrast.mp4",
        "Low-Contrast Sign Scene", 15.0, "Flat overcast lighting, low contrast",
        "Sign Visibility & Condition",
        lambda i, n: _draw_low_contrast(i, n, "Low-Contrast Condition"),
    ))
    specs.append(VideoSpec(
        "Visibility & Condition", "visibility_condition", "visibility_blurred_sign.mp4",
        "Motion-Blurred Sign Scene", 15.0, "Daylight with pronounced optical/motion blur",
        "Sign Visibility & Condition",
        lambda i, n: _draw_blurred(i, n, "Motion Blur Condition"),
    ))
    specs.append(VideoSpec(
        "Visibility & Condition", "visibility_condition", "visibility_low_light.mp4",
        "Low-Light Dusk Road Scene", 15.0, "Dim twilight exposure",
        "Sign Visibility & Condition",
        lambda i, n: _draw_brightness(i, n, "Low-Light Dusk", 0.36),
    ))
    specs.append(VideoSpec(
        "Visibility & Condition", "visibility_condition", "visibility_night_headlights.mp4",
        "Nighttime Headlights Scene", 15.0, "Night road with headlight illumination cone",
        "Sign Visibility & Condition",
        lambda i, n: _draw_seq(i, n, "Nighttime Headlights", lambda f, t, ii: _sign_approach(f, t, lambda im, x, y, s: _draw_circle_sign(im, x, y, s, "speed_50"), side=1), sky_bgr=(28, 22, 18), ground_bgr=(22, 26, 22), road_bgr=(28, 30, 34), night=True),
    ))
    specs.append(VideoSpec(
        "Visibility & Condition", "visibility_condition", "visibility_glare_overexposure.mp4",
        "Sun Glare / Overexposure", 15.0, "Strong specular glare washing out sign face",
        "Sign Visibility & Condition",
        lambda i, n: _draw_glare_seq(i, n, "Glare & Overexposure"),
    ))
    specs.append(VideoSpec(
        "Visibility & Condition", "visibility_condition", "visibility_weather_rain_haze.mp4",
        "Rain & Haze Weather Condition", 15.0, "Reduced atmospheric clarity with rain streaks",
        "Sign Visibility & Condition",
        lambda i, n: _draw_weather_seq(i, n, "Rain & Haze Weather"),
    ))

    # --- C. Obstruction Analysis (6 clips, 15s each) ---
    specs.append(VideoSpec(
        "Obstruction Analysis", "obstruction_analysis", "obstruction_tree_branches.mp4",
        "Tree Branches Partially Covering Sign", 15.0, "Daylight, swaying branches across upper-right sign",
        "Obstruction Analysis",
        lambda i, n: _draw_seq(i, n, "Tree Branch Obstruction", lambda f, t, ii: _sign_approach(f, t, lambda im, x, y, s: _draw_triangle_warning(im, x, y, s, "curve_right"), side=1, obs_mode="branches", frame_idx=ii)),
    ))
    specs.append(VideoSpec(
        "Obstruction Analysis", "obstruction_analysis", "obstruction_dense_vegetation.mp4",
        "Dense Vegetation Obstruction", 15.0, "Daylight, heavy foliage concealing majority of sign",
        "Obstruction Analysis",
        lambda i, n: _draw_seq(i, n, "Dense Vegetation", lambda f, t, ii: _sign_approach(f, t, lambda im, x, y, s: _draw_triangle_warning(im, x, y, s, "pedestrian"), side=1, obs_mode="dense_vegetation", frame_idx=ii)),
    ))
    specs.append(VideoSpec(
        "Obstruction Analysis", "obstruction_analysis", "obstruction_roadside_pole.mp4",
        "Roadside Pole Blocking Sign Face", 15.0, "Daylight, vertical utility pole crossing sign center",
        "Obstruction Analysis",
        lambda i, n: _draw_seq(i, n, "Pole Obstruction", lambda f, t, ii: _sign_approach(f, t, lambda im, x, y, s: _draw_circle_sign(im, x, y, s, "speed_80"), side=1, obs_mode="pole", frame_idx=ii)),
    ))
    specs.append(VideoSpec(
        "Obstruction Analysis", "obstruction_analysis", "obstruction_vehicle_blocking.mp4",
        "Passing Vehicle Temporarily Blocking View", 15.0, "Daylight, transient truck occluding shoulder sign",
        "Obstruction Analysis",
        lambda i, n: _draw_seq(i, n, "Transient Vehicle Block", lambda f, t, ii: (
            _sign_approach(f, t, lambda im, x, y, s: _draw_triangle_warning(im, x, y, s, "curve_right"), side=1),
            _draw_passing_vehicle(f, t),
        )),
    ))
    specs.append(VideoSpec(
        "Obstruction Analysis", "obstruction_analysis", "obstruction_completely_hidden.mp4",
        "Sign Hidden Behind Billboard", 15.0, "Daylight, sign face completely hidden from viewpoint",
        "Obstruction Analysis",
        lambda i, n: _draw_seq(i, n, "Completely Hidden Sign", lambda f, t, ii: _sign_approach(f, t, lambda im, x, y, s: _draw_triangle_warning(im, x, y, s, "narrow"), side=1, obs_mode="full_block", frame_idx=ii)),
    ))
    specs.append(VideoSpec(
        "Obstruction Analysis", "obstruction_analysis", "obstruction_clear_unobstructed.mp4",
        "Clear Unobstructed Control Sign", 15.0, "Daylight control baseline with zero obstruction",
        "Obstruction Analysis",
        lambda i, n: _draw_seq(i, n, "Clear Control Sign", lambda f, t, ii: _sign_approach(f, t, lambda im, x, y, s: _draw_triangle_warning(im, x, y, s, "curve_right"), side=1)),
    ))

    # --- D. Missing Sign Intelligence (6 clips + DEMO CSV inventories) ---
    specs.append(VideoSpec(
        "Missing Sign Assessment", "missing_sign", "missing_sign_curve_present.mp4",
        "Expected Curve Sign Observed", 15.0, "Daylight, curve warning sign clearly present",
        "Missing Sign Assessment",
        lambda i, n: _draw_seq(i, n, "DEMO-MS-01 Curve Present", lambda f, t, ii: _sign_approach(f, t, lambda im, x, y, s: _draw_triangle_warning(im, x, y, s, "curve_right"), side=1)),
        inventory_file="data/sample/inventory/demo_ms_01_curve_present.csv",
    ))
    specs.append(VideoSpec(
        "Missing Sign Assessment", "missing_sign", "missing_sign_pedestrian_present.mp4",
        "Expected Pedestrian Sign Observed", 15.0, "Daylight, pedestrian warning sign clearly present",
        "Missing Sign Assessment",
        lambda i, n: _draw_seq(i, n, "DEMO-MS-02 Pedestrian Present", lambda f, t, ii: _sign_approach(f, t, lambda im, x, y, s: _draw_triangle_warning(im, x, y, s, "pedestrian"), side=1)),
        inventory_file="data/sample/inventory/demo_ms_02_pedestrian_present.csv",
    ))
    specs.append(VideoSpec(
        "Missing Sign Assessment", "missing_sign", "missing_sign_expected_absent.mp4",
        "Expected Curve Sign Not Visible", 15.0, "Complete road curve footage with expected sign absent",
        "Missing Sign Assessment",
        lambda i, n: _draw_seq(i, n, "DEMO-MS-03 Expected Sign Absent", lambda f, t, ii: None, curve_offset=65),
        inventory_file="data/sample/inventory/demo_ms_03_expected_absent.csv",
    ))
    specs.append(VideoSpec(
        "Missing Sign Assessment", "missing_sign", "missing_sign_partial_observed.mp4",
        "Multiple Expected, Partial Observed", 15.0, "Speed limit present; expected sharp curve absent",
        "Missing Sign Assessment",
        lambda i, n: _draw_seq(i, n, "DEMO-MS-04 Partial Observed", lambda f, t, ii: _sign_approach(f, t, lambda im, x, y, s: _draw_circle_sign(im, x, y, s, "speed_50"), side=1), curve_offset=50),
        inventory_file="data/sample/inventory/demo_ms_04_partial_observed.csv",
    ))
    specs.append(VideoSpec(
        "Missing Sign Assessment", "missing_sign", "missing_sign_incomplete_coverage.mp4",
        "Incomplete Short Coverage Clip", 5.0, "Intentionally brief 5s clip demonstrating insufficient coverage",
        "Missing Sign Assessment",
        lambda i, n: _draw_seq(i, n, "DEMO-MS-05 Incomplete Coverage", lambda f, t, ii: None),
        inventory_file="data/sample/inventory/demo_ms_05_incomplete_coverage.csv",
    ))
    specs.append(VideoSpec(
        "Missing Sign Assessment", "missing_sign", "missing_sign_obscured_sign.mp4",
        "Obscured Sign (Do Not Misclassify Missing)", 15.0, "Expected sign heavily obscured by foliage",
        "Missing Sign Assessment",
        lambda i, n: _draw_seq(i, n, "DEMO-MS-06 Obscured Sign", lambda f, t, ii: _sign_approach(f, t, lambda im, x, y, s: _draw_triangle_warning(im, x, y, s, "curve_right"), side=1, obs_mode="dense_vegetation", frame_idx=ii)),
        inventory_file="data/sample/inventory/demo_ms_06_obscured_sign.csv",
    ))

    # --- E. Warning-Distance Assessment (5 clips + simulated GT JSON) ---
    specs.append(VideoSpec(
        "Warning Distance", "warning_distance", "warning_distance_simulated_adequate.mp4",
        "Warning Sign Well Before Hazard (160m GT)", 15.0, "Simulated advance placement before curve",
        "Warning Distance Assessment",
        lambda i, n: _draw_distance_seq(i, n, "DEMO-WD-01 (SIMULATED 160m)", "160m before hazard", 0.05, 0.45),
        metadata_file="data/sample/metadata/warning_distance_simulated_gt.json",
    ))
    specs.append(VideoSpec(
        "Warning Distance", "warning_distance", "warning_distance_simulated_near.mp4",
        "Warning Sign Close to Hazard (45m GT)", 15.0, "Simulated short advance placement near curve",
        "Warning Distance Assessment",
        lambda i, n: _draw_distance_seq(i, n, "DEMO-WD-02 (SIMULATED 45m)", "45m before hazard", 0.48, 0.85),
        metadata_file="data/sample/metadata/warning_distance_simulated_gt.json",
    ))
    specs.append(VideoSpec(
        "Warning Distance", "warning_distance", "warning_distance_distinguishable_pos.mp4",
        "Clear Sign Position Reference (120m GT)", 15.0, "Clearly positioned warning sign with reference marker",
        "Warning Distance Assessment",
        lambda i, n: _draw_distance_seq(i, n, "DEMO-WD-03 (SIMULATED 120m)", "120m reference marker", 0.15, 0.55),
        metadata_file="data/sample/metadata/warning_distance_simulated_gt.json",
    ))
    specs.append(VideoSpec(
        "Warning Distance", "warning_distance", "warning_distance_multi_signs_curve.mp4",
        "Multiple Signs Approaching Curve (90m GT)", 15.0, "Speed limit + curve sign approaching sharp bend",
        "Warning Distance Assessment",
        lambda i, n: _draw_seq(i, n, "DEMO-WD-04 (SIMULATED 90m)", lambda f, t, ii: (
            _sign_approach(f, t, lambda im, x, y, s: _draw_circle_sign(im, x, y, s, "speed_80"), side=1, t_start=0.0, t_end=0.45, curve_offset=65),
            _sign_approach(f, t, lambda im, x, y, s: _draw_triangle_warning(im, x, y, s, "curve_right"), side=1, t_start=0.35, t_end=0.80, curve_offset=65),
        ), curve_offset=65),
        metadata_file="data/sample/metadata/warning_distance_simulated_gt.json",
    ))
    specs.append(VideoSpec(
        "Warning Distance", "warning_distance", "warning_distance_hazard_marker.mp4",
        "Annotated Hazard Reference (75m GT)", 15.0, "Simulated curve hazard marker overlay (non-metric px)",
        "Warning Distance Assessment",
        lambda i, n: _draw_distance_seq(i, n, "DEMO-WD-05 (SIMULATED 75m)", "Hazard Zone (GT: 75m)", 0.25, 0.72),
        metadata_file="data/sample/metadata/warning_distance_simulated_gt.json",
    ))

    # --- F. Risk Assessment (3 clips + scenario metadata) ---
    specs.append(VideoSpec(
        "Risk Assessment", "risk_assessment", "risk_assessment_low_priority.mp4",
        "Low Priority Scenario", 15.0, "Clear signs, good visibility, unobstructed road",
        "Risk Assessment",
        lambda i, n: _draw_seq(i, n, "Low Priority Reference", lambda f, t, ii: (
            _sign_approach(f, t, lambda im, x, y, s: _draw_circle_sign(im, x, y, s, "speed_80"), side=1, t_start=0.0, t_end=0.55),
            _sign_approach(f, t, lambda im, x, y, s: _draw_triangle_warning(im, x, y, s, "curve_right"), side=1, t_start=0.45, t_end=1.0),
        )),
        metadata_file="data/sample/metadata/risk_assessment_scenarios.json",
    ))
    specs.append(VideoSpec(
        "Risk Assessment", "risk_assessment", "risk_assessment_medium_priority.mp4",
        "Medium Priority Scenario", 15.0, "Faded sign under moderate low-contrast conditions",
        "Risk Assessment",
        lambda i, n: _draw_seq(i, n, "Medium Priority Reference", lambda f, t, ii: (
            _sign_approach(f, t, lambda im, x, y, s: _draw_triangle_warning(im, x, y, s, "curve_right", fade=0.65), side=1, t_start=0.0, t_end=0.65),
            _sign_approach(f, t, lambda im, x, y, s: _draw_circle_sign(im, x, y, s, "speed_50", fade=0.55), side=-1, t_start=0.4, t_end=1.0),
        )),
        metadata_file="data/sample/metadata/risk_assessment_scenarios.json",
    ))
    specs.append(VideoSpec(
        "Risk Assessment", "risk_assessment", "risk_assessment_high_priority.mp4",
        "High Priority Multi-Deficiency Scenario", 15.0, "Densely obstructed sign + low-light bend + missing curve sign",
        "Risk Assessment",
        lambda i, n: _draw_brightness(i, n, "High Priority Reference", 0.58, obs_mode="dense_vegetation"),
        metadata_file="data/sample/metadata/risk_assessment_scenarios.json",
    ))

    # --- G. Comprehensive New Road Inspection Videos (3 longer 24–28s clips) ---
    specs.append(VideoSpec(
        "Complete Road Inspection", "comprehensive_inspection", "comprehensive_daytime_highway.mp4",
        "Daytime Highway Inspection (Full Journey)", 26.0, "Multi-segment highway: speed limits, curves, pedestrian, foliage",
        "New Inspection",
        _render_comprehensive_highway,
        inventory_file="data/sample/inventory/demo_comprehensive_highway.csv",
    ))
    specs.append(VideoSpec(
        "Complete Road Inspection", "comprehensive_inspection", "comprehensive_low_visibility.mp4",
        "Challenging Visibility Inspection (Full Journey)", 24.0, "Daylight -> dusk -> glare -> rain/haze -> blur transitions",
        "New Inspection",
        _render_comprehensive_visibility,
    ))
    specs.append(VideoSpec(
        "Complete Road Inspection", "comprehensive_inspection", "comprehensive_complex_road.mp4",
        "Complex Road Safety Inspection (Full Journey)", 28.0, "Curves, narrow bridge, crossroad, pedestrian, obstruction & absent sign",
        "New Inspection",
        _render_comprehensive_complex,
        inventory_file="data/sample/inventory/demo_comprehensive_complex.csv",
    ))
    return specs


def _draw_seq(
    i: int,
    n: int,
    title: str,
    draw_overlay: Callable[[np.ndarray, float, int], object],
    sky_bgr: Tuple[int, int, int] = (232, 202, 162),
    ground_bgr: Tuple[int, int, int] = (84, 128, 78),
    road_bgr: Tuple[int, int, int] = (72, 74, 78),
    curve_offset: float = 0.0,
    night: bool = False,
) -> np.ndarray:
    t = i / float(max(1, n - 1))
    img = _draw_base_road(i, n, sky_bgr, ground_bgr, road_bgr, curve_offset, night)
    draw_overlay(img, t, i)
    _stamp_header(img, title, i / FPS)
    return img


def _draw_low_contrast(i: int, n: int, title: str) -> np.ndarray:
    img = _draw_seq(i, n, title, lambda f, t, ii: _sign_approach(f, t, lambda im, x, y, s: _draw_triangle_warning(im, x, y, s, "curve_right", contrast=0.45), side=1), sky_bgr=(170, 174, 178), ground_bgr=(126, 134, 128), road_bgr=(118, 120, 122))
    out = np.clip((img.astype(np.float32) - 135.0) * 0.48 + 140.0, 0, 255).astype(np.uint8)
    _stamp_header(out, title, i / FPS)
    return out


def _draw_blurred(i: int, n: int, title: str) -> np.ndarray:
    img = _draw_base_road(i, n)
    _sign_approach(img, i / float(max(1, n - 1)), lambda im, x, y, s: _draw_triangle_warning(im, x, y, s, "curve_right"), side=1)
    img = cv2.GaussianBlur(img, (19, 19), 6.0)
    _stamp_header(img, title, i / FPS)
    return img


def _draw_brightness(i: int, n: int, title: str, factor: float, obs_mode: Optional[str] = None) -> np.ndarray:
    img = _draw_base_road(i, n)
    _sign_approach(img, i / float(max(1, n - 1)), lambda im, x, y, s: _draw_triangle_warning(im, x, y, s, "curve_right"), side=1, obs_mode=obs_mode, frame_idx=i)
    img = np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)
    _stamp_header(img, title, i / FPS)
    return img


def _draw_glare_seq(i: int, n: int, title: str) -> np.ndarray:
    img = _draw_base_road(i, n)
    _sign_approach(img, i / float(max(1, n - 1)), lambda im, x, y, s: _draw_circle_sign(im, x, y, s, "speed_50"), side=1)
    img = _apply_glare(img)
    _stamp_header(img, title, i / FPS)
    return img


def _draw_weather_seq(i: int, n: int, title: str) -> np.ndarray:
    img = _draw_base_road(i, n, sky_bgr=(162, 168, 175), ground_bgr=(72, 92, 74), road_bgr=(62, 66, 70))
    _sign_approach(img, i / float(max(1, n - 1)), lambda im, x, y, s: _draw_triangle_warning(im, x, y, s, "pedestrian"), side=1)
    img = _apply_weather_rain_haze(img, i)
    _stamp_header(img, title, i / FPS)
    return img


def _draw_distance_seq(i: int, n: int, title: str, badge: str, t_start: float, t_end: float) -> np.ndarray:
    t = i / float(max(1, n - 1))
    curve = 95.0 * max(0.0, (t - 0.55) / 0.45)
    img = _draw_base_road(i, n, curve_offset=curve)
    _sign_approach(img, t, lambda im, x, y, s: _draw_triangle_warning(im, x, y, s, "curve_right"), side=1, t_start=t_start, t_end=t_end, curve_offset=curve)
    if t > 0.68:
        cv2.putText(img, "SIMULATED HAZARD ZONE", (W // 2 - 140, HORIZON + 85), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (40, 120, 255), 2, cv2.LINE_AA)
    _stamp_header(img, title, i / FPS, extra_badge=badge)
    return img


def _render_comprehensive_highway(i: int, n: int) -> np.ndarray:
    t = i / float(max(1, n - 1))
    img = _draw_base_road(i, n, curve_offset=45 * math.sin(t * math.pi * 2))
    seg = "SEG-HWY-A" if t < 0.34 else ("SEG-HWY-B" if t < 0.68 else "SEG-HWY-C")
    _sign_approach(img, t, lambda im, x, y, s: _draw_circle_sign(im, x, y, s, "speed_80"), side=1, t_start=0.0, t_end=0.28)
    _sign_approach(img, t, lambda im, x, y, s: _draw_triangle_warning(im, x, y, s, "curve_right"), side=1, t_start=0.24, t_end=0.52, obs_mode="branches", frame_idx=i)
    _sign_approach(img, t, lambda im, x, y, s: _draw_circle_sign(im, x, y, s, "speed_50"), side=-1, t_start=0.45, t_end=0.72)
    _sign_approach(img, t, lambda im, x, y, s: _draw_triangle_warning(im, x, y, s, "pedestrian"), side=1, t_start=0.68, t_end=0.98)
    _stamp_header(img, f"Daytime Highway Inspection ({seg})", i / FPS)
    return img


def _render_comprehensive_visibility(i: int, n: int) -> np.ndarray:
    t = i / float(max(1, n - 1))
    if t < 0.25:
        img = _draw_base_road(i, n)
        _sign_approach(img, t, lambda im, x, y, s: _draw_circle_sign(im, x, y, s, "speed_80"), side=1, t_start=0.0, t_end=0.25)
        lbl = "Clear Daylight"
    elif t < 0.50:
        img = _draw_base_road(i, n)
        _sign_approach(img, t, lambda im, x, y, s: _draw_triangle_warning(im, x, y, s, "curve_right", contrast=0.48), side=1, t_start=0.25, t_end=0.50)
        img = np.clip((img.astype(np.float32) - 135) * 0.48 + 140, 0, 255).astype(np.uint8)
        lbl = "Low Contrast"
    elif t < 0.75:
        img = _draw_base_road(i, n)
        _sign_approach(img, t, lambda im, x, y, s: _draw_circle_sign(im, x, y, s, "speed_50"), side=1, t_start=0.50, t_end=0.75)
        img = _apply_glare(img)
        lbl = "Glare / Overexposure"
    else:
        img = _draw_base_road(i, n, sky_bgr=(40, 32, 26), ground_bgr=(28, 34, 28), road_bgr=(34, 36, 40), night=True)
        _sign_approach(img, t, lambda im, x, y, s: _draw_triangle_warning(im, x, y, s, "pedestrian"), side=1, t_start=0.75, t_end=1.0)
        img = _apply_weather_rain_haze(img, i)
        lbl = "Dusk Rain & Haze"
    _stamp_header(img, f"Challenging Visibility: {lbl}", i / FPS)
    return img


def _render_comprehensive_complex(i: int, n: int) -> np.ndarray:
    t = i / float(max(1, n - 1))
    curve = 70 * math.sin(t * math.pi * 2.5)
    img = _draw_base_road(i, n, curve_offset=curve)
    seg = "SEG-CPX-1" if t < 0.35 else ("SEG-CPX-2" if t < 0.70 else "SEG-CPX-3")
    _sign_approach(img, t, lambda im, x, y, s: _draw_triangle_warning(im, x, y, s, "narrow"), side=1, t_start=0.0, t_end=0.26, curve_offset=curve)
    _sign_approach(img, t, lambda im, x, y, s: _draw_triangle_warning(im, x, y, s, "crossroad"), side=-1, t_start=0.22, t_end=0.46, curve_offset=curve)
    _sign_approach(img, t, lambda im, x, y, s: _draw_triangle_warning(im, x, y, s, "curve_right"), side=1, t_start=0.42, t_end=0.66, obs_mode="dense_vegetation", frame_idx=i, curve_offset=curve)
    _sign_approach(img, t, lambda im, x, y, s: _draw_triangle_warning(im, x, y, s, "pedestrian"), side=1, t_start=0.72, t_end=0.98, curve_offset=curve)
    _stamp_header(img, f"Complex Road Inspection ({seg})", i / FPS)
    return img


# ---------------------------------------------------------------------------
# Inventories & Metadata
# ---------------------------------------------------------------------------


def _write_demo_inventories() -> List[str]:
    INV_DIR.mkdir(parents=True, exist_ok=True)
    header = [
        "segment_id", "road_name", "description", "road_category",
        "known_hazards", "expected_warning_signs", "expected_regulatory_signs",
        "expected_temporary_signs", "inventory_source", "last_verification_date", "is_sample_data", "notes",
    ]
    files: Dict[str, List[object]] = {
        "demo_ms_01_curve_present.csv": ["DEMO-MS-01", "Synthetic Curve Test Rd", "DEMO DATA - Curve present", "Highway (Demo)", "sharp_curve", "sharp_curve", "", "", "DEMO_DATA_SYNTHETIC", "2026-12-01", "true", "Expected curve sign is visibly present."],
        "demo_ms_02_pedestrian_present.csv": ["DEMO-MS-02", "Synthetic Crosswalk Rd", "DEMO DATA - Pedestrian present", "Urban (Demo)", "pedestrian_crossing", "pedestrian_crossing", "", "", "DEMO_DATA_SYNTHETIC", "2026-12-01", "true", "Expected pedestrian sign is visibly present."],
        "demo_ms_03_expected_absent.csv": ["DEMO-MS-03", "Synthetic Bend Rd", "DEMO DATA - Expected absent", "Highway (Demo)", "sharp_curve", "sharp_curve", "", "", "DEMO_DATA_SYNTHETIC", "2026-12-01", "true", "Expected sharp_curve sign is absent from footage."],
        "demo_ms_04_partial_observed.csv": ["DEMO-MS-04", "Synthetic Dual Sign Rd", "DEMO DATA - Partial observed", "Highway (Demo)", "sharp_curve", "sharp_curve", "speed_limit", "", "DEMO_DATA_SYNTHETIC", "2026-12-01", "true", "Speed limit observed; curve sign absent."],
        "demo_ms_05_incomplete_coverage.csv": ["DEMO-MS-05", "Synthetic Short Clip Rd", "DEMO DATA - Incomplete footage", "Highway (Demo)", "narrow_bridge", "narrow_bridge", "", "", "DEMO_DATA_SYNTHETIC", "2026-12-01", "true", "Only 5s coverage; should report insufficient footage."],
        "demo_ms_06_obscured_sign.csv": ["DEMO-MS-06", "Synthetic Foliage Rd", "DEMO DATA - Obscured sign", "Highway (Demo)", "sharp_curve", "sharp_curve", "", "", "DEMO_DATA_SYNTHETIC", "2026-12-01", "true", "Sign is obscured by foliage; requires verification."],
        "demo_comprehensive_highway.csv": ["SEG-HWY-A", "Synthetic Highway Corridor", "DEMO DATA - Full highway", "National Highway (Demo)", "sharp_curve;pedestrian_crossing", "sharp_curve;pedestrian_crossing", "speed_limit", "", "DEMO_DATA_SYNTHETIC", "2026-12-01", "true", "Comprehensive daytime highway demo."],
        "demo_comprehensive_complex.csv": ["SEG-CPX-1", "Synthetic Complex Corridor", "DEMO DATA - Complex road", "State Highway (Demo)", "road_narrows;crossroad;sharp_curve;pedestrian_crossing", "road_narrows;crossroad;sharp_curve;pedestrian_crossing", "speed_limit", "", "DEMO_DATA_SYNTHETIC", "2026-12-01", "true", "Complex multi-segment demo (speed_limit absent)."],
    }
    written: List[str] = []
    for fname, row in files.items():
        p = INV_DIR / fname
        with open(p, "w", newline="", encoding="utf-8") as fh:
            wr = csv.writer(fh)
            wr.writerow(header)
            wr.writerow(row)
        written.append(str(p).replace("\\", "/"))
    return written


def _write_domain_metadata() -> List[str]:
    META_DIR.mkdir(parents=True, exist_ok=True)
    wd_meta = {
        "disclaimer": "All distances below are SIMULATED GROUND TRUTH values for demonstration only — NOT real camera-measured distances or official regulatory standards.",
        "scenarios": [
            {"scenario_id": "DEMO-WD-01", "segment_id": "WD-SEG-01", "sign_id": "SIGN_CURVE_01", "hazard_id": "HAZ_CURVE_01", "simulated_distance_m": 160.0, "measurement_source": "SIMULATED GROUND TRUTH", "units": "m", "video": "warning_distance_simulated_adequate.mp4"},
            {"scenario_id": "DEMO-WD-02", "segment_id": "WD-SEG-02", "sign_id": "SIGN_CURVE_02", "hazard_id": "HAZ_CURVE_02", "simulated_distance_m": 45.0, "measurement_source": "SIMULATED GROUND TRUTH", "units": "m", "video": "warning_distance_simulated_near.mp4"},
            {"scenario_id": "DEMO-WD-03", "segment_id": "WD-SEG-03", "sign_id": "SIGN_CURVE_03", "hazard_id": "HAZ_CURVE_03", "simulated_distance_m": 120.0, "measurement_source": "SIMULATED GROUND TRUTH", "units": "m", "video": "warning_distance_distinguishable_pos.mp4"},
            {"scenario_id": "DEMO-WD-04", "segment_id": "WD-SEG-04", "sign_id": "SIGN_CURVE_04", "hazard_id": "HAZ_CURVE_04", "simulated_distance_m": 90.0, "measurement_source": "SIMULATED GROUND TRUTH", "units": "m", "video": "warning_distance_multi_signs_curve.mp4"},
            {"scenario_id": "DEMO-WD-05", "segment_id": "WD-SEG-05", "sign_id": "SIGN_CURVE_05", "hazard_id": "HAZ_CURVE_05", "simulated_distance_m": 75.0, "measurement_source": "SIMULATED GROUND TRUTH", "units": "m", "video": "warning_distance_hazard_marker.mp4"},
        ],
    }
    rk_meta = {
        "disclaimer": "Illustrative synthetic demonstration scenarios only. Priorities are computed by the real Risk Assessment engine when findings exist — never hard-coded into live inference.",
        "scenarios": [
            {"scenario_id": "DEMO-RK-LOW", "intended_tier": "Low inspection priority", "video": "risk_assessment_low_priority.mp4", "notes": "Clear daytime unobstructed speed & curve signs."},
            {"scenario_id": "DEMO-RK-MED", "intended_tier": "Medium inspection priority", "video": "risk_assessment_medium_priority.mp4", "notes": "Faded sign surface under moderate contrast."},
            {"scenario_id": "DEMO-RK-HIGH", "intended_tier": "High inspection priority", "video": "risk_assessment_high_priority.mp4", "notes": "Densely obstructed sign in low-light bend."},
        ],
    }
    wd_p = META_DIR / "warning_distance_simulated_gt.json"
    rk_p = META_DIR / "risk_assessment_scenarios.json"
    wd_p.write_text(json.dumps(wd_meta, indent=2), encoding="utf-8")
    rk_p.write_text(json.dumps(rk_meta, indent=2), encoding="utf-8")
    return [str(wd_p).replace("\\", "/"), str(rk_p).replace("\\", "/")]


def _validate_and_thumbnail(video_path: Path, thumb_path: Path) -> Dict[str, object]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"valid": False, "error": "Failed to open video with OpenCV"}
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    ok0, f0 = cap.read()
    mid_idx = max(0, total // 2)
    cap.set(cv2.CAP_PROP_POS_FRAMES, mid_idx)
    ok_mid, f_mid = cap.read()
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, total - 1))
    ok_last, f_last = cap.read()
    cap.release()

    if not (ok0 and ok_mid and ok_last) or f0 is None or f_mid is None:
        return {"valid": False, "error": "Failed to decode key frames"}

    delta = float(np.mean(np.abs(f_mid.astype(np.float32) - f0.astype(np.float32))))
    thumb_path.parent.mkdir(parents=True, exist_ok=True)
    thumb = cv2.resize(f_mid, (426, 240))
    cv2.imwrite(str(thumb_path), thumb)

    return {
        "valid": bool(total > 0 and fps > 0 and vw > 0 and vh > 0 and delta > 0.5),
        "frames": total,
        "fps": round(fps, 2),
        "resolution": f"{vw}x{vh}",
        "duration_sec": round(total / max(fps, 1e-6), 2),
        "scene_change_delta": round(delta, 2),
        "size_mb": round(video_path.stat().st_size / (1024 * 1024), 2),
        "thumbnail": str(thumb_path).replace("\\", "/"),
    }


def main() -> int:
    t0 = time.perf_counter()
    for folder in (
        "existing", "traffic_sign_detection", "visibility_condition",
        "obstruction_analysis", "missing_sign", "warning_distance",
        "risk_assessment", "comprehensive_inspection", "inventory",
        "metadata", "thumbnails",
    ):
        (SAMPLE_ROOT / folder).mkdir(parents=True, exist_ok=True)

    inv_files = _write_demo_inventories()
    meta_files = _write_domain_metadata()

    manifest_entries: List[Dict[str, object]] = []

    # Document preserved original sample video untouched
    if EXISTING_VIDEO.is_file():
        ex_val = _validate_and_thumbnail(EXISTING_VIDEO, THUMB_DIR / "existing_synthetic_road_demo.png")
        manifest_entries.append({
            "filename": EXISTING_VIDEO.name,
            "path": str(EXISTING_VIDEO).replace("\\", "/"),
            "category": "Existing Sample",
            "title": "Original Synthetic Road Demo (Preserved)",
            "conditions": "3 approach scenes: clear warning, foliage obstruction, low-light speed sign",
            "supported_page": "New Inspection",
            "is_synthetic": True,
            "preserved_original": True,
            "inventory_file": None,
            "metadata_file": None,
            "limitations": "Preserved original clip (960x540, 20 FPS, 12s). Synthetic workflow test only.",
            **ex_val,
        })

    specs = _build_specs()
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    for idx, sp in enumerate(specs, start=1):
        out_path = SAMPLE_ROOT / sp.subdir / sp.filename
        total_frames = max(24, int(round(sp.duration_sec * FPS)))
        writer = cv2.VideoWriter(str(out_path), fourcc, FPS, (W, H))
        if not writer.isOpened():
            raise RuntimeError(f"Could not open VideoWriter for {out_path}")
        for f_idx in range(total_frames):
            frame = sp.renderer(f_idx, total_frames)
            writer.write(frame)
        writer.release()

        thumb_path = THUMB_DIR / f"{out_path.stem}.png"
        val = _validate_and_thumbnail(out_path, thumb_path)
        entry = {
            "filename": sp.filename,
            "path": str(out_path).replace("\\", "/"),
            "category": sp.category,
            "title": sp.title,
            "conditions": sp.conditions,
            "supported_page": sp.supported_page,
            "is_synthetic": True,
            "preserved_original": False,
            "inventory_file": sp.inventory_file,
            "metadata_file": sp.metadata_file,
            "limitations": sp.limitations,
            **val,
        }
        manifest_entries.append(entry)
        tag = "OK" if val.get("valid") else "FAIL"
        print(f"[{idx:02d}/{len(specs)}] {tag} {sp.subdir}/{sp.filename} ({val.get('duration_sec')}s, {val.get('size_mb')} MB, delta={val.get('scene_change_delta')})")

    manifest = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "note": "All generated videos are SYNTHETIC demonstrations clearly watermarked as NOT REAL ROAD FOOTAGE.",
        "total_videos": len(manifest_entries),
        "new_videos_generated": sum(1 for e in manifest_entries if not e.get("preserved_original")),
        "passed_validation": sum(1 for e in manifest_entries if e.get("valid")),
        "failed_validation": sum(1 for e in manifest_entries if not e.get("valid")),
        "inventory_files": inv_files,
        "metadata_files": meta_files,
        "videos": manifest_entries,
    }
    manifest_path = META_DIR / "sample_video_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Build human-readable Markdown catalog
    md_lines = [
        "# RoadSafe AI — Sample Road Inspection Video Catalog",
        "",
        "> **Important:** All clips listed below are **SYNTHETIC demonstration videos** clearly watermarked as *NOT REAL ROAD FOOTAGE*. They are intended for testing workflows and visualising scenarios—never for claiming real-world model accuracy.",
        "",
        f"- **Total Catalogued Videos:** `{manifest['total_videos']}` (`{manifest['new_videos_generated']}` newly generated + `1` preserved original)",
        f"- **Passed OpenCV Validation:** `{manifest['passed_validation']}` / `{manifest['total_videos']}`",
        f"- **Generation Time:** `{time.perf_counter() - t0:.1f} s`",
        "",
        "| Category | Filename | Path | Duration | Resolution | FPS | Size (MB) | Page | Status |",
        "|---|---|---|---:|---|---:|---:|---|---|",
    ]
    for e in manifest_entries:
        st_lbl = "PASS" if e.get("valid") else "FAIL"
        md_lines.append(
            f"| {e['category']} | `{e['filename']}` | `{e['path']}` | {e.get('duration_sec')}s | {e.get('resolution')} | {e.get('fps')} | {e.get('size_mb')} | {e['supported_page']} | **{st_lbl}** |"
        )
    (SAMPLE_ROOT / "SAMPLE_VIDEO_CATALOG.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\nDONE: {manifest['passed_validation']}/{manifest['total_videos']} valid | Manifest: {manifest_path}")
    return 0 if manifest["failed_validation"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
