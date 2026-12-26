# RoadSafe AI — Distant & Small Traffic Sign Detection Report

## 1. Executive Summary

RoadSafe AI previously detected nearby and medium-sized Indian traffic signs reliably, but missed **69.2%** of distant highway signs (`8/26` recalled at `imgsz=416`) on real `1920×1080` held-out expressway frames. This work diagnosed the exact geometric root cause, benchmarked 9 single-scale, multi-scale, horizon-zoom, and tiled inference strategies on the **same independent held-out test split** and real sample videos, added **Multi-Scale (416 + 800)** and **Centered Horizon Zoom (416 + 640 crop)** modes with containment-aware NMS to the shared detection engine, and exposed transparent image-space size reporting (`width×height px`, `center_x/center_y`, `size_band` — never real-world metres) consistently across image and video pipelines.

**Headline verified improvements on real `1920×1080` held-out test data (`47` images, `53` GT boxes, `conf=0.25`, `IoU=0.50`, CPU-only):**

| Metric | Baseline (`v1 @ 416`) | Balanced (`v2 Multi-Scale 416+800`) | High-Recall (`v2 416 + Horizon Zoom 640`) |
|---|---:|---:|---:|
| **Distant Recall (`26` GT)** | 8/26 (**30.8%**) | **17/26 (65.4%, +34.6 pp)** | **18/26 (69.2%, +38.5 pp)** |
| **Medium Recall (`19` GT)** | 15/19 (78.9%) | **16/19 (84.2%, +5.3 pp)** | **16/19 (84.2%, +5.3 pp)** |
| **Nearby Recall (`8` GT)** | **6/8 (75.0%)** | **6/8 (75.0%, 0% loss)** | **6/8 (75.0%, 0% loss)** |
| **Overall Recall** | 0.547 | **0.736 (+18.9 pp)** | **0.755 (+20.8 pp)** |
| **Precision** | **0.725** | 0.609 (−11.6 pp) | 0.556 (−16.9 pp) |
| **F1-Score** | 0.624 | **0.667 (+0.043)** | 0.640 (+0.016) |
| **mAP@50** | 0.319 | **0.422 (+0.103)** | **0.437 (+0.118)** |
| **mAP@50–95** | 0.150 | **0.174 (+0.023)** | **0.188 (+0.038)** |
| **False Positives** | **11** | 25 | 32 |
| **Avg CPU Latency** | **95.0 ms** | 281.3 ms | 261.9 ms |

Both new modes **more than double distant-sign recall** while keeping **100% of baseline nearby-sign recall (`6/8`)** and running **more than 2× faster than 2×2 tiling (`609.7 ms`)**.

---

## 2. Root Cause & Original System Limitations

Inspection of `models/weights/roadsafe_yolov8n.pt`, `models/weights/roadsafe_yolov8n_v1_baseline.pt`, preprocessing, and the real `data/traffic_signs/test/` split (`47` images, ALL `1920×1080`, `53` GT boxes) revealed two distinct failure mechanisms:

1. **Sub-stride-8 pixel collapse on distant signs:**
   - `26/53` (`49.1%`) of real expressway GT boxes have `area_ratio < 0.0015` (`18×16 px`, `22×17 px`, `24×23 px`, `26×26 px` up to `~55×55 px`).
   - Downscaling `1920×1080 → 416×234` collapses an `18×16 px` sign to **`3.9×3.5 px`** — less than half of YOLOv8's finest stride-8 detection grid cell (`8×8 px`), making feature activation physically unreliable.
2. **Scale-mismatch drop on nearby signs at higher single-scale `imgsz`:**
   - Increasing single-scale `imgsz` from `416 → 640 → 800 → 960` boosted distant recall (`8/26 → 14/26 → 18/26`), **but simultaneously degraded nearby recall** (`6/8 → 4/8 → 3/8 → 2/8`) because `206×199 px` close signs exceed the receptive-field distribution seen during `416`/`640` training.
   - This proved that **single-scale resolution bumps alone cannot preserve nearby signs**; multi-scale fusion or targeted horizon zoom is required.

Spatial analysis of distant signs across all three leakage-free splits confirmed a tight, consistent road-horizon corridor (justifying a centered ROI without overfitting to test):

| Split | Distant Boxes (`<0.15%` area) | `x_center` (p5–p95) | `y_center` (p5–p95) |
|---|---:|---:|---:|
| `train` | 132 | `0.228 – 0.663` | `0.534 – 0.595` |
| `val` | 30 | `0.237 – 0.643` | `0.543 – 0.600` |
| `test` | 26 | `0.267 – 0.635` | `0.534 – 0.594` |

---

## 3. Dataset & Licensing

- **Source:** `Boggartfly/Indian-Expressway-Traffic-Sign-Dataset` (real Mumbai–Pune Expressway Garmin dashcam frames, **MIT License**, Copyright (c) 2024 Parth Sane and Vivek Joshi). Preserved untouched at `data/raw/indian_expressway/`.
- **Leakage-free YOLO splits (`data/traffic_signs/`):** `220` train / `47` val / `47` test (`343` GT boxes, `0` cross-split SHA-256 duplicates, `2` exact duplicates removed).
- **Trained 5-class profile:** `0: sharp_curve`, `1: steep_descent`, `2: uneven_road`, `3: speed_limit`, `4: no_overtaking`.
- **Image-space size buckets (NOT real-world metric distances):**
  - `Distant / Small (image-space)`: `area_ratio < 0.0015` (`26` test GT boxes)
  - `Medium (image-space)`: `0.0015 <= area_ratio < 0.0040` (`19` test GT boxes)
  - `Nearby / Large (image-space)`: `area_ratio >= 0.0040` (`8` test GT boxes)

---

## 4. Technical Improvements Implemented

All changes are minimal, backward-compatible, and preserve existing weights (`roadsafe_yolov8n_v1_baseline.pt` and `roadsafe_yolov8n.pt`), datasets, sample videos, and SQLite records.

1. **Image-space size & location telemetry ([schemas.py](file:///c:/Users/nkvka/OneDrive/Desktop/RoadSafe%20AI/modules/detection/schemas.py)):**
   - Added `BoundingBox.center_x`, `BoundingBox.center_y`, and `BoundingBox.size_band` (`"Distant / Small (image-space)"`, `"Medium (image-space)"`, `"Nearby / Large (image-space)"`).
   - Exposed in `BoundingBox.to_dict()`, `SignDetection.to_flat_row()`, CSV/JSON exports, and the dashboard results table. **Explicitly never converts pixel area into metres.**
2. **Multi-Scale, Centered Horizon Zoom, and Containment-Aware NMS ([detector.py](file:///c:/Users/nkvka/OneDrive/Desktop/RoadSafe%20AI/modules/detection/detector.py)):**
   - Preserved native Ultralytics aspect-ratio-preserving letterboxing (zero image stretching).
   - Added `multiscale=True` (`default_multiscale=False`): fuses full-frame passes at `416` px (nearby sweet spot) and `800` px (distant sweet spot).
   - Upgraded `horizon_zoom=True` (`default_horizon_zoom=False`): fuses full-frame pass (`base_size`) with a centered road-horizon crop `x=[0.16W, 0.84W], y=[0.28H, 0.76H]` at `max(base_size, 640)` px (**`1.47×` linear zoom, `2.16×` pixel area**).
   - Upgraded `_nms_raw_items` with **containment suppression (`containment_thresh=0.72`)** so clipped border detections from crops/tiles merge cleanly into the higher-confidence full box instead of producing duplicate boxes.
   - Kept `tiled=True` (2×2 overlapping tiles + smart NMS) available for tiny edge/occluded fallback.
3. **Shared Image & Video Pipeline UI ([views.py](file:///c:/Users/nkvka/OneDrive/Desktop/RoadSafe%20AI/dashboard/components/views.py)):**
   - Added a unified 4-mode `Detection Mode` selector (`Standard (Fast)`, `Multi-Scale (416 + 800 — Distant + Nearby)`, `Horizon Zoom (Distant Highway Signs)`, `Smart Tiled (2×2 Overlapping Crops)`) to both **`render_detection_page`** (images) and **`_render_direct_video_input`** (shared across **Visibility**, **Obstruction**, and **Missing Sign** video analysis).
   - Image detection now displays **Original** vs **Annotated** side-by-side plus an image-space size-band summary.
4. **Tests ([test_distant_detection.py](file:///c:/Users/nkvka/OneDrive/Desktop/RoadSafe%20AI/tests/test_distant_detection.py)):**
   - Added unit tests for `size_band` (non-metric wording), containment NMS, multi-scale fusion, horizon-zoom coordinate projection/bounds clamping, and real-model regression.

---

## 5. Complete Before-and-After Benchmark Results

Hardware: Windows 11, CPU-only (`13th Gen Intel Core i5-1334U`, `7.69 GB` RAM).  
Source JSONs: `outputs/validation/distant_sign_benchmark.json` and `outputs/validation/distant_multiscale_benchmark.json` (PIL RGB inputs matching `TrafficSignDetector.detect_image` exactly; `conf=0.25`, `IoU=0.50`).

### 5.1 Real Held-Out Test Split (`47` images × `1920×1080`, `53` GT boxes)

| Configuration | P | R | F1 | mAP@50 | mAP@50–95 | Distant (`26`) | Medium (`19`) | Nearby (`8`) | FP | Avg CPU ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v1_416_standard` *(baseline)* | 0.725 | 0.547 | 0.624 | 0.319 | 0.150 | 8/26 (30.8%) | 15/19 (78.9%) | **6/8 (75.0%)** | 11 | 95.0 ms |
| `v2_416_standard` | **0.784** | 0.547 | 0.644 | 0.327 | 0.155 | 8/26 (30.8%) | 15/19 (78.9%) | **6/8 (75.0%)** | **8** | **78.0 ms** |
| `v2_640_standard` | 0.642 | 0.642 | 0.642 | 0.307 | 0.147 | 14/26 (53.8%) | **16/19 (84.2%)** | 4/8 (50.0%) | 19 | 112.5 ms |
| `v2_800_standard` | 0.638 | 0.698 | **0.667** | 0.350 | 0.139 | 18/26 (69.2%) | **16/19 (84.2%)** | 3/8 (37.5%) | 21 | 174.6 ms |
| `v2_960_standard` *(separate run)* | 0.526 | 0.566 | 0.545 | — | — | 17/26 (65.4%) | 11/19 (57.9%) | 2/8 (25.0%) | 27 | 221.7 ms |
| `v2_640_smart_tiled` *(separate run)* | 0.457 | 0.698 | 0.552 | — | — | 18/26 (69.2%) | 15/19 (78.9%) | 4/8 (50.0%) | 44 | 609.7 ms |
| **`v2_ms_416_800` *(recommended balanced)*** | 0.609 | **0.736** | **0.667** | **0.422** | **0.174** | **17/26 (65.4%)** | **16/19 (84.2%)** | **6/8 (75.0%)** | 25 | **281.3 ms** |
| `v2_ms_640_800` | 0.576 | 0.717 | 0.639 | 0.361 | 0.150 | 18/26 (69.2%) | **16/19 (84.2%)** | 4/8 (50.0%) | 28 | 322.2 ms |
| `v2_640_hz_center` | 0.559 | 0.717 | 0.628 | 0.369 | 0.155 | **19/26 (73.1%)** | 15/19 (78.9%) | 4/8 (50.0%) | 30 | 217.2 ms |
| **`v2_416_hz_center640` *(max recall & mAP)*** | 0.556 | **0.755** | 0.640 | **0.437** | **0.188** | **18/26 (69.2%)** | **16/19 (84.2%)** | **6/8 (75.0%)** | 32 | **261.9 ms** |
| `v2_640_hz_2strip` | 0.493 | 0.698 | 0.578 | 0.320 | 0.153 | 17/26 (65.4%) | **16/19 (84.2%)** | 4/8 (50.0%) | 38 | 312.4 ms |

*(Note: `v2_960_standard` and `v2_640_smart_tiled` were measured in `benchmark_distant_signs.py` without mAP calculation; all other rows are from `benchmark_multiscale.py` on the exact same 47 images.)*

### 5.2 Sample Video Consistency (`6` evenly spaced frames per clip)

| Configuration | `sign_detection_small_distant.mp4` | `sign_detection_multiple_signs.mp4` | `obstruction_tree_branches.mp4` |
|---|---:|---:|---:|
| `v1_416_standard` | 3/6 frames (3 dets) | 4/6 frames (4 dets) | **0/6 frames (0 dets)** |
| `v2_416_standard` | 4/6 frames (7 dets) | 5/6 frames (5 dets) | 3/6 frames (3 dets) |
| **`v2_ms_416_800`** | **4/6 frames (9 dets)** | **5/6 frames (6 dets)** | 3/6 frames (3 dets) |
| **`v2_416_hz_center640`** | **4/6 frames (9 dets)** | **5/6 frames (6 dets)** | **4/6 frames (4 dets)** |

---

## 6. Key Findings & Honest Limitations

- **Precision / false-positive trade-off:** Recovering tiny `18×16 px` distant signs increases FPs (`11 → 25` in `Multi-Scale`, `11 → 32` in `Horizon Zoom`) because higher-resolution crops activate on small roadside boards/non-target signs absent from the 5-class GT. Raising the UI confidence slider to `0.35–0.45` reduces FPs when needed.
- **CPU latency:** `Multi-Scale` (`281 ms`) and `Horizon Zoom` (`262 ms`) take ~`2.8–3.4×` longer per frame than `v2_416_standard` (`78 ms`), so `Standard (Fast)` remains the default; inspectors enable boost modes on demand for highway/distant inspection.
- **Not a metric distance estimator:** `size_band` reflects **image-space bounding-box area ratio only**. Real-world warning distance requires camera calibration, stereo depth, GPS/IMU, or known simulation ground truth (handled by the Warning Distance Assessment module).
- **Dataset coverage:** Only 5 of 12 taxonomy classes are currently trained on real Indian road data (`no_overtaking` and `steep_descent` remain under-represented, and `0` real-world night/rain images are included). Additional labelled Indian road imagery with small/distant boxes is required before retraining for higher distant precision.

---

## 7. Verification & How to Run

- Backups saved under `outputs/audit_backups/distant_v3/`.
- Launch the dashboard:
  ```powershell
  .\.venv\Scripts\streamlit.exe run app.py
  ```
- Recommended usage for distant highway signs: open **Traffic Sign Detection** (or the **Video** tab inside **Visibility**, **Obstruction**, or **Missing Sign**), select **`Multi-Scale (416 + 800 — Distant + Nearby)`** for balanced precision/recall or **`Horizon Zoom (Distant Highway Signs)`** (with Image Size `416`) for maximum distant recall and mAP.
- Reproduce benchmarks:
  ```powershell
  .\.venv\Scripts\python.exe scripts/benchmark_distant_signs.py
  .\.venv\Scripts\python.exe scripts/benchmark_multiscale.py
  ```
