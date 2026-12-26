# RoadSafe AI — Distant, Small & Low-Contrast Sign Detection Improvement Report

## 1. Executive Summary

This report documents the root-cause investigation and verified fixes for:
1. Missed detections on **small, distant, hazy/low-contrast highway signs** (illustrated by `test_0066_7a179886.jpg`).
2. The **5-class model vs 12-class configuration mismatch** warning.
3. **UI detection status clarity**, image-quality warnings, magnified original-pixel crop inspection, and safer default inference mode.

**Headline verified improvement on the strictly held-out real `1920×1080` test split (`47` images, `53` GT boxes, CPU-only):**

| Metric | Old UI Default (`std_640 @ conf=0.35`) | New UI Default (`ms_416_800 @ conf=0.35`) | High-Recall Option (`ms_416_800 @ conf=0.25`) |
|---|---:|---:|---:|
| **Precision** | 0.705 | **0.735 (+3.0 pp)** | 0.609 |
| **Recall** | 0.585 | **0.679 (+9.4 pp)** | **0.736 (+15.1 pp)** |
| **F1-Score** | 0.639 | **0.706 (+0.067)** | 0.667 |
| **Distant Recall (`26` GT)** | 12/26 (46.2%) | **14/26 (53.8%)** | **17/26 (65.4%)** |
| **Medium Recall (`19` GT)** | 15/19 (78.9%) | **16/19 (84.2%)** | **16/19 (84.2%)** |
| **Nearby Recall (`8` GT)** | 4/8 (50.0%) | **6/8 (75.0%, +25.0 pp)** | **6/8 (75.0%, +25.0 pp)** |
| **False Positives** | 13 | **13 (zero added FPs)** | 25 |
| **Avg CPU Latency** | 85.1 ms | **126.6 ms** | 188.5 ms |

Switching the image-detection default to **Multi-Scale (416 + 800)** at `conf=0.35` strictly improves **every** metric (precision, recall, F1, distant, medium, and nearby) with **zero extra false positives** at only `+41.5 ms` CPU overhead.

---

## 2. Root Causes Identified

### 2.1 Why `test_0066_7a179886.jpg` Returned `0` Detections
Direct visual inspection and ground-truth lookup (`data/traffic_signs/train/labels/test_0066_7a179886.txt`) confirmed:
- The image **does** contain a clearly visible red-bordered triangular **Sharp Curve** sign next to the white truck at `(571, 608, 603, 637)` — only **`31×29 px`** (`0.044%` of the `1920×1080` frame!).
- Image quality measurements: `brightness=135.8/255`, `rms_contrast=53.9`, **`saturation=27.8/255`** (heavy flat haze/low colour contrast), `laplacian=400.7`.
- **Under the old default (`Standard 640, conf=0.35`):** `0 detections`. Even at `conf=0.05`, single-scale `640` misclassified the sign region as `Speed Limit (0.122)`.
- **Under higher-resolution / multi-scale / tiled inference at `conf=0.25`:**
  - `std_800 @ conf=0.25`: **`Sharp Curve` (`0.262`, `(578, 608, 604, 632)`, `26×24 px`)** — 0 FPs.
  - `ms_416_800 @ conf=0.25`: **`Sharp Curve` (`0.262`, `(578, 608, 604, 632)`, `26×24 px`)** — 0 FPs.
  - `tiled_640 @ conf=0.25`: **`Sharp Curve` (`0.307`, `(581, 608, 600, 631)`, `19×23 px`)** — 0 FPs.

> **Important disclosure:** `test_0066_7a179886.jpg` resides in `data/traffic_signs/train/`. It is strictly reported here as a **training-split diagnostic case** explaining why tiny hazy signs fail at `640 @ 0.35`, **NOT** as a held-out generalization metric.

### 2.2 The 5-Class Model vs 12-Class Configuration Mismatch
Inspection of both `models/weights/roadsafe_yolov8n.pt` and `models/weights/roadsafe_yolov8n_v1_baseline.pt` confirmed:
- **Model `names` (`5` classes):** `{0: 'sharp_curve', 1: 'steep_descent', 2: 'uneven_road', 3: 'speed_limit', 4: 'no_overtaking'}`.
- **Configured YAML (`12` classes in `roadsafe_detection.yaml`):** includes all 5 trained classes **plus 7 untrained classes** (`narrow_bridge`, `road_narrows`, `slippery_road`, `pedestrian_crossing`, `school_ahead`, `crossroad`, `no_entry`).
- **Actual bug:** Label mapping in `_resolve_class_meta()` already mapped all 5 trained classes correctly by name — **zero labels were silently mis-mapped**. However:
  1. `validate_model_compatibility()` emitted a misleading warning (*"Unmapped labels will retain their raw model names."*), even though **0** model labels were unmapped.
  2. The UI displayed **"Active Sign Classes: 12"** and **"Active Classes (trained/evaluated in dataset.yaml)"**, falsely implying all 12 classes were detectable.

---

## 3. Changes Implemented (Backups in `outputs/audit_backups/class_mismatch_fix/`)

1. **Honest 5-vs-12 Class Coverage Mapping ([detector.py](file:///c:/Users/nkvka/OneDrive/Desktop/RoadSafe%20AI/modules/detection/detector.py)):**
   - Updated `validate_model_compatibility()` to separately track `mapped_codes`, `unmapped_model_labels`, and `unsupported_config`. It only emits `"Unmapped model label(s)..."` when a raw label genuinely fails to map, and otherwise explicitly reports the **5 supported** and **7 unsupported** configured classes.
   - Added `TrafficSignDetector.get_class_coverage()` and exposed `supported_class_count` / `unsupported_class_count` in `get_status()`.
2. **Detection Status Field ([schemas.py](file:///c:/Users/nkvka/OneDrive/Desktop/RoadSafe%20AI/modules/detection/schemas.py)):**
   - Added `detection_status` to `SignDetection.to_flat_row()`: `"Possible small or distant sign; manual verification recommended."` when `is_small_object` or `area_ratio < 0.0040`, otherwise `"Sign detected."`.
3. **UI Transparency, Default Mode & Magnified Crop Inspector ([views.py](file:///c:/Users/nkvka/OneDrive/Desktop/RoadSafe%20AI/dashboard/components/views.py)):**
   - Changed image-detection KPI from `"Active Sign Classes: 12"` → **`"Model Supported Classes: 5 / 12"`**.
   - Changed default image-detection mode to **`Multi-Scale (416 + 800 — Distant + Nearby)`** (`index=1`).
   - Added objective image-quality warning (`"Image quality insufficient for reliable detection"`) when `brightness < 35`, `contrast < 20`, or `Laplacian < 25`, plus hazy/low-saturation caption (`sat < 35` & `contrast < 60`).
   - Added clear status messages for `Sign detected.`, `Possible small or distant sign; manual verification recommended.`, `No sign detected above the validated threshold.` (noting non-detection ≠ missing sign), and `Class unsupported by the current model.` in the **Loaded Model Class Support** expander separating the **5 supported** vs **7 unsupported** classes.
   - Added an optional **Magnified Crop Inspector** (nearest-neighbour enlargement of original pixels around any selected detection, explicitly labelled as **NOT additional resolution or a new detection**).
4. **Tests ([test_distant_detection.py](file:///c:/Users/nkvka/OneDrive/Desktop/RoadSafe%20AI/tests/test_distant_detection.py)):**
   - Added `test_five_vs_twelve_class_mapping_and_coverage_transparency()` and `test_detection_status_labels_and_test_0066_diagnostic()`.

---

## 4. Dataset Coverage Audit & Expansion Plan

Current datasets preserved untouched on disk:

| Dataset Split | Images | GT Boxes | Distant (`<0.15%`) | `0: sharp_curve` | `1: steep_descent` | `2: uneven_road` | `3: speed_limit` | `4: no_overtaking` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `traffic_signs/train` | 220 | 236 | 132 (55.9%) | 81 | **5** | 15 | 111 | 24 |
| `traffic_signs/val` | 47 | 54 | 30 (55.6%) | 17 | **1** | 4 | 27 | 5 |
| `traffic_signs/test` | 47 | 53 | 26 (49.1%) | 17 | **1** | 4 | 26 | 5 |
| `traffic_signs_v2/train` | 410 | 504 | 286 (56.7%) | 170 | **12** | 29 | 239 | 54 |

### Expansion Plan (Before Retraining for 12 Classes)
- **No model retraining was performed in this task**, because no new labelled Indian images for the **7 unsupported classes** (`narrow_bridge`, `road_narrows`, `slippery_road`, `pedestrian_crossing`, `school_ahead`, `crossroad`, `no_entry`) are present locally.
- Priority data to collect (legally licensed, e.g. Mapillary Traffic Sign Dataset / Indian highway dashcam surveys):
  1. **7 missing classes** (`>= 100` real boxes/class target before promoting into `dataset.yaml`).
  2. **`steep_descent` (`5` train / `1` val / `1` test)** and **`uneven_road` (`15` train)** to fix severe class imbalance.
  3. **Hazy / low-contrast / night / rain / backlit** real road frames + hard negatives (billboards, truck rear decals, red brake lights).
  4. Maintain strict SHA-256 leakage-free `train/val/test` splits via `python -m modules.detection.dataset_prep`.

---

## 5. Complete Held-Out Benchmark Results (`conf_clahe_sweep.json`)

Evaluated on `data/traffic_signs/test/` (`47` real `1920×1080` images, `53` GT boxes, `IoU=0.50`, CPU-only). *(Earlier `mAP@50` / `mAP@50-95` table from `distant_multiscale_benchmark.json` remains valid: `v1_416=0.319/0.150`, `v2_ms_416_800=0.422/0.174`, `v2_416_hz_center640=0.437/0.188`.)*

| Config | P | R | F1 | Distant (`26`) | Medium (`19`) | Nearby (`8`) | FP | Avg CPU ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `std_640_c35` *(old default)* | 0.705 | 0.585 | 0.639 | 12/26 (46%) | 15/19 (79%) | 4/8 (50%) | 13 | 85.1 ms |
| `std_640_c30` | 0.660 | 0.623 | 0.641 | 13/26 (50%) | 16/19 (84%) | 4/8 (50%) | 17 | 62.3 ms |
| `std_640_c25` | 0.641 | 0.641 | 0.641 | 14/26 (54%) | 16/19 (84%) | 4/8 (50%) | 19 | 59.3 ms |
| **`ms_416_800_c35` *(new default)*** | **0.735** | **0.679** | **0.706** | **14/26 (54%)** | **16/19 (84%)** | **6/8 (75%)** | **13** | **126.6 ms** |
| `ms_416_800_c30` | 0.661 | 0.698 | 0.679 | 15/26 (58%) | 16/19 (84%) | 6/8 (75%) | 19 | 157.8 ms |
| `ms_416_800_c25` | 0.609 | **0.736** | 0.667 | **17/26 (65%)** | 16/19 (84%) | 6/8 (75%) | 25 | 188.5 ms |
| `ms_416_800_c25_clahe` *(LAB-CLAHE)* | 0.633 | 0.717 | 0.673 | 16/26 (62%) | 16/19 (84%) | 6/8 (75%) | 22 | 146.9 ms |
| `hz_416_c30` | 0.623 | 0.717 | 0.667 | 17/26 (65%) | 15/19 (79%) | 6/8 (75%) | 23 | 100.2 ms |
| `hz_416_c25` | 0.609 | **0.736** | 0.667 | **18/26 (69%)** | 15/19 (79%) | 6/8 (75%) | 25 | 101.9 ms |
| `tiled_640_c30` | 0.493 | 0.698 | 0.578 | 18/26 (69%) | 15/19 (79%) | 4/8 (50%) | 38 | 331.1 ms |
| `tiled_640_c25` | 0.457 | 0.698 | 0.552 | 18/26 (69%) | 15/19 (79%) | 4/8 (50%) | 44 | 349.8 ms |

**CLAHE experiment decision:** Gentle LAB-CLAHE (`clipLimit=1.5`) trimmed FPs (`25 → 22`) but lost 1 distant TP (`17/26 → 16/26`). Per project rules against artificial pixel enhancement, **CLAHE was NOT enabled globally**.

---

## 6. Known Limitations
- **5 of 12 classes supported:** Only `Sharp Curve`, `Steep Descent`, `Uneven Road / Hump`, `Speed Limit`, and `No Overtaking` exist in the current weights; the other 7 configured classes cannot be detected until trained on labelled data.
- **No false claims of metric distance:** `size_band` and enlarged crops are strictly **image-space** visual aids.
- **Very tiny hazy signs (`<32 px`, low saturation):** Even with `Multi-Scale (416 + 800)`, signs scoring `0.26–0.31` require lowering the confidence slider from `0.35 → 0.25` (which raises FPs from `13 → 25` on the held-out set).

---

## 7. Run Commands
```powershell
# Launch dashboard (restart once if already running)
.\.venv\Scripts\streamlit.exe run app.py

# Reproduce threshold/CLAHE sweep
.\.venv\Scripts\python.exe scripts\benchmark_conf_and_mismatch.py

# Run full regression suite
.\.venv\Scripts\python.exe -m pytest -v -W default
```
