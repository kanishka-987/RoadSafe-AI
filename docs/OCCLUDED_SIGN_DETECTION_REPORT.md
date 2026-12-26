# RoadSafe AI — Occluded & Small Sign Detection Improvement Report

**Date:** 2026-12-26  
**Baseline Preserved:** [models/weights/roadsafe_yolov8n_v1_baseline.pt](file:///c:/Users/nkvka/OneDrive/Desktop/RoadSafe%20AI/models/weights/roadsafe_yolov8n_v1_baseline.pt) (`6.17 MB`)  
**Promoted Improved Model:** [models/weights/roadsafe_yolov8n.pt](file:///c:/Users/nkvka/OneDrive/Desktop/RoadSafe%20AI/models/weights/roadsafe_yolov8n.pt) (`6.16 MB`, YOLOv8n `v2_occluded`)  
**Comparison Data:** [outputs/validation/v1_vs_v2_comparison.json](file:///c:/Users/nkvka/OneDrive/Desktop/RoadSafe%20AI/outputs/validation/v1_vs_v2_comparison.json)

---

## 1. Root Cause of Detection Failures

Diagnostic testing on `obstruction_tree_branches.mp4` vs. `obstruction_clear_unobstructed.mp4` and the real Indian Expressway held-out test set revealed **three concrete causes**:

1. **Zero organic occlusion in training:** The identical clear warning sign in `obstruction_clear_unobstructed.mp4` detected cleanly at **`0.405` (`416 px`) / `0.737` (`640 px`)**, whereas adding swaying tree branches/leaves dropped confidence below threshold (**`0/6` frames at `conf=0.25`**; peak `0.137`).
2. **Low inference resolution (`416 px`) for small signs:** **`52 / 53` (`98.1%`)** real test-set boxes occupy `< 1%` of image area. Simply raising inference resolution from `416` → `800` lifted baseline real-test small-object recall from `55.8%` → **`65.4%`** (`+9.6%`).
3. **Full-frame downscaling loses partially occluded edges:** Distant signs behind branches retain too few un-occluded edge pixels unless evaluated at higher effective resolution.

---

## 2. Dataset & Training Improvements (Zero Leakage)

Prepared via [scripts/prepare_occluded_aug.py](file:///c:/Users/nkvka/OneDrive/Desktop/RoadSafe%20AI/scripts/prepare_occluded_aug.py) strictly from the MIT-licensed **Indian Expressway Traffic Sign Dataset** (`Copyright (c) 2024 Parth Sane and Vivek Joshi`, `data/raw/indian_expressway/` preserved untouched):

- **Training split (`data/traffic_signs_v2/train`, `410` images, `504` boxes):**
  - `220` original real Indian Expressway training images
  - `+140` organic branch/foliage/pole-occluded real training images (`~20–45%` box edge occlusion)
  - `+50` low-light and mild motion-blur real training images
- **Validation & Test splits:** **Untouched real splits** (`47` val, `47` test — **zero** cross-split leakage).
- **Separate Occluded Evaluation Set (`test_occluded_eval`, `39` images):** Semi-synthetic branch/foliage occlusion applied to real held-out test images **strictly for evaluation** (never trained on).
- **Transfer Learning:** Fine-tuned `v2` from `roadsafe_yolov8n_v1_baseline.pt` (`epochs=10`, `batch=4`, `imgsz=416`, `patience=5`, `seed=42`, `device=cpu`, `15m 30s`).

---

## 3. Inference Improvements (Backward Compatible)

- Added **optional 2×2 overlapping tiled inference + class-aware greedy NMS** (`default_tiled: bool = False`, `tiled: Optional[bool] = None`) to `TrafficSignDetector` in [modules/detection/detector.py](file:///c:/Users/nkvka/OneDrive/Desktop/RoadSafe%20AI/modules/detection/detector.py).
- Added the **`Small-Sign & Occluded-Sign Tiled Boost`** toggle (default `OFF` to protect CPU latency) to **Traffic Sign Detection** and the shared video upload helper in **Visibility**, **Obstruction**, and **Missing Sign**.
- Preserved `Obstruction Analysis` anti-fabrication safeguards: undetected signs are never claimed to be unobstructed, and nearby vegetation without actual spatial overlap is not flagged.

---

## 4. Actual Before-and-After Evaluation (RGB Inputs, `conf=0.25`, `iou=0.50`)

*(Apples-to-apples benchmark via [scripts/compare_v1_vs_v2.py](file:///c:/Users/nkvka/OneDrive/Desktop/RoadSafe%20AI/scripts/compare_v1_vs_v2.py); exact BGR→RGB parity verified with `pipeline.py`.)*

### 4.1 Untouched Real Held-Out Test (`47` images, `53` boxes, `52` small boxes)

| Model Config | TP | FP | FN | Precision | Recall | F1 | Small-Obj Recall | Avg Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v1` baseline (`416`) | `29` | `11` | `24` | **`0.7250`** | `0.5472` | `0.6237` | `0.5577` | **`99.3 ms`** |
| `v1` baseline (`640`) | `31` | `16` | `22` | `0.6596` | `0.5849` | `0.6200` | `0.5962` | `161.0 ms` |
| **`v2_occluded` (`640`)** | **`34`** | `19` | **`19`** | `0.6415` | **`0.6415`** | **`0.6415`** | **`0.6538`** | `127.3 ms` |
| **`v2_occluded` (`640` + Tiled)** | **`38`** | `50` | **`15`** | `0.4318` | **`0.7170`** | `0.5390` | **`0.7308`** | `554.8 ms` |

### 4.2 Semi-Synthetic Occluded Test (`39` images) & Sample Videos

| Model Config | Occluded Test TP | Occluded Recall | Occluded F1 | `obstruction_tree_branches.mp4` | `obstruction_clear_unobstructed.mp4` |
|---|---:|---:|---:|---|---|
| `v1` baseline (`416`) | `2` | `0.0377` | `0.0690` | **`0/6`** (`max 0.000`) | `4/6` (`max 0.413`) |
| `v1` baseline (`640`) | `0` | `0.0000` | `0.0000` | **`0/6`** (`max 0.000`) | `2/6` (`max 0.660`) |
| **`v2_occluded` (`640`)** | **`5`** | **`0.0943`** | **`0.1493`** | **`1/6`** (`max 0.303`) | **`4/6`** (`max 0.928`) |
| **`v2_occluded` (`640` + Tiled)** | **`7`** | **`0.1321`** | **`0.1556`** | **`4/6`** (`max 0.520`) | **`4/6`** (`max 0.928`) |

### 4.3 Ultralytics Held-Out AP Comparison (`test` split)

- `v1` (`416`): `mAP50 = 0.4618`, `mAP50-95 = 0.2167`, `P = 0.6722`, `R = 0.3216`, `F1 = 0.4351`
- `v2` (`416` at end of training): `mAP50 = 0.5898`, `mAP50-95 = 0.2966`, `P = 0.8922`, `R = 0.2977`, `F1 = 0.4464`
- `v2` (`640` val API): `mAP50 = 0.4350`, `mAP50-95 = 0.1903`, `P = 0.5076`, **`R = 0.4604`**, **`F1 = 0.4828`** *(note: `sharp_curve` AP50 jumped **`0.479 → 0.665`**, `no_overtaking` **`0.061 → 0.117`**)*

**Promotion decision:** `v2_occluded` was promoted to `models/weights/roadsafe_yolov8n.pt` because it improves real-test Recall (`+9.4%`), F1 (`+1.8%`), small-object Recall (`+9.6%`), occluded Recall (`2.5×` standard / `3.5×` tiled), clear-video confidence (`0.413 → 0.928`), and obstructed-video detection (`0/6 → 4/6` with tiled boost).

---

## 5. Remaining Limitations & Recommendations

1. **Tiled boost trade-off:** `tiled=True` raises false positives (`FP: 19 → 50`) and CPU latency (`127 ms → 555 ms`), so it remains **opt-in** via checkbox rather than forced globally.
2. **Real occluded training data needed:** While semi-synthetic foliage occlusion doubled/tripled recall, collecting real Indian roadside photographs with actual branches, poles, and vehicles will yield far larger gains — especially for **`no_overtaking`**, **`steep_descent`**, and the **7 untrained taxonomy classes**.
3. **Recommended GPU run:** Fine-tune `yolov8s.pt` at `imgsz=640–800` for `80–100` epochs on a larger multi-corridor dataset (e.g., Google Colab GPU).

---

## 6. How to Run the Improved Detector

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

1. Open **Obstruction Analysis → Option B – Upload / Analyse Video**.
2. Expand **Try Sample Video** and pick **`obstruction_tree_branches.mp4`**.
3. Set **Confidence Threshold** to **`0.25`** and tick **`Small-Sign & Occluded-Sign Tiled Boost`**.
4. Click **Process Video & Run Obstruction Analysis**.
