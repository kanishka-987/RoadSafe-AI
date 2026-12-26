# RoadSafe AI — Model Evaluation Report

**Model Checkpoint:** `models/weights/roadsafe_yolov8n.pt` (`6.17 MB`, `yolov8n` fine-tuned on 5 Indian expressway classes)  
**Held-Out Test Split:** `47` unique real images, `53` ground-truth sign instances, `8` background images  
**Sources:** `outputs/detection_runs/roadsafe_ie_yolov8n_v1/{val,test}_metrics.json` & [outputs/detections/verification/live_eval_summary.json](file:///c:/Users/nkvka/OneDrive/Desktop/RoadSafe%20AI/outputs/detections/verification/live_eval_summary.json)

---

## 1. Aggregate Validation vs. Held-Out Test Metrics (Ultralytics API, `iou=0.60`)

| Split | Images | Instances | Precision | Recall | F1-Score | mAP50 | mAP50-95 | CPU Speed |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Validation** | `47` | `54` | `0.5143` | `0.3377` | `0.4077` | `0.4149` | `0.1798` | — |
| **Held-Out Test** | `47` | `53` | **`0.6722`** | **`0.3216`** | **`0.4351`** | **`0.4618`** | **`0.2167`** | **`41.1 ms/img`** *(preprocess `0.7 ms`, postprocess `1.6 ms`)* |

---

## 2. Per-Class Held-Out Test Metrics

### 2.1 Ultralytics AP Metrics (`test` split)

| Class | Test Instances | AP50 | AP50-95 | Assessment |
|---|---:|---:|---:|---|
| `speed_limit` | `26` | **`0.7783`** | `0.4049` | Strongest class (`111` train boxes) |
| `uneven_road` | `4` | **`0.6573`** | `0.2198` | Good precision; small test set (high variance) |
| `sharp_curve` | `17` | **`0.4790`** | `0.2453` | Moderate; distant curve signs frequently missed |
| `steep_descent` | `1` | `0.3333` | `0.2000` | Insufficient data (`5` train / `1` test) |
| `no_overtaking` | `5` | **`0.0610`** | `0.0133` | Weak — priority for additional training data |

### 2.2 Exact TP / FP / FN Breakdown (`conf=0.25`, `iou=0.50`)

Measured by `scripts/verify_trained_model.py` through RoadSafe AI's actual `TrafficSignDetector`:

| Class | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| `sharp_curve` | `8` | `5` | `9` | `0.6154` | `0.4706` | `0.5333` |
| `steep_descent` | `0` | `0` | `1` | `0.0000` | `0.0000` | `0.0000` |
| `uneven_road` | `2` | `0` | `2` | `1.0000` | `0.5000` | `0.6667` |
| `speed_limit` | `19` | `6` | `7` | `0.7600` | `0.7308` | `0.7451` |
| `no_overtaking` | `0` | `0` | `5` | `0.0000` | `0.0000` | `0.0000` |
| **Micro Total** | **`29`** | **`11`** | **`24`** | **`0.7250`** | **`0.5472`** | **`0.6237`** |

---

## 3. Error Analysis & Visual Curves

- **Curves & Confusion Matrix:** Saved in `outputs/detection_runs/roadsafe_ie_yolov8n_v1/` (`confusion_matrix.svg`, `confusion_matrix_normalized.svg`, `BoxPR_curve.svg`, `BoxF1_curve.svg`, `BoxP_curve.svg`, `BoxR_curve.svg`, `results.svg`, `val_batch*_pred.jpg`).
- **Annotated sample predictions:** Saved under [outputs/detections/verification/](file:///c:/Users/nkvka/OneDrive/Desktop/RoadSafe%20AI/outputs/detections/verification/) (`6` PNG images).
- **Why `FN=24` / low recall?**
  1. **`97.7%` small objects (`< 1%` image area)** trained at `imgsz=416`.
  2. **Class scarcity** for `steep_descent` (`5` train boxes) and `no_overtaking` (`24` train boxes).
  3. **Daytime-only expressway training data** — simulated severe low light (`×0.35` brightness) dropped detections to `0`.
- **Why `FP=11`?** Occasional duplicate/shifted boxes on distant signage and circular/triangular road structures.
