# RoadSafe AI — Traffic Sign Dataset Report

**Dataset Name:** Indian Expressway Traffic Sign Dataset (`Boggartfly/Indian-Expressway-Traffic-Sign-Dataset`)  
**Source URL:** https://github.com/Boggartfly/Indian-Expressway-Traffic-Sign-Dataset  
**License:** **MIT License** — Copyright (c) 2024 Parth Sane and Vivek Joshi  
**Capture Location:** Mumbai–Pune Expressway, Maharashtra, India (Garmin dashcam)  
**Annotation Tool & Format:** Label Studio → YOLOv8 normalized `.txt` bounding boxes  
**Preparation Script:** [scripts/prepare_indian_expressway.py](file:///c:/Users/nkvka/OneDrive/Desktop/RoadSafe%20AI/scripts/prepare_indian_expressway.py)  
**Machine-Readable Report:** [data/traffic_signs/preparation_report.json](file:///c:/Users/nkvka/OneDrive/Desktop/RoadSafe%20AI/data/traffic_signs/preparation_report.json)

---

## 1. Raw Dataset Audit (Preserved at `data/raw/indian_expressway/`)

- **Archive Size:** `109.73 MB` (`.zip`)
- **Total Raw Images:** `316` (`train=221`, `validation=64`, `test=31`)
- **Total Raw Bounding Boxes:** `423` (`train=292`, `val=82`, `test=49`)
- **Corrupted Images:** `0`
- **Missing Label Files:** `0`
- **Invalid Bounding-Box Lines:** `0`
- **Within-Split Exact Duplicates (SHA-256):** `2` (`bb4ade2c-frame_92858.jpg`, `c30b1bfe-frame_92829.jpg` — deduplicated during preparation)
- **Cross-Split Raw SHA-256 Leakage:** `0`
- **Original Unmapped / Sparse Macro Classes:** `76` boxes (`Ahead only`, `Danger`, `Go Slow`, `Lane sign`, `No Stopping`, `No U Turn`, `No Waiting`, `Phone`, `Tunnel`, `Work in Progress`) were excluded from target labels while preserving their images as valid negative/background examples.

---

## 2. Canonical Class Mapping (5 RoadSafe AI Classes)

The original dataset's `test` split contained `0` boxes for `Bump` and `No Passing`. To ensure every class could be evaluated on held-out validation **and** test sets, `prepare_indian_expressway.py` performed a deterministic stratified **70% / 15% / 15%** re-split (`seed=42`) after SHA-256 deduplication and mapping to RoadSafe AI's IRC:67-aligned taxonomy:

| Target ID | RoadSafe AI Class | Raw Source Labels Mapped | Total Boxes |
|---:|---|---|---:|
| `0` | `sharp_curve` | `Left Curve` (66), `Right Curve` (51) | **115** *(after dedup)* |
| `1` | `steep_descent` | `Steep decent` (7) | **7** *(low sample)* |
| `2` | `uneven_road` | `Bump` (23) | **23** |
| `3` | `speed_limit` | `Car Speed 100`, `Speed 100/80/50/30`, `Truck Speed 80` | **164** *(after dedup)* |
| `4` | `no_overtaking` | `No Passing` (34) | **34** |

---

## 3. Prepared YOLO Splits (`data/traffic_signs/`)

| Split | Images | Background Images | Total Boxes | `sharp_curve` | `steep_descent` | `uneven_road` | `speed_limit` | `no_overtaking` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Train** | `220` | `52` | `236` | `81` | `5` | `15` | `111` | `24` |
| **Val** | `47` | `8` | `54` | `17` | `1` | `4` | `27` | `5` |
| **Test** | `47` | `8` | `53` | `17` | `1` | `4` | `26` | `5` |
| **Total** | **`314`** | **`68`** | **`343`** | **`115`** | **`7`** | **`23`** | **`164`** | **`34`** |

- **Cross-split SHA-256 leakage:** `train_val = 0`, `train_test = 0`, `val_test = 0`.
- **Small objects (`< 1%` of image area):** **`335 / 343` boxes (`97.7%`)** — reflecting real forward-facing highway dashcam scale.

---

## 4. Dataset Limitations

1. **Small overall size (`314` unique images):** Suitable as a genuine baseline Indian expressway model; not sufficient for production-level recall across all Indian road environments.
2. **Severe class imbalance:** `steep_descent` has only `7` boxes (`5/1/1`), `uneven_road` has `23`, and `no_overtaking` has `34`.
3. **Domain coverage:** Captured on a single daytime expressway corridor (Mumbai–Pune Expressway); does not cover rural roads, dense urban intersections, night-time driving, monsoon rain, or temporary work-zone signage.
4. **Possible temporal correlation:** Because source frames originate from a single dashcam drive (`frame_XXXXX`), non-identical adjacent frames from the same sign approach may appear in different splits.
5. **7 unmapped RoadSafe AI classes:** `narrow_bridge`, `road_narrows`, `slippery_road`, `pedestrian_crossing`, `school_ahead`, `crossroad`, and `no_entry` have no samples in this dataset and cannot be detected by this checkpoint.
