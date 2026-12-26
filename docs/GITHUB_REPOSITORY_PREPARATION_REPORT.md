# RoadSafe AI — GitHub Repository Preparation Report

> **Status:** Prepared locally for review. **No Git repository was initialized, no commits were created, and nothing was pushed to GitHub.** All local datasets, backups, baseline weights, extra sample videos, and inspection records remain preserved on disk.

---

## a. Files Intended for GitHub

- **Application & UI:** `app.py`, `.streamlit/config.toml`, `dashboard/` (`layout.py`, `theme.py`, `sample_library.py`, `views.py`, `workspace_views.py`)
- **Configuration:** `config/` (`settings.py`, `sign_classes.py`), `.env.example`, `requirements.txt`, `.gitignore`, `models/model_config/*.yaml`
- **Backend Modules (`modules/`):** `detection`, `video_processing`, `visibility`, `obstruction`, `missing_sign`, `distance_assessment`, `risk_assessment`, `reporting` (including `verification.py`, `conclusion.py`, `database.py`, `pdf_generator.py`)
- **Utilities, Scripts & Tests:** `utils/`, `scripts/` (`12` reproducible scripts), `tests/` (`20` pytest files)
- **Documentation:** `README.md`, `docs/*.md`, `data/sample/SAMPLE_VIDEO_CATALOG.md`
- **Dataset Metadata (no raw images/zips):** `data/traffic_signs/dataset.yaml`, `data/traffic_signs/preparation_report.json`, `data/inventory/sample_inventory.{csv,json}`, `data/sample/inventory/*.csv`, `data/sample/metadata/*.json`
- **Active Trained Model (`6.16 MB`):** `models/weights/roadsafe_yolov8n.pt`
- **Curated Demo Videos (`10` clips, `~12.07 MB` total) + Ground-Truth JSONs:** see Section d below.

---

## b. Files Intentionally Excluded & Why

| Excluded Path / Pattern | Reason |
|---|---|
| `.venv/`, `__pycache__/`, `*.pyc`, `.pytest_cache/` | Environment-specific Python binaries and caches |
| `.env`, `.streamlit/secrets.toml` | Local secrets / credentials safeguard (neither currently exists) |
| `data/raw/*` (`indian_expressway_main.zip`, **`109.73 MB`**) | Exceeds GitHub's `100 MB` hard file-size limit; third-party dataset should be downloaded locally |
| `data/traffic_signs/{images,labels,train,val,test}/*`, `data/traffic_signs_v2/` | Large training splits (`>200 MB`); reproducible via `scripts/prepare_indian_expressway.py` and `scripts/prepare_occluded_aug.py` |
| `data/sample/*` *(non-selected `37` MP4 clips & thumbnails)* | Keeps repository clone lightweight while preserving all clips locally |
| `models/weights/roadsafe_yolov8n_v1_baseline.pt`, `outputs/detection_runs/**/*.pt`, `*.onnx`, `*.engine`, `*.tflite` | Duplicate/baseline/base COCO weights not required for the live demo |
| `runs/` (`12.44 MB`) | Local Ultralytics validation outputs |
| `*.db`, `outputs/reports/*`, `outputs/evidence/*`, `outputs/audit_backups/`, `outputs/{missing_sign,obstruction,visibility,distance_assessment,risk_assessment,validation,detections,detection_runs,processed_videos}/` | Private local inspection history, SQLite databases, backups, and generated session outputs |

---

## c. Active Model Details

- **Path:** `models/weights/roadsafe_yolov8n.pt` (**`6.16 MB`**, well under GitHub's `50 MB` warning / `100 MB` limit)
- **Architecture:** Ultralytics YOLOv8n (`detect`, CPU-compatible)
- **Trained Classes (`5` of `12` configured YAML classes):** `0: sharp_curve`, `1: steep_descent`, `2: uneven_road`, `3: speed_limit`, `4: no_overtaking`
- **Verified Held-Out Real Test Metrics (`47` images × `1920×1080`, `53` GT boxes, `IoU=0.50`):**
  - **Default `Multi-Scale (416 + 800)` @ `conf=0.35`:** `P=0.735`, `R=0.679`, **`F1=0.706`**, Distant `14/26 (54%)`, Medium `16/19 (84%)`, Nearby `6/8 (75%)`, FP `13`, avg CPU `126.6 ms`
  - **High-Recall `Multi-Scale (416 + 800)` @ `conf=0.25`:** `P=0.609`, **`R=0.736`**, `F1=0.667`, Distant **`17/26 (65%)`**, `mAP@50=0.422`, `mAP@50-95=0.174`

---

## d. Selected Representative Sample Videos (`10` clips, `~12.07 MB` total)

All clips are **SYNTHETIC DEMONSTRATION DATA** watermarked as *NOT REAL ROAD FOOTAGE*:

| Feature Demonstrated | File | Size |
|---|---|---:|
| Obstruction Analysis (foliage) | `data/sample/obstruction_analysis/obstruction_tree_branches.mp4` | `2.42 MB` |
| Obstruction Analysis (clear control) | `data/sample/obstruction_analysis/obstruction_clear_unobstructed.mp4` | `2.23 MB` |
| Sign Visibility & Condition (low light) | `data/sample/visibility_condition/visibility_low_light.mp4` | `1.40 MB` |
| Warning Distance — Scenario A (`PASS`) | `data/sample/warning_distance/warning_distance_pass.mp4` | `1.03 MB` |
| Warning Distance — Scenario B (`FAIL`) | `data/sample/warning_distance/warning_distance_fail.mp4` | `1.09 MB` |
| Warning Distance — Scenario C (`NEEDS VERIFICATION`) | `data/sample/warning_distance/warning_distance_insufficient_evidence.mp4` | `0.72 MB` |
| Missing Sign — Scenario A (All Observed) | `data/sample/missing_sign/missing_sign_all_observed.mp4` | `1.02 MB` |
| Missing Sign — Scenario B (Potentially Missing) | `data/sample/missing_sign/missing_sign_potentially_missing.mp4` | `0.98 MB` |
| Missing Sign — Scenario C (Partially Obstructed) | `data/sample/missing_sign/missing_sign_partially_obstructed.mp4` | `0.98 MB` |
| Missing Sign — Scenario D (Insufficient Coverage) | `data/sample/missing_sign/missing_sign_insufficient_coverage.mp4` | `0.20 MB` |

Companion metadata included: `warning_distance_ground_truth.json`, `missing_sign_demo_inventory.json`, `missing_sign_ground_truth.json`, `data/sample/inventory/*.csv`, `data/sample/metadata/*.json`, and `data/sample/SAMPLE_VIDEO_CATALOG.md`.

---

## e. Dataset Source & Licence (Excluded Raw Data)

- **Dataset:** `Boggartfly/Indian-Expressway-Traffic-Sign-Dataset` (real Mumbai–Pune Expressway Garmin dashcam frames)
- **Licence:** **MIT License** — *Copyright (c) 2024 Parth Sane and Vivek Joshi*
- **How to Obtain Locally:** Download the repository archive from GitHub (`https://github.com/Boggartfly/Indian-Expressway-Traffic-Sign-Dataset`), extract under `data/raw/indian_expressway/`, and run:
  ```powershell
  .\.venv\Scripts\python.exe scripts\prepare_indian_expressway.py
  .\.venv\Scripts\python.exe scripts\prepare_occluded_aug.py
  ```

---

## f. Known Limitations

1. **5 of 12 configured sign classes trained** (`narrow_bridge`, `road_narrows`, `slippery_road`, `pedestrian_crossing`, `school_ahead`, `crossroad`, `no_entry` have 0 local training samples; `steep_descent` has only `5` train / `1` val / `1` test boxes).
2. **No auxiliary obstruction segmentation model or trained physical sign-damage classifier** is bundled — uses explainable OpenCV/NumPy heuristics and 2D overlap proxies.
3. **Warning Distance thresholds (`120.0 m`) are illustrative demo placeholders**, not official IRC/MoRTH compliance standards.
4. **Included demo videos are synthetic**, not real-world road footage.
5. **Interactive real-browser visual checks** (hover animations, video codec playback) require manual verification outside the headless test sandbox.

---

## g. Remaining Submission Requirements (Awaiting Your Approval)

1. Review this report and `.gitignore`.
2. Delete the stray Desktop folder `..\RoadSafe%20AI` manually if no longer needed (outside this workspace).
3. When ready to publish, explicitly approve running `git init`, adding files, verifying `git status`, committing, and pushing to your GitHub remote.
4. Optional: Update `README.md` with your team name, hackathon track, and demo screenshots/GIF.
