# RoadSafe AI

**Intelligent Road Signage and Driver Safety Assessment System**

AI-powered road inspection system that detects traffic signs, assesses visibility and obstruction, identifies potentially missing signage, and prioritizes road safety issues through intelligent analysis and inspector verification.

> **Current Status:** Proof-of-Concept Release (`v1.1.0`) — **9 integrated backend modules**, **12-page Streamlit inspector dashboard**, SQLite persistence (`v2` schema with inspector verification), 6-section ReportLab PDF reports, CSV exports, SHA-256 deduplicated evidence storage, PyDeck geographical mapping, bundled CPU-friendly YOLOv8n model (`models/weights/roadsafe_yolov8n.pt`, **5 of 12** configured sign classes trained), **10 curated synthetic demo videos**, and **`101/101` automated Pytest checks passing** (`No broken requirements found.`).
>
> Key documentation:
> [docs/FINAL_PROJECT_SUMMARY.md](docs/FINAL_PROJECT_SUMMARY.md) ·
> [docs/DEMO_GUIDE.md](docs/DEMO_GUIDE.md) ·
> [docs/TECHNICAL_ARCHITECTURE.md](docs/TECHNICAL_ARCHITECTURE.md) ·
> [docs/USER_GUIDE.md](docs/USER_GUIDE.md) ·
> [docs/GITHUB_REPOSITORY_PREPARATION_REPORT.md](docs/GITHUB_REPOSITORY_PREPARATION_REPORT.md) ·
> [docs/APPTEST_TIMEOUT_FIX_REPORT.md](docs/APPTEST_TIMEOUT_FIX_REPORT.md) ·
> [docs/LIMITATIONS_AND_FUTURE_WORK.md](docs/LIMITATIONS_AND_FUTURE_WORK.md) ·
> [docs/TECHNICAL_AUDIT_REPORT.md](docs/TECHNICAL_AUDIT_REPORT.md) ·
> [docs/FINAL_TECHNICAL_REPORT.md](docs/FINAL_TECHNICAL_REPORT.md) ·
> [docs/FINAL_TEST_REPORT.md](docs/FINAL_TEST_REPORT.md)

---

## 1. Project Overview

RoadSafe AI (`RoadSafe-AI`) is a computer-vision-based road infrastructure inspection platform designed for **highway inspection teams**, **road infrastructure authorities**, and **construction contractors**.

It is **not** a conventional turn-by-turn navigation application. Instead, it is an audit and decision-support tool intended to help teams systematically inspect road signage assets, verify legibility and obstructions, cross-check expected sign inventories, review warning-distance adequacy where valid measurements exist, and produce evidence-based maintenance reports.

---

## 2. Problem Statement

Manual road signage audits across highways, urban corridors, and active construction zones are slow, inconsistent, and difficult to document at scale. Damaged, faded, obstructed, or missing traffic signs compromise driver warning time and increase safety risk, yet inspection teams often lack a lightweight, reproducible software workflow that turns dashcam images or videos into structured, evidence-backed inspection records.

---

## 3. Capabilities & Pipeline

Designed to run locally on a standard Windows laptop (**8–16 GB RAM, CPU-only, no dedicated GPU**):

1. **Multi-Class Traffic Sign Detection:** Lightweight Ultralytics YOLOv8n (`Multi-Scale 416 + 800`, `Horizon Zoom`, and `Smart Tiled` modes) with generic-COCO model rejection and explicit supported-vs-unsupported class transparency.
2. **Road Video Processing & Frame Analysis:** Memory-bounded streaming OpenCV sampling (`interval`, `fps`, `time`), image-quality checks, optional IoU tracking, and evidence frame export.
3. **Sign Visibility & Condition Assessment:** Explainable ROI metrics (brightness, contrast, blur/sharpness, colour saturation, fading/glare indicators) for both images and videos.
4. **Obstruction Analysis:** Spatial overlap and boundary analysis, HSV+ExG foliage masking, optional auxiliary detector interface, temporal validation, and annotated evidence overlays.
5. **Missing Sign Assessment:** Readable CSV/JSON inventory cards, configurable context rules, multi-frame coverage safeguards (never flags zero detections alone as missing), and distinct **AI Inspection Conclusion** states.
6. **Warning-Distance Assessment:** Supports simulation ground truth, calibrated monocular geometry, stereo depth, and GPS/IMU geodesic inputs — never converts raw pixel distances directly to metres.
7. **Risk Prioritisation & Corrective Actions:** Transparent, deterministic scoring separating deficiency severity from model confidence, with conditional recommendations and immutable audit logs.
8. **Inspector Verification & Reporting:** SQLite database (`v2` migration), inspector `YES`/`NO`/pending verification, 6-section ReportLab PDF reports, 6 CSV exports, SHA-256 deduplicated evidence storage, and interactive PyDeck geographical mapping.
9. **Interactive Inspector Dashboard:** Light-themed 12-page Streamlit workbench with guided **New Inspection** workflow and lazy-loaded model previews for responsive navigation.

---

## 4. Architecture Overview

- **`config/`**: Single source of truth for runtime settings, paths, processing limits, device defaults (`cpu`), `.env` overrides, and IRC:67-aligned Indian traffic-sign class definitions.
- **`utils/`**: Reusable helpers for directory creation, safe file saving, extension/size/integrity validation (Pillow & OpenCV), and model-weight checks.
- **`modules/`**: Modular processing packages with a central `MODULE_REGISTRY`.
- **`dashboard/` & `app.py`**: Presentation layer — navigation, guided inspection workflow, live analysis pages, evidence visualisations, reports, history, map, and settings.
- **`scripts/`**: Reproducible dataset preparation, evaluation benchmarks, synthetic sample video generators, and controlled validation suite.
- **`tests/`**: Automated Pytest suite (**`19` test modules, `101` tests**) covering unit logic, pipelines, database migrations, PDF/CSV exports, and full Streamlit `AppTest` navigation.

---

## 5. Folder Structure

```text
RoadSafe AI/
├── app.py                        # Streamlit entry point
├── requirements.txt              # CPU-optimised Python dependencies
├── README.md                     # Project documentation
├── .gitignore                    # Git ignore rules
├── .env.example                  # Sample environment variable overrides
├── .streamlit/config.toml        # Light theme & telemetry opt-out
│
├── config/
│   ├── __init__.py
│   ├── settings.py               # Centralised AppSettings & .env loader
│   └── sign_classes.py           # IRC:67-aligned Indian traffic-sign schema
│
├── modules/
│   ├── __init__.py               # Module registry (9/9 implemented)
│   ├── detection/                # YOLOv8n engine, config loader, dataset prep, trainer
│   ├── video_processing/         # Streaming frame extraction & IoU tracking
│   ├── visibility/               # ROI image-quality, lighting & fading assessment
│   ├── obstruction/              # Spatial overlap, foliage proxy & temporal checks
│   ├── missing_sign/             # Inventory comparison & context rule engine
│   ├── distance_assessment/      # GT, calibrated monocular, stereo & GPS distance
│   ├── risk_assessment/          # Explainable prioritisation & corrective actions
│   └── reporting/                # SQLite DB, PDF/CSV export, verification & conclusions
│
├── dashboard/
│   ├── __init__.py
│   └── components/
│       ├── layout.py             # Navigation shell, header & light-theme styling
│       ├── theme.py              # Interactive canvas background layer
│       ├── sample_library.py     # Curated demo video manifest loader
│       ├── views.py              # Main inspection & analysis pages
│       └── workspace_views.py    # Reports, history, map & settings views
│
├── data/
│   ├── inventory/                # Illustrative CSV/JSON inventory templates
│   ├── sample/                   # Curated synthetic demo videos & metadata (10 clips)
│   └── traffic_signs/            # dataset.yaml & metadata (raw images excluded from Git)
│
├── models/
│   ├── weights/
│   │   └── roadsafe_yolov8n.pt   # Active CPU-friendly trained model (6.16 MB, 5 classes)
│   └── model_config/             # YAML detection, rule, threshold & risk configs
│
├── scripts/                      # Dataset prep, benchmarks, sample generators & validation
├── docs/                         # Technical, methodology, audit & test reports
├── utils/                        # File manager & media/model validators
└── tests/                        # 19 pytest modules (101 automated tests)
```

---

## 6. Installation Instructions (Windows)

### Prerequisites

- **Windows 10 / 11 (64-bit)**
- **Python 3.11 (64-bit)** recommended for reliable pre-built wheels across PyTorch, Ultralytics YOLO, OpenCV, NumPy, Pandas, and Streamlit.
- **8–16 GB RAM** (no dedicated GPU required).

### Step 1: Clone or Open the Project Root

```powershell
git clone https://github.com/kanishka-987/RoadSafe-AI.git
Set-Location "RoadSafe-AI"
```

### Step 2: Create and Activate a Virtual Environment

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution, allow local scripts for the current user:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### Step 3: Upgrade `pip` and Install CPU-Only Dependencies

Install **CPU-only PyTorch** first to avoid downloading multi-GB CUDA libraries:

```powershell
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### Step 4: (Optional) Configure Local Environment Overrides

Copy `.env.example` to `.env` if you want to customise thresholds, paths, or video frame caps without modifying source code:

```powershell
Copy-Item .env.example .env
```

---

## 7. Running the Application

With the virtual environment activated:

```powershell
streamlit run app.py
```

By default, Streamlit opens in your browser at `http://localhost:8501`.

---

## 8. Running Tests & Validation

With the virtual environment activated:

```powershell
# Run full automated test suite (101 tests)
python -m pytest -v -W default

# Check dependency consistency
pip check

# Run the 4 controlled synthetic demos & CPU-only benchmarks
python scripts/run_validation_suite.py
```

Validation artifacts are written under `outputs/validation/` without modifying existing inspection history or local SQLite databases.

### Quick Demonstration Flow

1. Launch `streamlit run app.py`.
2. Explore **Overview** (live zero-fabrication database metrics).
3. Use **New Inspection** or open individual analysis pages (**Traffic Sign Detection**, **Sign Visibility & Condition**, **Obstruction Analysis**, **Missing Sign Assessment**, **Warning Distance Assessment**, **Risk Assessment**).
4. Load any of the **10 curated synthetic demo clips** under `data/sample/` (see [data/sample/SAMPLE_VIDEO_CATALOG.md](data/sample/SAMPLE_VIDEO_CATALOG.md)) — watermarked as *SYNTHETIC DEMONSTRATION DATA*.
5. Record inspector verification (`YES`/`NO`/Pending), save the inspection, and export the ReportLab PDF and CSV reports from **Inspection Reports**.

---

## 9. Implementation Status

| Module | Component | Status | Notes |
|---|---|---|---|
| 1 | Project Foundation & Environment | **Implemented** | Config, schema, validators, dashboard shell, tests |
| 2 | Traffic Sign Detection | **Implemented** | Active `roadsafe_yolov8n.pt` (5/12 classes trained), multi-scale/tiled/horizon modes, COCO guard |
| 3 | Video Frame Processing | **Implemented** | Streaming OpenCV sampling, quality checks, YOLO integration, optional IoU tracking |
| 4 | Visibility & Condition Assessment | **Implemented** | Explainable ROI metrics, fading/blur/contrast/lighting heuristics (no trained damage classifier) |
| 5 | Obstruction Identification | **Implemented** | Spatial overlap/boundary, HSV+ExG foliage proxy, temporal checks, annotated evidence |
| 6 | Missing Sign Inventory Check | **Implemented** | CSV/JSON inventory, readable UI, coverage safeguards, AI Inspection Conclusion states |
| 7 | Warning Distance Adequacy | **Implemented** | Simulation GT, calibrated monocular, stereo, GPS/IMU, sign-hazard association |
| 8 | Risk Prioritisation | **Implemented** | Deterministic scoring (severity vs confidence), conditional actions, audit log |
| 9–10 | Dashboard, Reporting, History & Mapping | **Implemented** | 12-page light UI, SQLite v2 DB, inspector verification, 6-section PDF, CSV exports, PyDeck map |
| 11 | Integration, Optimisation & Final Validation | **Implemented** | Lazy preview & fast YAML config loader, `101/101` Pytest passing, `pip check` clean |

---

## 10. Active Model & Dataset Attribution

### Active Model (`models/weights/roadsafe_yolov8n.pt`)
- **Size:** `6.16 MB` (Ultralytics YOLOv8n, `detect`, CPU-compatible)
- **Trained Classes (`5` of `12` configured YAML classes):** `sharp_curve`, `steep_descent`, `uneven_road`, `speed_limit`, `no_overtaking`
- **Verified Held-Out Real Test Metrics** (`47` images × `1920×1080`, `53` GT boxes, `IoU=0.50`):
  - **Default `Multi-Scale (416 + 800)` @ `conf=0.35`:** Precision `0.735`, Recall `0.679`, **F1 `0.706`**, Distant `14/26 (54%)`, Medium `16/19 (84%)`, Nearby `6/8 (75%)`, `13` FP, avg CPU `126.6 ms`
  - **High-Recall `Multi-Scale (416 + 800)` @ `conf=0.25`:** Precision `0.609`, **Recall `0.736`**, F1 `0.667`, Distant `17/26 (65%)`, `mAP@50=0.422`, `mAP@50-95=0.174`

### Source Dataset & Licence (Raw Images Excluded from Git)
- **Dataset:** `Boggartfly/Indian-Expressway-Traffic-Sign-Dataset` (real Mumbai–Pune Expressway Garmin dashcam frames)
- **Licence:** **MIT License** — *Copyright (c) 2024 Parth Sane and Vivek Joshi*
- **Note:** Raw ZIP archives (`>100 MB`) and full training splits are excluded from Git via `.gitignore`. To reproduce training locally, download the dataset archive from `https://github.com/Boggartfly/Indian-Expressway-Traffic-Sign-Dataset`, extract under `data/raw/indian_expressway/`, and run:
  ```powershell
  python scripts/prepare_indian_expressway.py
  python scripts/prepare_occluded_aug.py
  ```

---

## 11. Python API Quick Examples

### Traffic Sign Detection
```python
from pathlib import Path
from modules.detection import create_detector

detector = create_detector(
    weights_path=Path("models/weights/roadsafe_yolov8n.pt"),
    confidence_threshold=0.35,
    device="cpu",
)
result = detector.detect_image(Path("data/sample/road.jpg"), multiscale=True)
result.export_json(Path("outputs/detections/road.json"))
```

### Video Processing
```python
from pathlib import Path
from modules.video_processing import FrameSamplingConfig, process_road_video

config = FrameSamplingConfig(
    sampling_mode="fps",
    target_fps=1.0,
    max_frames=120,
    resize_max_width=960,
    batch_size=4,
)
result = process_road_video(
    video_path=Path("data/sample/obstruction_analysis/obstruction_tree_branches.mp4"),
    sampling_config=config,
    enable_tracking=True,
)
print(result.status, result.frames_extracted, result.unique_track_count)
```

### Visibility & Condition Assessment
```python
from modules.visibility import assess_detection_result, assess_video_inspection

assessments = assess_detection_result(image_bgr, detection_result)
report = assess_video_inspection(video_inspection_result)
```

See the methodology docs under [docs/](docs/) for Obstruction (`OBSTRUCTION_METHODOLOGY.md`), Missing Sign (`MISSING_SIGN_METHODOLOGY.md`), Warning Distance (`DISTANCE_METHODOLOGY.md`), Risk (`RISK_FRAMEWORK.md`), and Reporting/Database (`REPORTING_AND_DATABASE.md`).

---

## 12. Known Limitations

- **5 of 12 configured sign classes trained:** `narrow_bridge`, `road_narrows`, `slippery_road`, `pedestrian_crossing`, `school_ahead`, `crossroad`, and `no_entry` currently have `0` local training samples; `steep_descent` has limited samples (`5` train / `1` val / `1` test boxes).
- **No trained damage classifier or auxiliary obstruction segmentation model bundled:** Visibility, fading, and obstruction assessments use explainable OpenCV/NumPy heuristics and 2D spatial overlap proxies.
- **IoU tracking disclaimer:** Module 3's optional tracker links same-class boxes using bounding-box overlap (IoU) without visual appearance embeddings and cannot guarantee physical identity across occlusion or large frame gaps.
- **Demo warning-distance thresholds (`120.0 m`):** Illustrative demo placeholders (`is_verified_standard: false`), not official IRC/MoRTH compliance standards.
- **Synthetic demo videos:** The 10 bundled clips under `data/sample/` are synthetic demonstration media, not real-world dashcam footage.
- **Distance estimation:** Reliable metric distances require simulation ground truth, validated camera calibration, stereo baseline, or verified GPS/IMU inputs — never pixel counts alone.
- **Video codec support:** Depends on OpenCV/FFmpeg backend support available on the host OS.
