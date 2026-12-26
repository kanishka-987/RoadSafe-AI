# RoadSafe AI — Final Technical Report

**Project:** RoadSafe AI – Intelligent Road Signage and Driver Safety Assessment System  
**Version:** `v1.1.0` (Modules 1–11 Integrated & Validated)  
**Target Environment:** Windows 10/11 (64-bit), CPU-only, 8–16 GB RAM  
**Report Date:** 2026-12-26

---

## 1. Executive Summary & Project Overview

RoadSafe AI is a modular, computer-vision-based **road infrastructure inspection platform** built for highway inspection teams, road infrastructure authorities, and construction contractors. Unlike turn-by-turn navigation apps, it transforms dashcam images and videos into structured, evidence-backed signage audit records—covering detection, video sampling, visual quality, obstruction, missing-sign inventory checks, warning-distance adequacy, transparent risk prioritisation, ReportLab PDF reporting, CSV exports, SQLite persistence, and GPS mapping.

All **9 software modules (10 implementation phases)** are implemented, integrated inside a **12-page Streamlit inspector dashboard**, and audited through **Module 11** final integration, controlled synthetic demonstrations, CPU-only benchmarking, security checks, and automated regression testing (**81/81 tests passing**).

> **Honesty & Readiness Notice:** No trained Indian traffic-sign YOLO weights (`.pt`/`.onnx`) or labelled road datasets are bundled in this workspace. All accuracy metrics for real-world detection, physical damage, and obstruction are intentionally **unreported (N/A)** until validated weights and labelled real-road test sets are provided.

---

## 2. Problem Statement

Manual road-signage audits across highways and construction corridors are slow, subjective, and difficult to document consistently at scale. Faded, damaged, obstructed, misplaced, or missing warning signs reduce driver reaction time and elevate hazard exposure. Field teams need a lightweight, reproducible, CPU-compatible software workflow that links raw inspection imagery to explainable, auditable maintenance findings.

---

## 3. Objectives

1. Detect multiple IRC:67-aligned Indian traffic-sign categories using lightweight CPU-friendly YOLO weights while rejecting incompatible generic COCO models.
2. Stream and sample road inspection videos efficiently on CPU without exhausting RAM.
3. Measure explainable sign visibility and image-quality metrics without claiming unvalidated physical-damage accuracy.
4. Detect candidate sign obstructions using spatial geometry, foliage mask intrusion, and an optional auxiliary detector interface.
5. Flag potentially missing signage by comparing verified inventory and road context against multi-frame coverage evidence.
6. Compute warning-sign-to-hazard advance distances strictly from valid metric sources (simulation ground truth, calibrated monocular, stereo, GPS/IMU) and never label pixels as metres.
7. Prioritise inspection findings deterministically while separating deficiency severity from model confidence.
8. Persist inspection records, evidence, audit trails, PDF/CSV reports, and optional GPS coordinates safely across restarts.

---

## 4. Technical Novelty

- **Anti-fabrication engineering:** Rejects generic COCO models (`IncompatibleModelError`), refuses to mock detections when weights are absent, marks synthetic fixtures clearly, labels uncalibrated distances strictly in `px`, and flags unverified distance references explicitly.
- **Severity vs. confidence separation:** Module 8 computes deterministic inspection-urgency scores without conflating detection confidence with road-hazard severity or fabricating crash probabilities.
- **Evidence-first multi-module safeguards:** Missing-sign checks enforce multi-frame coverage, confidence, and inventory-freshness guards; obstruction checks distinguish nearby objects from true overlap and account for enclosing-box depth ambiguity.
- **Immutable inspector auditability:** Original AI priorities and module findings cannot be silently overwritten; overrides and verifications are logged in append-only JSONL history.

---

## 5. System Architecture

```text
Road Image / Video / Optional Inventory CSV/JSON / Optional GPS
        │
        ▼
[Module 1] Config, Validators & Safe File Manager
        │
        ├──► [Module 2] Multi-Class Traffic Sign Detection (Ultralytics YOLO, CPU)
        │          │
        │          ▼
        ├──► [Module 3] Streaming Video Processor & Conservative IoU Tracker
        │          │
        │          ├──► [Module 4] Visibility & Condition Metrics (OpenCV / NumPy)
        │          ├──► [Module 5] Obstruction Detection (Spatial + HSV/ExG Foliage)
        │          ├──► [Module 6] Missing-Sign Intelligence (Inventory + Rules)
        │          └──► [Module 7] Warning-Distance Assessment (GT/Mono/Stereo/GPS)
        │                       │
        │                       ▼
        └──► [Module 8] Explainable Risk Prioritisation & Audit Log
                                │
                                ▼
             [Modules 9–10] SQLite DB, SHA-256 Evidence, PDF/CSV Reports,
                            PyDeck Map & 12-Page Streamlit Inspector Dashboard
```

### Module 11 Optimisation Applied
- Added safe `@st.cache_resource` detector caching (`load_cached_detector` in `dashboard/components/views.py`, keyed by resolved path, `st_mtime_ns`, and device) reused by both `Traffic Sign Detection` and `New Road Inspection`. Missing or incompatible weights are never cached.
- Fixed video-inspection integration parity in `dashboard/components/workspace_views.py` so serialized `visibility` and `obstruction` lists are saved alongside report paths, ensuring complete CSV/PDF exports for both image and video workflows.
- Hardened uploaded inventory file writes in `New Road Inspection` via `safe_output_path(...)` against path traversal.

---

## 6. Technology Stack

Verified inside `.venv/` (`Python 3.11.9`, Windows 10/11 64-bit, `pip check`: `No broken requirements found.`):

| Layer | Technology / Library | Installed Version |
|---|---|---|
| Core Language | Python | `3.11.9` |
| Deep Learning (CPU) | PyTorch / TorchVision | `2.16.0+cpu` / `0.29.2+cpu` |
| Object Detection | Ultralytics YOLO | `8.4.257` |
| Computer Vision | OpenCV / Pillow | `4.14.0.94` / `12.3.0` |
| Numerical & Data | NumPy / Pandas | `2.4.6` / `2.3.3` |
| Dashboard & Charts | Streamlit / Plotly / PyDeck | `1.69.0` / `6.9.0` / `0.9.4` |
| PDF Reporting | ReportLab | `4.5.1` |
| Persistence | SQLite 3 (stdlib) + JSON/JSONL | built-in |
| Testing | Pytest | `9.2.0` |

---

## 7. Module Descriptions

| Module | Package | Key Capabilities |
|---|---|---|
| **Module 1** | `config/`, `utils/`, `app.py` | Centralised `AppSettings` + `.env` loader, IRC:67-aligned taxonomy, image/video/weight validators, auto-created safe directory tree. |
| **Module 2** | `modules/detection/` | CPU YOLO detector, COCO rejection guard, bbox clamping, small-object tagging, COCO/VOC converters, leakage-free splitter, trainer, evaluation metrics. |
| **Module 3** | `modules/video_processing/` | Streaming `cv2.VideoCapture` + `cap.grab()`, magic-byte container pre-check, interval/FPS/time sampling, quality checks, IoU tracker (`SignTrackManager`), evidence export. |
| **Module 4** | `modules/visibility/` | Brightness, RMS/P95–P5 contrast, Laplacian blur, normalised Sobel Tenengrad, Canny edge density, Immerkaer noise, HSV saturation, illumination/backlighting/haze, temporal best-frame selection. |
| **Module 5** | `modules/obstruction/` | Geometric overlap/edge-crossing checks, depth-ambiguity guard, HSV+ExG foliage mask (skips green informatory signs), optional auxiliary detector interface, temporal validation. |
| **Module 6** | `modules/missing_sign/` | CSV/JSON inventory loader/validator, configurable context rule engine, coverage/confidence/freshness safeguards, sample-data warning flags, append-only verification log. |
| **Module 7** | `modules/distance_assessment/` | Exact simulation GT, calibrated monocular ground-plane & known-height, stereo depth, GPS Haversine + timestamp alignment, strict `px` isolation, schematic renderer. |
| **Module 8** | `modules/risk_assessment/` | Deterministic `priority_score = severity_score * (0.75 + 0.25 * evidence_reliability)`, cross-module conflict notes, conditional action library, immutable AI priority & audit log. |
| **Modules 9–10** | `modules/reporting/`, `dashboard/` | 12-page Streamlit UI, SQLite schema v1 (`schema_migrations`), non-destructive JSON migration, SHA-256 deduplicated evidence manager, 6-section ReportLab PDF, 6 CSV exports, PyDeck map. |

---

## 8. Dataset Sources & Licences

See [DATASET_EVALUATION.md](file:///c:/Users/nkvka/OneDrive/Desktop/RoadSafe%20AI/docs/DATASET_EVALUATION.md) for full details. Reviewed public candidates include:
- Indian Traffic Sign Dataset (ITSD) variants
- Indian Expressway & DataCluster sign collections
- Roboflow Universe traffic-sign datasets (verify per-dataset CC BY 4.0 terms)
- Mapillary Traffic Sign Dataset (MTSD — large; check licence and storage before download)

**Current Workspace Dataset Status:** `data/traffic_signs/` contains the validated directory scaffold and `dataset.yaml` with **0 staged images**. Large downloads were intentionally withheld pending storage check and explicit user approval.

---

## 9. Model Details & Training Procedure

- **Active config:** `models/model_config/roadsafe_detection.yaml` (12 active initial classes + 12 extensible backlog classes).
- **Weights status:** `models/weights/` contains only `.gitkeep` (no trained Indian traffic-sign `.pt`/`.onnx` file currently staged).
- **Training command (when dataset is prepared):**
  ```powershell
  .\.venv\Scripts\python.exe -m modules.detection.dataset_prep init
  .\.venv\Scripts\python.exe -m modules.detection.dataset_prep split --images-dir data/traffic_signs/images --labels-dir data/traffic_signs/labels --train-ratio 0.70 --val-ratio 0.15 --test-ratio 0.15
  .\.venv\Scripts\python.exe -m modules.detection.trainer --model yolov8n.pt --epochs 50 --batch 8 --imgsz 640 --device cpu --promote-to models/weights/roadsafe_yolov8n.pt
  ```
- Existing weights are never overwritten unless `--overwrite-weights` is passed explicitly.

---

## 10. Installation & Execution (Windows)

```powershell
Set-Location "c:\Users\nkvka\OneDrive\Desktop\RoadSafe AI"
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\streamlit.exe run app.py
```

Validation and test commands:

```powershell
.\.venv\Scripts\python.exe scripts/run_validation_suite.py
.\.venv\Scripts\python.exe -m pytest -v -W default
```

---

## 11. Testing, Evaluation & CPU Performance Results

### 11.1 Automated Regression & Validation
- **Pytest suite:** **81 passed, 0 failed, 0 warnings** (`27.00s`).
- **Controlled synthetic demonstrations:** **4/4 passed** (details in [FINAL_TEST_REPORT.md](file:///c:/Users/nkvka/OneDrive/Desktop/RoadSafe%20AI/docs/FINAL_TEST_REPORT.md)).
- **Live Streamlit health probe (`port 8520`):** `HEALTH: ok`, `HTML_BYTES: 2943`, startup `10.25s` under concurrent pytest CPU load (`6.10s` standalone baseline).

### 11.2 Model Accuracy Metrics
- **Traffic-sign YOLO detector (precision, recall, F1, mAP50, mAP50-95, confusion matrix):** **N/A** — no trained Indian traffic-sign weights or labelled held-out test set staged.
- **Real-road visibility & obstruction classifiers:** **N/A** — heuristic OpenCV/NumPy pipelines verified on controlled synthetic fixtures only; no labelled real-road benchmark staged.
- **Distance assessment (simulation GT / analytical monocular check):** `0.0 m` error on synthetic ground-truth (`80.0 m` vs `80.0 m`) and `0.000 m` error on analytical horizontal-pitch monocular ray (`30.0 m` vs `30.0 m`). Real-world camera calibration error remains unmeasured without a calibrated rig.

### 11.3 CPU-Only Performance Benchmarks (`outputs/validation/performance_benchmarks.json`)

| Metric | Measured Value | Notes |
|---|---|---|
| Model loading time | `N/A` | No trained `.pt`/`.onnx` weights staged |
| YOLO single-image inference | `N/A` | No trained `.pt`/`.onnx` weights staged |
| Synthetic CV pipeline (validation + visibility + obstruction + risk) | **15.66 ms** | 640×480 BGR image, CPU |
| 720p@30fps 90-frame video extraction | **0.641 s** (`14.05` extracted FPS) | `9` sampled frames, interval `10`, resize max `960 px` |
| Peak Python heap during streaming video extraction | **16.99 MB** | Bounded via `tracemalloc` |
| ReportLab 6-section PDF generation | **33.24 ms** (`5,970 bytes`) | With GPS, risk, visibility & obstruction sections |
| SQLite batch insert (20 records) | **534.17 ms** (`26.71 ms/record`) | Isolated temp DB |
| SQLite list query (20 records) | **8.62 ms** | Isolated temp DB |

---

## 12. Security & Data Integrity Audit

- **File upload validation:** Extension allowlists, size checks, Pillow image decode verification, and FFmpeg container magic-byte pre-checks prevent malformed uploads and Windows FFmpeg handle crashes.
- **Path traversal protection:** `safe_output_path(...)` rejects `..`, absolute paths, and Windows drive-letter paths across PDF/CSV exports, evidence storage, and uploaded inventory files.
- **Overwrite prevention & transactions:** Duplicate inspection IDs raise `FileExistsError` by default; SQLite operations run inside commit/rollback transactions with foreign keys enabled.
- **Evidence deduplication:** SHA-256 content hashing avoids storing duplicate copies inside the same inspection folder.
- **Temporary cleanup:** `temporary_video_file` deletes staged temp copies immediately after processing.
- **Environment safety:** `.env` overrides remain untracked via `.gitignore`; no secrets are hardcoded or exposed in reports.

---

## 13. Known Limitations

1. **No bundled trained weights or dataset:** Live Indian traffic-sign detection requires placing validated custom YOLO weights into `models/weights/`.
2. **Heuristic visibility & obstruction models:** No trained physical-damage classifier or pole/banner segmentation model is bundled; flags are labelled as potential visual indicators requiring manual verification.
3. **IoU tracker identity limits:** Module 3 links same-class boxes via overlap without appearance embeddings and cannot guarantee physical identity across long occlusions or fast motion.
4. **Placeholder distance references:** `models/model_config/warning_distance_rules.yaml` marks entries `is_verified_standard: false`; official jurisdiction-specific standards (e.g., IRC:67) must be verified and configured before regulatory use.
5. **Sample inventory templates:** `data/inventory/sample_inventory.{csv,json}` are clearly marked sample records, not official road-authority inventories.

---

## 14. Future Enhancements

1. Stage and train on a licensed, curated Indian traffic-sign dataset covering all 17+ priority classes and report held-out test mAP/F1/confusion matrix.
2. Add lightweight segmentation/detection weights for poles, banners, parked vehicles, and surface-damage classification (cracking, peeling, rust).
3. Upgrade tracking with appearance embeddings (e.g., ByteTrack/DeepSORT CPU-light variants) for robust cross-occlusion identity.
4. Integrate real calibrated dashcam intrinsics + GPS/IMU logs (NMEA/GPX) for field-validated warning-distance checks.
5. Support official IRC:67 / authority-verified warning-distance tables and role-based authentication for multi-team deployments.
