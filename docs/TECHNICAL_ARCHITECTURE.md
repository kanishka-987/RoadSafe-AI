# RoadSafe AI — Technical Architecture (`v1.1.0`)

## 1. Architectural Principles

- **Strict separation of concerns:** Configuration (`config/`), reusable utilities (`utils/`), independent domain packages (`modules/`), and Streamlit presentation (`dashboard/`, `app.py`).
- **CPU-first efficiency:** Designed for Windows laptops with 8–16 GB RAM and no dedicated GPU (CPU-only PyTorch, streaming `cv2.VideoCapture` + `cap.grab()`, bounded `max_frames`, safe `@st.cache_resource` detector caching).
- **Zero-fabrication contract:** Generic COCO models are rejected (`IncompatibleModelError`); missing weights never emit fake detections; uncalibrated pixel distances stay labelled `px`; unverified distance standards default to `"Requires manual verification"`; inspection priorities represent urgency, never crash probabilities.

---

## 2. End-to-End Data Flow

```text
User Input (Road Image / Video / Inventory CSV-JSON / Optional GPS / Calibration)
        │
        ▼
[config/ & utils/] AppSettings (.env override) + Validation + Safe Directories
        │
        ├──► [Module 2] modules/detection/
        │       TrafficSignDetector (YOLO, COCO guard, bbox clamp, batch infer)
        │       │
        │       ▼
        ├──► [Module 3] modules/video_processing/
        │       Streaming frame sampling (interval / fps / time), quality checks,
        │       SignTrackManager (conservative IoU tracking), evidence frames
        │       │
        │       ├──► [Module 4] modules/visibility/
        │       │       ROI extraction, explainable OpenCV/NumPy metrics, temporal best frame
        │       ├──► [Module 5] modules/obstruction/
        │       │       Geometric overlap, HSV+ExG foliage mask, aux detector adapter
        │       ├──► [Module 6] modules/missing_sign/
        │       │       Inventory loader, context rules, coverage/freshness guards, audit JSONL
        │       └──► [Module 7] modules/distance_assessment/
        │               Sim GT, calibrated mono, stereo, GPS Haversine, uncertainty, schematic
        │                       │
        │                       ▼
        └──► [Module 8] modules/risk_assessment/
                Deterministic scoring (severity vs confidence), conflicts, audit JSONL
                                │
                                ▼
             [Modules 9–10] modules/reporting/ & dashboard/
                SQLite DB (v1 schema + safe migrations), SHA-256 evidence manager,
                ReportLab PDF, 6 CSV exports, PyDeck map, 12-page Streamlit UI
```

---

## 3. Package Inventory

| Package | Role | Key Entry Points |
|---|---|---|
| `config/` | Central settings & IRC:67-aligned taxonomy | `AppSettings`, `get_settings`, `SignCategory` |
| `utils/` | Safe directory management & media/weight validators | `ensure_required_directories`, `validate_image_bytes`, `validate_video_bytes` |
| `modules/detection/` | YOLO engine, dataset converters, splitter, trainer, eval | `TrafficSignDetector`, `create_detector`, `split_dataset_leakage_free` |
| `modules/video_processing/` | Streaming extraction, metadata, IoU tracking | `process_road_video`, `validate_video_file`, `SignTrackManager` |
| `modules/visibility/` | Image quality, fading heuristics & temporal review | `assess_sign_crop`, `assess_detection_result`, `assess_video_inspection` |
| `modules/obstruction/` | Spatial overlap, foliage mask & aux detector wrapper | `assess_sign_obstruction`, `assess_video_obstructions` |
| `modules/missing_sign/` | Inventory comparison, rule engine & verification log | `assess_missing_signs`, `load_inventory`, `record_verification_decision` |
| `modules/distance_assessment/` | Multi-method metric estimator & adequacy checker | `evaluate_warning_adequacy`, `estimate_monocular_ground_plane_distance`, `estimate_gps_distance` |
| `modules/risk_assessment/` | Explainable triage scoring & override audit | `assess_inspection_risks`, `apply_inspector_feedback` |
| `modules/reporting/` | SQLite persistence, evidence dedup, PDF, CSV, map | `InspectionDatabase`, `generate_inspection_pdf`, `store_evidence_file`, `build_pydeck_map` |
| `dashboard/components/` | Theme CSS, sidebar, page views & cached detector helper | `layout.py`, `views.py`, `workspace_views.py` |

---

## 4. Storage Layout & Security Safeguards

- **SQLite database:** `outputs/reports/roadsafe_inspections.db` (`schema_migrations` v1, foreign keys enabled, explicit `UPDATE` on overwrite to preserve `evidence_files` and `report_references`).
- **JSON archive:** `outputs/reports/inspections/<inspection_id>.json` (atomic-safe save order: GPS validated → SQLite inserted → JSON written).
- **Evidence store:** `outputs/evidence/` with SHA-256 deduplication per inspection ID.
- **Path-traversal guard:** `safe_output_path(...)` rejects `..`, absolute paths, and Windows drive letters across exports, evidence copies, PDF saves, and uploaded inventories.
