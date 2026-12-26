# RoadSafe AI — Full Technical Audit Report

**Audit Date:** 2026-12-26  
**Project Version:** `v1.1.0` (Modules 1–11)  
**Backups Created Before Edits:** [outputs/audit_backups/](file:///c:/Users/nkvka/OneDrive/Desktop/RoadSafe%20AI/outputs/audit_backups/)  
**Regression Test Status:** **`81 passed in 27.24s`** (0 failed, 0 warnings) | `pip check`: `No broken requirements found.`

---

## 1. Project Scope & Data Protection Verification

- **83 Python files** scanned (excluding `.venv`, `__pycache__`, `.pytest_cache`).
- **8 YAML configs** parsed cleanly with zero schema errors.
- **No bare `except:`**, **no hardcoded user paths** (`C:\Users`), **no `TODO`/`FIXME`/`HACK` markers**, and **no unparameterized SQL user inputs**.
- **Existing assets preserved untouched:**
  - `outputs/reports/roadsafe_inspections.db` (`73,728 bytes`, schema v1, `6` tables, `0` user inspections)
  - `models/weights/` (empty — `.gitkeep` only)
  - `data/traffic_signs/` (`0` staged images — scaffold + `dataset.yaml` intact)
  - Pre-edit backups stored in [outputs/audit_backups/](file:///c:/Users/nkvka/OneDrive/Desktop/RoadSafe%20AI/outputs/audit_backups/) (`database.py.bak`, `workspace_views.py.bak`, `settings.py.bak`, `app.py.bak`, `test_e2e_integration.py.bak`).

---

## 2. Bugs Found, Reproduced & Fixed

| ID | Severity | Location | Finding | Fix Applied |
|---|---|---|---|---|
| **AUD-01** | **HIGH** | [database.py](file:///c:/Users/nkvka/OneDrive/Desktop/RoadSafe%20AI/modules/reporting/database.py) | `insert_inspection(..., allow_overwrite=True)` used `INSERT OR REPLACE INTO inspections`, which triggers `DELETE + INSERT` under `PRAGMA foreign_keys = ON` and **silently cascaded deletes across `evidence_files` and `report_references`** during status/comment updates. Reproduced: `report_references before=1, after_overwrite=0`. | Switched overwrite branch to explicit `UPDATE inspections SET ... WHERE inspection_id = ?`. Added regression test asserting both `report_references` and `evidence_files` survive status/comment updates. |
| **AUD-02** | **HIGH** | [workspace_views.py](file:///c:/Users/nkvka/OneDrive/Desktop/RoadSafe%20AI/dashboard/components/workspace_views.py) | `Step 7: Save Inspection` wrote JSON **before** validating/inserting into SQLite. Invalid GPS values (e.g., `lat=999`) caused JSON to persist while SQLite raised `ValueError`, blocking subsequent retry with `FileExistsError`. | Added upfront `validate_gps_pair(...)` check and ordered SQLite insert before JSON save so invalid GPS never leaves partial state. |
| **AUD-03** | **MEDIUM** | [workspace_views.py](file:///c:/Users/nkvka/OneDrive/Desktop/RoadSafe%20AI/dashboard/components/workspace_views.py) | `render_reports_page` built `pdf_path` directly from `chosen.inspection_id` without `safe_output_path(...)`. | Wrapped PDF filename with `sanitize_inspection_id(...)` and `safe_output_path(...)`. |
| **AUD-04** | **LOW** | [settings.py](file:///c:/Users/nkvka/OneDrive/Desktop/RoadSafe%20AI/config/settings.py), [app.py](file:///c:/Users/nkvka/OneDrive/Desktop/RoadSafe%20AI/app.py), [workspace_views.py](file:///c:/Users/nkvka/OneDrive/Desktop/RoadSafe%20AI/dashboard/components/workspace_views.py) | Stale metadata (`current_module` still said Module 10; `app.py` docstring said `v1.0.0` / `11-page`) and 2 unused imports left after detector caching (`TrafficSignDetector`, `CoverageSummary`). | Updated `current_module`, `app.py` docstring (`v1.1.0`, `12-page`), and removed both unused imports. |

---

## 3. Non-Blocking Technical Debt Documented (Not Changed to Avoid Churn)

1. **Legacy views retained for compatibility:** `render_overview_page`, `render_upload_page`, and `render_module_roadmap_page` remain in `dashboard/components/views.py` and package `__all__` exports, but are no longer routed by `app.py` (superseded by `workspace_views.py`).
2. **Duplicated helper:** `utc_now_iso()` is defined independently in 7 module files (`distance_assessment`, `missing_sign`, `obstruction`, `reporting`, `risk_assessment`, `video_processing`, `visibility`). Could be consolidated into `utils/` in a future refactor.
3. **Minor unused typing/utility imports (9 remaining):** `Tuple` (`detection/evaluation.py`, `distance_assessment/adequacy.py`, `missing_sign/rule_engine.py`, `obstruction/visualizer.py`), `Optional` (`distance_assessment/visualizer.py`, `reporting/mapping.py`, `reporting/storage.py`), `Path` (`obstruction/detector_adapter.py`), `pd` (`reporting/mapping.py`).
4. **JSON/SQLite dual storage:** `render_overview_dashboard_page`, `render_reports_page`, and `render_history_page` read primarily from JSON while `render_geographical_map_page` reads from SQLite (with additive JSON migration). A future release can unify reads on SQLite once legacy JSON support is retired.

---

## 4. Logic & Reliability Safeguards Verified (Runtime Execution)

| Safeguard | Verified Runtime Output | Status |
|---|---|---|
| Single-frame absence never flagged as missing | `uncertain_insufficient_footage` | **PASS** |
| Incomplete coverage never flagged as missing | `uncertain_insufficient_footage` | **PASS** |
| Low-confidence detection separated from missing | `requires_inspector_verification` | **PASS** |
| Pixel distance never converted to metres | `units="px"`, `measurement_type="pixel_distance"` | **PASS** |
| Invalid camera calibration rejected safely | `calibration_status="unvalidated"`, `distance_value=None` | **PASS** |
| Unverified warning-distance ref guarded | `Requires manual verification` (unless explicitly opted in) | **PASS** |
| Priority never presented as crash probability | Explicit disclaimer & severity/confidence separation verified in `engine.py` | **PASS** |
| Evidence preserved across overwrite/update | `report_references` & `evidence_files` intact (post **AUD-01** fix) | **PASS** |

---

## 5. AI Accuracy Evaluation Status

- **Traffic-sign YOLO detector:** **NOT EVALUATED (N/A)** — `models/weights/` contains no trained Indian traffic-sign weights (`.pt`/`.onnx`), and `data/traffic_signs/` contains `0` images. Precision, recall, F1, mAP50, mAP50-95, per-class metrics, and confusion matrix cannot be reported without labelled test data and trained weights.
- **Visibility & obstruction heuristics:** Verified on controlled synthetic fixtures only (`4/4` Module 11 scenarios pass); real-world FP/FN rates remain **N/A**.
- **Warning-distance estimator:** Exact `0.0 m` error on synthetic ground truth (`80.0 m`) and analytical monocular ray check (`30.0 m`); real camera-rig error remains **N/A**.

---

## 6. Performance, CPU & Memory Profile (Measured on Host Laptop)

| Metric | Measured Value | Notes |
|---|---|---|
| Host RAM | **7.69 GB total**, **0.72 GB available** (`90.7%` used) | Confirms tight RAM budget on target laptop |
| Logical CPUs / baseline load | **12 cores**, **16.7%** CPU | Windows 10/11 64-bit, Python `3.11.9` |
| Python RSS (all modules imported) | **259.1 MB** | Includes CPU PyTorch, OpenCV, Ultralytics, Streamlit |
| Standalone Streamlit cold startup (`port 8521`) | **13.14 s** | Health endpoint `ok`, HTML `2,943 bytes` (launcher stub RSS `4.5 MB`; slower startup reflects low free host RAM) |
| Synthetic CV pipeline (validate + vis + obs + risk) | **15.66 ms** | From `outputs/validation/performance_benchmarks.json` |
| 720p@30fps 90-frame video extraction | **0.641 s** (`14.05` FPS, **16.99 MB** peak heap) | Streaming `cap.grab()` keeps RAM bounded |
| ReportLab 6-section PDF generation | **33.24 ms** (`5,970 bytes`) | Includes GPS, risk, visibility, obstruction |
| SQLite 20-record batch insert / list query | **534.17 ms** / **8.62 ms** | Isolated temp DB |

---

## 7. Remaining Limitations & Recommendations

1. **Train and evaluate real traffic-sign weights** once dataset licensing/storage is approved (`docs/DATASET_EVALUATION.md`), then run `modules.detection.trainer` to generate genuine held-out test metrics (precision, recall, F1, mAP50, mAP50-95, confusion matrix).
2. **Add real-road labelled evaluation sets** for visibility/damage and obstruction false-positive/false-negative tuning.
3. **Replace placeholder references** in `models/model_config/warning_distance_rules.yaml` and sample inventories in `data/inventory/` with authority-verified standards before field deployment.
4. **Consolidate dual JSON/SQLite reads** onto SQLite and extract the shared `utc_now_iso()` helper in a future maintenance release.
5. **Memory tip:** On 8 GB RAM laptops, close heavy browser tabs or background apps during video processing to keep cold startup and batch runs snappy (`<6–7 s`).
