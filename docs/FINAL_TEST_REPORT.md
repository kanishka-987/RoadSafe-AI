# RoadSafe AI — Final Test & Validation Report

**Version:** `v1.1.0`  
**Execution Date:** 2026-12-26  
**Environment:** Windows 10/11 (64-bit), Python `3.11.9` (`.venv`), CPU-only  
**Validation Artifacts:** [outputs/validation/validation_summary.json](file:///c:/Users/nkvka/OneDrive/Desktop/RoadSafe%20AI/outputs/validation/validation_summary.json), [outputs/validation/performance_benchmarks.json](file:///c:/Users/nkvka/OneDrive/Desktop/RoadSafe%20AI/outputs/validation/performance_benchmarks.json)

---

## 1. Automated Regression Test Summary

Command executed:

```powershell
.\.venv\Scripts\python.exe -m pytest -v -W default
```

**Result:** **`81 passed in 27.00s` (0 failed, 0 skipped, 0 warnings)**  
**Dependency Check (`pip check`):** `No broken requirements found.`

| Test Suite | Tests | Status | Key Coverage |
|---|---|---|---|
| `tests/test_app.py` | 3 | PASS | Module registry, 12-page `AppTest` rendering, honest empty state |
| `tests/test_config.py` | 12 | PASS | `AppSettings`, `.env` precedence, invalid config guards, sign taxonomy |
| `tests/test_detection.py` | 10 | PASS | Config, missing weights, COCO rejection, clipping/IoU, leakage-free split, trainer safeguards |
| `tests/test_distance_assessment.py` | 5 | PASS | Simulation GT, monocular, stereo, GPS alignment, overrides, unverified/unavailable refs |
| `tests/test_e2e_integration.py` | 3 | PASS | Full 22-step E2E pipeline + restart, edge/security suite, 4 controlled demo scenarios |
| `tests/test_missing_sign.py` | 3 | PASS | Inventory CSV/JSON validation, 10 controlled missing-sign scenarios |
| `tests/test_module10.py` | 4 | PASS | SQLite persistence/migrations, SHA-256 dedup, path traversal, PDF/CSV, mapping |
| `tests/test_obstruction.py` | 5 | PASS | Nearby≠obstructed, partial/substantial, foliage crossing, depth ambiguity, temporal |
| `tests/test_reporting.py` | 2 | PASS | Storage duplicate guard, corrupt file skip, ReportLab PDF with/without evidence |
| `tests/test_risk_assessment.py` | 3 | PASS | Deterministic scoring, conflict detection, immutable AI priority & audit log |
| `tests/test_utils.py` | 16 | PASS | Auto-directory creation, safe save, image/video/weight validators |
| `tests/test_video_processing.py` | 7 | PASS | Metadata, sampling modes, quality checks, IoU tracking, bounded RAM, temp cleanup |
| `tests/test_visibility.py` | 4 | PASS | Clear vs degraded synthetic signs, invalid ROIs, temporal integration |
| **Total** | **81** | **PASS** | All existing + new Module 11 regression tests |

---

## 2. End-to-End 22-Step Workflow Verification

Verified automatically inside isolated `tmp_path` via `test_full_22_step_e2e_pipeline_and_restart_persistence` in [tests/test_e2e_integration.py](file:///c:/Users/nkvka/OneDrive/Desktop/RoadSafe%20AI/tests/test_e2e_integration.py) (uses clearly labelled **SYNTHETIC** fixtures and a stub YOLO detector strictly to verify interface wiring):

| Steps | Stage | Verified Outcome |
|---|---|---|
| 1–6 | Launch, metadata, image & video upload + validation | Valid synthetic PNG and 15-frame AVI accepted |
| 7–10 | Frame extraction, detection, bounding boxes, save observations | `3` frames extracted, `3` detections tracked |
| 11–12 | Sign condition & obstruction analysis | Visibility metrics computed; foliage flagged as `vegetation` |
| 13 | Missing-sign inventory comparison | `sharp_curve` → `observed`, `speed_limit` → `potentially_missing` |
| 14 | Distance assessment (simulation GT) | `80.0 m` vs `120.0 m` unverified demo ref → `Potentially inadequate` |
| 15–17 | Risk prioritisation + inspector override audit | Immutable `ai_priority` preserved; audit JSONL entry recorded |
| 18–20 | SQLite save, deduplicated evidence, PDF & CSV exports | Valid `%PDF` generated; all 5 tabular DataFrames non-empty; CSV saved |
| 21–22 | Simulated restart reload + GPS mapping | Fresh `InspectionDatabase` loads saved record; 1 valid GPS map point |

Live Streamlit HTTP health check (`port 8520`):
- **Output:** `HEALTH: ok | STARTUP_SEC: 10.25 | HTML_BYTES: 2943` (note: measured concurrently alongside pytest CPU load; standalone baseline was `6.10s`).

---

## 3. Controlled Demonstration Scenarios (SYNTHETIC)

Executed via `scripts/run_validation_suite.py`. All outputs are persisted under `outputs/validation/`.

> **Disclaimer:** Every scenario uses **SYNTHETIC** test fixtures to verify deterministic logic, explainability, and integration contracts. Passing synthetic scenarios does **not** prove real-world accuracy.

| Scenario | Ground Truth | Actual Output | Result |
|---|---|---|---|
| **1. Missing warning sign** | `sharp_curve` absent, `speed_limit` present across 10 good frames; verified fresh inventory | `sharp_curve`: `potentially_missing`, `speed_limit`: `observed`, verified as `confirmed_deficiency` (1 audit entry), 1 Critical risk finding | **PASS** |
| **2. Obstructed warning sign** | Clear sign unobstructed; foliage-covered sign obstructed by `vegetation` | Clear: `no_obstruction_detected` (`0.0`); Foliage: `substantial_obstruction` (`vegetation`, `0.6424` overlap), evidence PNG saved, 1 Critical risk finding | **PASS** |
| **3. Insufficient warning distance** | Exact sign-to-hazard `80.0 m`; analytical monocular ray check `30.0 m` | GT distance: `80.0 m` (`±0.0 m`) → `Potentially inadequate` vs `120.0 m` `[UNVERIFIED DEMO ASSUMPTION]`; monocular check: `30.0 m` (`0.0 m` error); schematic PNG saved | **PASS** |
| **4. Poor environmental visibility** | `clear` (no concern), `dark_low_light`, `blurred`, `low_contrast_hazy`, `overexposed_glare` (all flagged) | 5/5 matched expected concern status; `model_prediction_used: false` for all; comparison strip PNG & CSV saved; 4 risk findings generated | **PASS** |

---

## 4. Failure, Edge-Case & Security Test Results

| Case | Expected Behaviour | Result |
|---|---|---|
| Missing model weights (direct & cached helper) | Raises `ModelNotFoundError`; never caches missing path | **PASS** |
| Generic COCO model (`yolov8n` class names) | Raises `IncompatibleModelError` | **PASS** |
| Corrupt image bytes | Rejected safely by `validate_image_bytes` | **PASS** |
| Corrupt video / garbage bytes | Rejected via magic-byte pre-check (no FFmpeg crash) | **PASS** |
| Unsupported video format (`.txt`) | Rejected safely | **PASS** |
| Zero-frame video | Raises `InvalidVideoError` | **PASS** |
| Malformed inventory CSV | Raises `InventoryValidationError` | **PASS** |
| Uncalibrated pixel distance | Returns `units="px"` (never metres) | **PASS** |
| Missing GPS coordinates | Excluded from map; surfaced under `"Location not available"` | **PASS** |
| Path traversal (`../`, `C:\...`, `/etc/passwd`) | Rejected with `ValueError` by `safe_output_path` | **PASS** |
| Duplicate inspection ID | Raises `FileExistsError` by default | **PASS** |
| Missing evidence PNG during PDF build | PDF builds cleanly without crashing | **PASS** |

---

## 5. CPU-Only Performance Benchmarks

Measured on `Windows-10-10.0.26300-SP0`, Python `3.11.9`, CPU-only:

| Operation | Measured Result |
|---|---|
| Model loading time | `N/A — no trained Indian traffic-sign weights staged` |
| YOLO single-image inference | `N/A — no trained Indian traffic-sign weights staged` |
| Single-image synthetic CV pipeline (validate + visibility + obstruction + risk) | `15.66 ms` |
| 720p@30fps 90-frame video extraction (`interval=10`, max width `960 px`) | `0.641 s` (`14.05` extracted FPS, `16.99 MB` peak Python heap) |
| ReportLab 6-section PDF generation | `33.24 ms` (`5,970 bytes`) |
| SQLite batch insert (`20` records) | `534.17 ms` (`26.71 ms/record`) |
| SQLite list query (`20` records) | `8.62 ms` |

---

## 6. Issues Found & Fixed During Module 11

1. **Video inspection export parity bug (`dashboard/components/workspace_views.py`):** Video workflows previously stored only `visibility_report`/`obstruction_report` file paths without serialized `visibility`/`obstruction` lists in `module_outputs`, leaving CSV exports incomplete for video inspections. Fixed to persist both paths and structured lists.
2. **Inventory upload filename sanitization (`dashboard/components/workspace_views.py`):** Wrapped `inv_file.name` with `safe_output_path(...)` to prevent path traversal on uploaded inventory files.
3. **Repeated model reload overhead (`dashboard/components/views.py` & `workspace_views.py`):** Added safe `load_cached_detector(...)` using `@st.cache_resource` keyed by resolved path, `st_mtime_ns`, and device (never caches missing/invalid files or isolated test settings).
4. **Validation script/test signature fixes:** Updated `scripts/run_validation_suite.py` (monocular kwarg order, `measured_quality` / `condition_observation`, `substantial_obstruction` enum, raw docstring) and `tests/test_e2e_integration.py` (`_StubBoxes` `__len__`, `store_evidence_file` signature, isolated `tmp_path` video output).

---

## 7. Honest Gaps & Unvalidated Items

- Real-world YOLO traffic-sign detection accuracy (precision, recall, F1, mAP50, mAP50-95, confusion matrix) is **NOT validated** because no trained weights or labelled Indian traffic-sign dataset are currently staged.
- Real-road visibility/fading/damage and obstruction false-positive/false-negative rates are **NOT validated** without a manually labelled real-road evaluation set.
- Real camera-rig calibration error and official regulatory warning-distance compliance (e.g., verified IRC:67 values) remain **pending real calibration data and verified engineering tables**.
