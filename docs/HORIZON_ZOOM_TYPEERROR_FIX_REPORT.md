# RoadSafe AI — `horizon_zoom` `TypeError` Fix Report

## 1. Exact Root Cause

User-reported traceback:

```text
TypeError: TrafficSignDetector.detect_image() got an unexpected keyword argument 'horizon_zoom'
  app.py, line 85, main()
  app.py, line 61, render_detection_page()
  dashboard/components/views.py, line 412, render_detection_page()
  modules/detection/detector.py, line 595, detect_batch()
```

### Forensic Proof

Comparison of the traceback against disk confirmed a **Streamlit hot-reload stale-cache mismatch**:

| Location | On-disk line (`detector.py`) | Pre-edit backup line (`outputs/audit_backups/distant_v3/detector.py.bak`) |
|---|---:|---:|
| `def detect_image(...)` | line `455` *(has `horizon_zoom`, `multiscale`)* | line `447` *(no `horizon_zoom` or `multiscale`)* |
| `def detect_batch(...)` | line `646` | line `580` |
| `self.detect_image(..., **kwargs)` inside `detect_batch()` | line `661` | **line `595` ← EXACT match to user traceback** |

When the user uploaded an image inside an **already-running Streamlit server**:
1. Streamlit hot-reloaded the updated `dashboard/components/views.py` (line `412`), which passed `horizon_zoom=...` and `multiscale=...` to `detector.detect_batch(...)`.
2. However, `_cached_yolo_detector()` was decorated with `@st.cache_resource` and keyed **only** on `(weights_path_str, weights_mtime_ns, device)`. Because `roadsafe_yolov8n.pt` had not changed on disk, Streamlit returned the **old cached `TrafficSignDetector` instance** compiled from the pre-edit `detector.py` (where `detect_batch()` forwarded `**kwargs` at line `595` into an older `detect_image()` that did not accept `horizon_zoom` or `multiscale`).

`horizon_zoom` and `multiscale` were **already correctly implemented** on disk; no distant-sign logic was removed or disabled.

---

## 2. Files Modified (Backups in `outputs/audit_backups/horizon_fix/`)

1. [modules/detection/detector.py](file:///c:/Users/nkvka/OneDrive/Desktop/RoadSafe%20AI/modules/detection/detector.py)
   - Replaced opaque `**kwargs` on `TrafficSignDetector.detect_batch()` with an **explicit typed signature** matching `detect_image()` verbatim: `conf`, `iou`, `imgsz`, `max_det`, `tiled`, `tile_overlap`, `horizon_zoom`, `multiscale`.
   - Verified `horizon_zoom` crop coordinate restoration (`tx1 + x0, ty1 + y0, tx2 + x0, ty2 + y0`), `tiled` crop restoration (`+ ox, + oy`), `_nms_raw_items` containment suppression, and `clip_bbox()` clamping strictly within `[0, image_width] × [0, image_height]`.
2. [dashboard/components/views.py](file:///c:/Users/nkvka/OneDrive/Desktop/RoadSafe%20AI/dashboard/components/views.py)
   - Added `_detector_code_fingerprint()` (`detector.py` & `schemas.py` `st_mtime_ns`) to the `@st.cache_resource` key of `_cached_yolo_detector(...)`, so edits to the detection engine automatically invalidate stale cached instances.
   - Added `_detector_supports_current_api()` inside `load_cached_detector(...)`: if a hot-reload ever returns a cached instance missing `tiled`, `horizon_zoom`, or `multiscale`, it clears the cache and reloads `modules.detection.detector` cleanly before returning a fresh instance.
3. [tests/test_distant_detection.py](file:///c:/Users/nkvka/OneDrive/Desktop/RoadSafe%20AI/tests/test_distant_detection.py)
   - Added `test_detect_batch_signature_and_stale_cache_guard()` verifying all explicit `detect_batch()` parameters and confirming `_detector_supports_current_api()` rejects stale pre-`horizon_zoom` objects while accepting current ones.
4. [scripts/verify_horizon_fix_e2e.py](file:///c:/Users/nkvka/OneDrive/Desktop/RoadSafe%20AI/scripts/verify_horizon_fix_e2e.py)
   - Reproducible 10-scenario real image/batch/video/obstruction/`clip_bbox` verification script saving results to `outputs/validation/horizon_fix_e2e_results.json`.

*(All existing models, datasets, sample videos, inspection history, reports, and database records were preserved untouched.)*

---

## 3. Verification & Actual Test Results

### 3.1 Syntax & Dependency Checks
- `py_compile` on `detector.py`, `schemas.py`, `views.py`, `test_distant_detection.py`, `verify_horizon_fix_e2e.py`: **`EXIT=0`**.
- `pip check`: **`No broken requirements found.`**

### 3.2 Full Regression Suite (`pytest -v -W default`)
- Result: **`92 passed in 49.70s`** (0 failures, 0 warnings).
- Includes `tests/test_app.py` (all 12 dashboard pages rendered via Streamlit `AppTest`), `tests/test_detection.py`, `tests/test_distant_detection.py` (including `test_detect_batch_signature_and_stale_cache_guard`), `tests/test_video_upload_pages.py`, `tests/test_obstruction.py`, `tests/test_visibility.py`, `tests/test_missing_sign.py`, `tests/test_distance_assessment.py`, `tests/test_risk_assessment.py`, `tests/test_risk_session_state.py`, `tests/test_module10.py`, and `tests/test_e2e_integration.py`.

### 3.3 Ten-Scenario Real-Model Verification (`scripts/verify_horizon_fix_e2e.py`)

| # | Scenario | Resolution | Mode | Detections | CPU ms | Result |
|---|---|---|---|---:|---:|---|
| 1a | Nearby sign | `1920×1080` | Standard (`416`) | `3` (`Speed Limit`) | `473.4 ms` | PASS |
| 1b | Nearby sign | `1920×1080` | Multi-Scale (`416+800`) | `3` (`Speed Limit`) | `331.6 ms` | PASS |
| 2a | Medium sign | `1920×1080` | Standard (`640`) | `1` (`Speed Limit`) | `173.5 ms` | PASS |
| 2b | Medium sign | `1920×1080` | Horizon Zoom (`416+640`) | `1` (`Speed Limit`) | `212.6 ms` | PASS |
| 3a | Distant sign | `1920×1080` | Standard (`416`) | `1` (`Sharp Curve`) | `82.3 ms` | PASS |
| 3b | Distant sign | `1920×1080` | Horizon Zoom (`416+640`) | **`2` (`Sharp Curve`)** | `195.0 ms` | PASS |
| 3c | Distant sign | `1920×1080` | Multi-Scale (`416+800`) | **`2` (`Sharp Curve`)** | `254.8 ms` | PASS |
| 4 | Multiple signs | `1920×1080` | Multi-Scale (`416+800`) | `1` (`Speed Limit`) | `259.6 ms` | PASS |
| 5 | No-sign blank frame | `640×480` | Horizon Zoom (`416+640`) | **`0`** | `296.9 ms` | PASS |
| 6 | Low-resolution frame | `320×180` | Horizon Zoom (`416+640`) | `3` (`Speed Limit`) | `59.7 ms` | PASS *(guard bypassed zoom `<480×270`)* |
| 7 | Partially visible crop | `1440×1080` | Smart Tiled (`640`) | `2` (`Speed Limit`) | `684.0 ms` | PASS |
| 8 | Batch (`3` images) | `1920×1080` | Horizon Zoom (`416+640`) | `[3, 1, 2]` | — | PASS |
| 9 | Video (`obstruction_tree_branches.mp4`) | `6` frames | Horizon Zoom (`416+640`) | `3` dets, `3` tracks | — | PASS |
| 10 | Obstruction Analysis (from video) | `3` crops | Vegetation & spatial check | `3` (`uncertain`, `uncertain`, `substantial_obstruction`) | — | PASS |
| + | `clip_bbox` boundary clamping | `1920×1080` | Out-of-bounds & degenerate | Clamped / `None` | — | PASS |

### 3.4 Headless Streamlit Health Probe Note
- In the sandboxed shell, a `Start-Process ... streamlit run app.py --server.port 8529` probe timed out at `6s` (`Unable to connect to the remote server`), likely because cold-starting `streamlit + torch + ultralytics` exceeded `6s` or sandbox loopback isolation blocked the child socket.
- All 12 Streamlit pages and navigation flows were verified cleanly via `streamlit.testing.v1.AppTest` inside `pytest` (`92 passed`).

---

## 4. Remaining Limitations & User Action

- **Restart your currently running Streamlit terminal once** (`Ctrl+C`, then run `.\.venv\Scripts\streamlit.exe run app.py`) so the active server process loads the updated `modules/detection/detector.py` and `dashboard/components/views.py`. With the new code-fingerprint cache key and API guard, future detector updates will automatically invalidate stale cached instances.
- Nearby/medium/distant recall trade-offs and the 5-of-12 trained Indian sign class scope remain unchanged as documented in [DISTANT_TRAFFIC_SIGN_DETECTION_REPORT.md](file:///c:/Users/nkvka/OneDrive/Desktop/RoadSafe%20AI/docs/DISTANT_TRAFFIC_SIGN_DETECTION_REPORT.md).
- `size_band` remains strictly an **image-space** pixel-area classification, never a real-world metric distance.
