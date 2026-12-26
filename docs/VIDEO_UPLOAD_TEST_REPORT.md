# RoadSafe AI — Video Upload & Analysis Test Report

**Test Date:** 2026-12-26  
**Supported Formats:** `.mp4` (`mp4v`/`FMP4`), `.avi` (`MJPG`), `.mov`, `.mkv`, `.webm` (depending on host OpenCV/FFmpeg backend). Unsupported `.txt`, corrupted bytes, and zero-frame videos are rejected cleanly.

---

## 1. Automated Test Coverage

Added [tests/test_video_upload_pages.py](file:///c:/Users/nkvka/OneDrive/Desktop/RoadSafe%20AI/tests/test_video_upload_pages.py) covering:
1. All video-enabled analysis pages (`Traffic Sign Detection`, `Sign Visibility & Condition`, `Obstruction Analysis`, `Missing Sign Assessment`) render cleanly via Streamlit `AppTest`.
2. Sample video manifest loads all required categories (`>= 39` validated entries).
3. Direct pipeline runs on `visibility_low_light.mp4`, `obstruction_tree_branches.mp4`, and `obstruction_clear_unobstructed.mp4` using `models/weights/roadsafe_yolov8n.pt`.
4. Invalid format (`.txt`), corrupt video bytes, zero-frame `.avi` (`InvalidVideoError`), and blank no-sign `.mp4` (`0` false positives).

All existing image-based tests (`tests/test_visibility.py`, `tests/test_obstruction.py`, `tests/test_detection.py`, `tests/test_video_processing.py`, `tests/test_risk_session_state.py`, `tests/test_e2e_integration.py`) remain untouched and passing.

---

## 2. Results Summary

- **Full Pytest regression suite (`pytest -v -W default`):** **`87 passed in 45.18s`** (`0` failed, `0` skipped, `0` warnings)
- **Dependency health (`pip check`):** `No broken requirements found.`
- **Image workflows preserved:** Clear, blurred, low-light, low-contrast, glare, faded, unobstructed, partially obstructed, and heavily obstructed sign images all remain tested and passing.
- **Sample library integrity:** `40 / 40` clips verified decodable with temporal scene-change delta > 0.5 and thumbnails generated in `data/sample/thumbnails/`.
- **Known limitation:** Synthetic road videos validate pipeline execution, frame sampling, UI previews, and codec handling — not real-world YOLO detection accuracy.
