# AppTest Timeout Fix Report

**Target test:** `tests/test_app.py::test_streamlit_app_renders_all_nav_pages_without_errors`  
**Previous failure:** `RuntimeError: AppTest script run timed out after 25(s)`  
**Status:** Resolved — `101 passed`, `No broken requirements found.`

## 1. Root Causes Identified

Profiling the 12-page Streamlit `AppTest` navigation pass showed two causes behind the `>25s` timeout on **Traffic Sign Detection**:

1. **Eager model loading on page open (`dashboard/components/views.py`):** Opening `render_detection_page()` eagerly invoked `load_cached_detector()` to display the model class-coverage preview before any image upload or detection run.
2. **Heavy cold import during YAML config parsing (`modules/detection/config_loader.py`):** `PyYAML` is not installed in `.venv`, so `read_yaml_file()` fell back to `from ultralytics.utils import YAML`. Importing `ultralytics.utils` triggered a full cold import of `ultralytics`, `torch`, and `torchvision` (`30.82s` on CPU) purely to read a static YAML configuration file.

## 2. Exact Changes Made

Only two existing files were modified; no model weights, datasets, detection logic, tests, or unrelated code were altered.

1. **`dashboard/components/views.py` (`render_detection_page`, lines ~355–385, ~475–482, ~662–695)**
   - Lazy-loaded the model class-coverage preview using `st.session_state["det_coverage_preview"]`, keyed on `(str(resolved_path), st_mtime_ns)`.
   - Kept the coverage preview intact: it auto-populates whenever detection runs and provides an on-demand **`Inspect Loaded Model Classes`** button inside the `Configured Class Profile` expander.
2. **`modules/detection/config_loader.py` (lines 17–142)**
   - Added a lightweight stdlib-only block-YAML parser (`_parse_yaml_scalar`, `_strip_yaml_comment`, `_parse_simple_yaml`) inside `read_yaml_file()` used when `PyYAML` is absent.
   - Kept automatic fallback to `from ultralytics.utils import YAML; return YAML.load(path)` if any unsupported YAML structure is encountered.

## 3. Verification Results

### A. YAML Parser Parity Check (9/9 Matched)
Compared `_parse_simple_yaml()` directly against `ultralytics.utils.YAML.load()` across all 9 project YAML files:
- `MATCH` `data/traffic_signs/dataset.yaml`
- `MATCH` `data/traffic_signs_v2/dataset.yaml`
- `MATCH` `models/model_config/class_mapping.example.yaml`
- `MATCH` `models/model_config/missing_sign_rules.yaml`
- `MATCH` `models/model_config/obstruction_config.yaml`
- `MATCH` `models/model_config/risk_framework.yaml`
- `MATCH` `models/model_config/roadsafe_detection.yaml`
- `MATCH` `models/model_config/visibility_thresholds.yaml`
- `MATCH` `models/model_config/warning_distance_rules.yaml`

*(Note: `ultralytics` printed pre-existing `Permission denied` messages attempting to read/write `C:\Users\nkvka\AppData\Roaming\Ultralytics\settings.json` inside the sandbox during the parity script; the script exited with code `0`.)*

### B. Independent Failing Test
Command:
```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_app.py::test_streamlit_app_renders_all_nav_pages_without_errors -v
```
Result: **`1 passed in 45.48s`** (exit code `0`)

### C. Full Test Suite
Command:
```powershell
.\.venv\Scripts\python.exe -m pytest -v -W default
```
Result: **`101 passed in 126.79s (0:02:06)`** (exit code `0`, no warnings reported in pytest output)

### D. Dependency Check
Command:
```powershell
.\.venv\Scripts\python.exe -m pip check
```
Result: **`No broken requirements found.`**

## 4. Notes & Constraints Honored

- Pre-existing Streamlit runtime deprecation notices regarding `st.components.v1.html` → `st.iframe` in `dashboard/components/theme.py` were intentionally left untouched to avoid unrelated refactoring.
- Coverage preview functionality remains available (auto-populated after inference and via **`Inspect Loaded Model Classes`**).
- `test_streamlit_app_renders_all_nav_pages_without_errors` was not modified, weakened, or skipped.
- No Git repository was initialized, no commits were created, and no connection or push to GitHub was performed.
