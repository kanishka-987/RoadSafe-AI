# RoadSafe AI – Inspector User Guide (`v1.1.0`)

RoadSafe AI is a **road infrastructure inspection and decision-support platform** built for **highway inspection teams**, **road infrastructure authorities**, and **construction contractors**. It is **not** a turn-by-turn navigation application.

---

## 1. Launching the Application

From a clean Windows PowerShell terminal inside the `RoadSafe AI` folder:

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

Open **`http://localhost:8501`** in your browser.

---

## 2. Dashboard Navigation (12 Pages)

1. **Overview Dashboard** — Honest portfolio KPIs and 4 Plotly charts computed strictly from real saved inspections (empty state shows `0` until you save an inspection). Includes the 4-stage inspection workflow strip and a clearly separated **Controlled Demonstration Scenarios (SYNTHETIC)** panel reading `outputs/validation/`.
2. **New Road Inspection** — Guided 7-step workflow:
   1. Enter unique Inspection ID, Road Name, Road-Segment ID, Location, Date, Inspector, Organisation.
   2. Upload Road Video or Road Image (+ optional Inventory CSV/JSON & optional GPS coordinates).
   3. Toggle downstream analyses (Condition & Visibility, Obstruction, Missing-Sign, Risk Prioritisation).
   4. Click **Start Inspection Processing**.
   5. Monitor live progress updates.
   6. Review summary counts and evidence image previews.
   7. Click **Save Inspection to Persistent Archive** (validates GPS first, writes SQLite + JSON without partial state) and download a quick PDF report immediately.
3. **Traffic Sign Detection** — Two tabs: **Image Detection (Module 2)** with cached CPU YOLO inference and **Video Processing (Module 3)** with streaming `cap.grab()` frame sampling, quality screening, and optional IoU tracking. Generic COCO models are automatically rejected.
4. **Sign Condition Assessment** — Explainable OpenCV/NumPy ROI metrics (brightness, RMS/P95–P5 contrast, Laplacian blur, Tenengrad sharpness, noise, saturation, illumination, haze) and temporal best-frame comparison (Module 4).
5. **Obstruction Analysis** — Geometric overlap/boundary checks, enclosing-box depth-ambiguity guard, HSV+ExG foliage mask intrusion, and optional auxiliary detector adapter (Module 5).
6. **Missing-Sign Intelligence** — Compares expected road-segment inventory & advisory context rules against multi-frame coverage evidence with confidence/freshness guards and append-only inspector verification (Module 6).
7. **Warning-Distance Assessment** — Simulation GT, calibrated monocular, stereo depth, and GPS geodesic calculations with uncertainty bounds, strict pixel (`px`) separation, and top-down schematics (Module 7).
8. **Risk Assessment** — Deterministic inspection-urgency scoring (separating severity from model confidence), conflict notes, conditional recommendations, and append-only priority-override audit logs (Module 8).
9. **Inspection Reports** — Generate, save, and download **ReportLab PDF**, **JSON**, and **6 CSV** exports (history, detections, visibility, obstructions, missing signs, risk).
10. **Inspection History** — Search, filter by status, sort, paginate, reopen saved inspections, and save status/comment updates to both JSON and SQLite safely (preserving linked `evidence_files` and `report_references`).
11. **Geographical Map** — Interactive PyDeck map displaying **only real recorded GPS coordinates**; records without GPS appear under `"Location not available"`.
12. **Settings and System Information** — Live Python/RAM/CPU runtime details, directory verification/creation, discovered model weights, and centralised configuration view.

---

## 3. Data & Model Placement

- **Trained YOLO weights (`.pt` / `.onnx`):** `models/weights/` *(empty by default; live recognition requires custom Indian traffic-sign weights)*.
- **Road-sign inventories (`.csv` / `.json`):** `data/inventory/` *(bundled files are clearly labelled `SAMPLE_DATA_NOT_AUTHORITATIVE`)*.
- **Configurable YAML rules:** `models/model_config/`.
- **Database & reports:** `outputs/reports/roadsafe_inspections.db` and `outputs/reports/inspections/`.
- **Synthetic demo artifacts:** `outputs/validation/` *(kept strictly separate from real inspection records)*.
