# RoadSafe AI — Demonstration Guide & Presentation Outline

> **Important:** All four controlled demonstration scenarios use **SYNTHETIC test fixtures** stored under `outputs/validation/`. They are kept **strictly separate** from real inspection records in `outputs/reports/roadsafe_inspections.db` and do **not** represent real-world model accuracy.

---

## 1. Preparing the Live Demo

```powershell
# 1. Regenerate controlled synthetic evidence (optional; already pre-generated)
.\.venv\Scripts\python.exe scripts/run_validation_suite.py

# 2. Launch the inspector dashboard
.\.venv\Scripts\streamlit.exe run app.py
```

Open **`http://localhost:8501`**.

---

## 2. Four Controlled Demonstration Scenarios

On the **Overview Dashboard**, expand **"Controlled Demonstration Scenarios (SYNTHETIC — Separate from Real Records)"**:

| Scenario | Tab | Fixture & Ground Truth | Demonstrated Output |
|---|---|---|---|
| **A – Potentially missing warning sign** | `A: Missing Sign` | `SYNTH_SEG_01`: verified fresh inventory expects `sharp_curve` & `speed_limit`; 10 good frames contain only `speed_limit`. | `sharp_curve` → `potentially_missing`, `speed_limit` → `observed`, inspector verification logged (`confirmed_deficiency`), `1` Critical risk finding. Contrast with single-frame/incomplete footage → `uncertain_insufficient_footage`. |
| **B – Obstructed warning sign** | `B: Obstructed Sign` | Synthetic clear warning sign vs foliage-occluded sign. | Clear: `no_obstruction_detected` (`0.0`). Occluded: `substantial_obstruction` (`vegetation`, `64.2%` 2D overlap), side-by-side evidence PNG, `1` Critical risk finding. |
| **C – Warning-distance assessment** | `C: Warning Distance (Simulated)` | Exact simulation GT: `80.0 m` sign-to-hazard vs `120.0 m` unverified demo reference; analytical monocular check `30.0 m`. | Clearly labelled **`SIMULATED GROUND TRUTH`**: `Potentially inadequate` (`80.0 ± 0.0 m`), monocular error `0.0 m`, top-down schematic PNG, `1` Critical risk finding. |
| **D – Poor visibility** | `D: Poor Visibility` | Same warning sign rendered under `clear`, `dark_low_light`, `blurred`, `low_contrast_hazy`, and `overexposed_glare`. | 5/5 conditions matched expected concern flags; 5-tile comparison strip PNG & quantitative metrics table; `model_prediction_used: false`. |

---

## 3. Recommended Live Walkthrough (5–7 Minutes)

1. **Overview Dashboard:** Point out honest `0` KPIs (no fabricated numbers), the 4-stage workflow bar, and module status table (`9/9` implemented).
2. **Demo Scenarios Expander:** Walk through Tabs **A → D** showing traceable evidence PNGs and quantitative metrics.
3. **New Road Inspection:** Show the 7-step guided form (metadata, media/inventory/GPS inputs, analysis toggles, missing-weight safeguard).
4. **Detection / Video / Visibility / Obstruction / Missing-Sign / Distance / Risk Pages:** Briefly show how each module exposes explainable controls and rejects invalid/corrupt files or generic COCO models.
5. **Reports, History & Map:** Show the PDF/CSV export structure (6-section ReportLab PDF) and `"Location not available"` fallback on the map.
6. **Close with Honesty:** Highlight that real Indian traffic-sign detection activates once trained YOLO weights are placed in `models/weights/`.

---

## 4. Final Presentation Slide Outline (10 Slides)

1. **Title & Problem Statement** — RoadSafe AI: *Intelligent Road Signage and Driver Safety Assessment System*. Scale and safety impact of damaged, obstructed, or missing signs on Indian roads.
2. **Why Existing Methods Fall Short** — Manual drive-through audits are slow, inconsistent, non-reproducible, and difficult to document with evidence.
3. **Proposed Solution** — CPU-friendly, modular infrastructure inspection platform (explicitly *not* a navigation app) turning road media into auditable reports.
4. **System Architecture** — Modular pipeline (Modules 1–10 + validation layer), SQLite + SHA-256 evidence + Streamlit UI on 8–16 GB RAM laptops.
5. **Module-Wise Functionality** — Foundation, YOLO Detection, Video Streaming & IoU Tracking, Visibility, Obstruction, Missing-Sign Intelligence, Distance Adequacy, Risk Prioritisation, Reporting & Mapping.
6. **AI & Computer-Vision Methodology** — CPU YOLO + COCO guard; explainable OpenCV/NumPy quality metrics; HSV+ExG foliage intrusion; coverage-aware missing-sign rules; calibrated/GT distance math; deterministic severity-vs-confidence scoring.
7. **Four Controlled Demonstration Scenarios** — Evidence visuals from Scenarios **A** (Missing Sign), **B** (Obstructed Sign), **C** (Simulated Distance), and **D** (Poor Visibility).
8. **Evaluation, Audit & Testing Results** — `81/81` Pytest passing, `0` warnings, `pip check` clean, 4 critical/medium/low audit fixes (including SQLite cascade fix), CPU benchmarks (`15.66 ms` CV pipeline, `16.99 MB` peak streaming heap, `33.24 ms` PDF), honest `N/A` for real-world YOLO mAP pending weights.
9. **Real-World Impact** — Faster highway/construction-zone audits, standardised evidence packs for authorities/contractors, transparent maintenance prioritisation with human-in-the-loop sign-off.
10. **Limitations & Future Scope** — Pending custom-trained Indian sign weights, labelled real-road visibility/obstruction datasets, appearance-based tracking, real calibrated camera/GPS rigs, and official IRC:67 reference tables.
