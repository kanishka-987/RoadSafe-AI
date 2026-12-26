# RoadSafe AI – Database Structure, Reporting & Mapping Guide (Module 10)

---

## 1. Storage Architecture

| Artifact | Location | Purpose |
|---|---|---|
| **SQLite Inspection DB** | `outputs/reports/roadsafe_inspections.db` | Relational, transaction-safe history, findings, distances, evidence hashes & report references |
| **JSON Inspection Archive** | `outputs/reports/inspections/<inspection_id>.json` | Preserved Module 9 self-contained inspection snapshots (never deleted by migration) |
| **PDF Inspection Reports** | `outputs/reports/<inspection_id>_report.pdf` | 6-section downloadable ReportLab PDF reports |
| **Deduplicated Evidence** | `outputs/evidence/<inspection_id>/` | Original/annotated/crop evidence deduplicated by SHA-256 |

---

## 2. SQLite Relational Schema (`schema_migrations` v1)

- `schema_migrations(version, applied_at, description)` — tracks additive, non-destructive schema upgrades.
- `inspections(...)` — unique `inspection_id`, road metadata, inspector details, optional GPS (`gps_lat`, `gps_lon`, `gps_end_lat`, `gps_end_lon`), summary KPIs, status, notes, timestamps.
- `findings(...)` — FK `inspection_id`, linked risk/deficiency findings (`priority`, `confidence`, `verification_status`, `action_status`, `recommendation`, `explanation`, `frame_ref`, `evidence_path`).
- `distance_records(...)` — FK `inspection_id`, warning-distance measurements, method, units, uncertainty, reference requirement, adequacy status.
- `evidence_files(...)` — FK `inspection_id`, `UNIQUE(inspection_id, sha256_hash)` to prevent duplicate evidence copies.
- `report_references(...)` — FK `inspection_id`, tracks generated PDF/CSV report paths across restarts.

Existing Module 9 JSON inspections are imported non-destructively via
`InspectionDatabase.migrate_from_json_archive(...)` without modifying source files.

---

## 3. 6-Section ReportLab PDF Reports

Sections rendered **only when actual data exists** (never inserts fake values):
- **A. Cover page** — branding, inspection ID, road/segment, date, inspector, GPS (or `"Location not available"`).
- **B. Executive summary** — unique signs, detections, potential deficiencies, priority counts, verification status.
- **C. Detailed findings** — category, source, confidence, explanation, evidence refs, timestamp.
- **D. Warning-distance assessment** — included **only** when distance records are present.
- **E. Corrective actions** — recommendations, priority, verification, action status, inspector comments.
- **F. Technical notes** — app/model version, report timestamp, known limitations.

---

## 4. Geographical Mapping (`Geographical Map` Page)

- Built with **PyDeck** (`ScatterplotLayer` + `LineLayer`) inside Streamlit.
- Plots **only actual GPS coordinates** recorded in inspections.
- Inspections without GPS are excluded from the map and shown cleanly under
  **"Location not available (Non-Map View)"**.
- Supports filtering by date range, road segment, and deficiency category.

---

## 5. Security & Integrity Controls

- `safe_output_path()` rejects path traversal (`../`), drive letters, and absolute escapes.
- Parameterised SQL queries and transaction rollback on errors prevent partial/corrupt writes.
- SHA-256 deduplication prevents duplicate evidence files while leaving originals unchanged.
