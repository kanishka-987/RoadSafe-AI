"""Comprehensive tests for Module 10 SQLite DB, migrations, 6-section PDF, CSVs & mapping."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from modules.reporting import (
    CURRENT_SCHEMA_VERSION,
    InspectionDatabase,
    StoredInspectionRecord,
    build_pydeck_map,
    detections_to_df,
    export_dataset_csv,
    extract_map_records,
    generate_inspection_pdf,
    generate_inspection_pdf_bytes,
    history_to_df,
    missing_signs_to_df,
    obstructions_to_df,
    risk_to_df,
    safe_output_path,
    save_inspection_record,
    store_evidence_file,
    validate_gps_pair,
    visibility_to_df,
)


def _make_record(
    insp_id: str,
    date_str: str = "2026-12-26",
    seg_id: str = "SEG-001",
    gps: dict | None = None,
    with_distance: bool = False,
    evidence_paths: list[str] | None = None,
) -> StoredInspectionRecord:
    outputs: dict = {
        "detection": {
            "detections": [
                {"image_id": "f0", "detection_id": "d1", "class_name": "Sharp Curve", "confidence": 0.9, "bbox": {"x1": 10, "y1": 10, "x2": 60, "y2": 60}, "timestamp": "2026-12-26T00:00:00+00:00"}
            ]
        },
        "visibility": [
            {"detection_id": "d1", "class_name": "Sharp Curve", "measured_image_properties": {"mean_brightness": 120.0, "rms_contrast": 45.0, "laplacian_variance": 150.0}, "condition_observation": {"condition_label": "No basic quality concern detected"}, "visibility_concerns": [], "evidence_strength": "strong"}
        ],
        "obstruction": [
            {"detection_id": "d1", "class_name": "Sharp Curve", "status": "partial_obstruction", "obstruction_category": "vegetation", "estimated_overlap_ratio": 0.22, "measurement_basis": "hsv_exg_vegetation_mask", "confidence": 0.72, "manual_verification_status": "required"}
        ],
        "missing_sign": {
            "findings": [
                {"finding_id": "ms1", "segment_id": seg_id, "expected_sign": "narrow_bridge", "observed_status": "potentially_missing", "inventory_source": "TEST", "verification_status": "pending", "reason": "Absent across 10 frames."}
            ]
        },
        "risk": {
            "findings": [
                {"finding_id": "rk1", "deficiency_category": "partial_obstruction", "source_module": "Module 5", "priority": "High inspection priority", "ai_priority": "High inspection priority", "priority_score": 68.0, "confidence": 0.72, "verification_status": "pending", "action_status": "pending", "recommendation": "Inspect vegetation around sign.", "priority_explanation": "Overlap 22%.", "evidence_refs": ["frame:0"], "created_at": "2026-12-26T00:00:00+00:00"}
            ]
        },
    }
    if gps is not None:
        outputs["gps"] = gps
    if with_distance:
        outputs["distance"] = [
            {
                "sign_id": "s1",
                "hazard_id": "h1",
                "measurement_method": "simulation_ground_truth",
                "calculated_distance": 130.0,
                "units": "m",
                "measurement_uncertainty": 0.0,
                "reference_requirement": "120.0 m (TEST)",
                "adequacy_assessment": "Adequate under configured reference",
            }
        ]
    return StoredInspectionRecord(
        inspection_id=insp_id,
        road_name="Test NH Corridor",
        segment_id=seg_id,
        location="km 5 – km 8",
        inspection_date=date_str,
        inspector_name="Inspector QA",
        inspector_org="RoadSafe",
        input_type="video",
        status="saved",
        unique_signs_observed=1,
        total_detections=1,
        potential_deficiencies=1,
        pending_verifications=1,
        high_priority_findings=1,
        completed_actions=0,
        sign_class_counts={"Sharp Curve": 1},
        deficiency_category_counts={"partial_obstruction": 1},
        priority_counts={"High inspection priority": 1},
        evidence_paths=evidence_paths or [],
        notes="Controlled synthetic test fixture.",
        module_outputs=outputs,
    )


def test_sqlite_persistence_duplicate_guard_migration_and_reopen(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    json_dir = tmp_path / "json_archive"

    # Existing Module 9 JSON file preserved untouched during migration
    legacy_rec = _make_record("LEGACY_01", gps={"lat": 19.076, "lon": 72.8777, "end_lat": 19.082, "end_lon": 72.885})
    legacy_file = save_inspection_record(legacy_rec, json_dir)
    assert legacy_file.is_file()

    db = InspectionDatabase(db_path)
    assert db.get_schema_version() == CURRENT_SCHEMA_VERSION

    imported = db.migrate_from_json_archive(json_dir)
    assert imported == 1
    assert legacy_file.is_file(), "Migration must NEVER delete original JSON files."

    # Idempotent re-migration does not duplicate
    assert db.migrate_from_json_archive(json_dir) == 0

    # Duplicate ID insert rejected safely
    with pytest.raises(FileExistsError, match="already exists"):
        db.insert_inspection(legacy_rec, allow_overwrite=False)

    # Second inspection without GPS + simulate restart by instantiating fresh InspectionDatabase
    rec_no_gps = _make_record("INSP_02", date_str="2026-12-27", seg_id="SEG-002", gps=None, with_distance=True)
    db.insert_inspection(rec_no_gps)

    db_restarted = InspectionDatabase(db_path)
    loaded = db_restarted.get_inspection("LEGACY_01")
    assert loaded is not None
    assert loaded.module_outputs["gps"]["lat"] == pytest.approx(19.076)
    assert len(db_restarted.list_inspections(segment_id="SEG-002")) == 1
    assert len(db_restarted.list_inspections(search_id="LEGACY")) == 1
    assert len(db_restarted.list_inspections(deficiency_category="partial_obstruction")) == 2
    assert len(db_restarted.list_inspections(priority="High inspection priority")) == 2

    # Report reference persists across restarts
    fake_pdf = tmp_path / "LEGACY_01.pdf"
    fake_pdf.write_bytes(b"%PDF-1.4")
    db_restarted.register_report_reference("LEGACY_01", "pdf", fake_pdf)
    refs = InspectionDatabase(db_path).list_report_references("LEGACY_01")
    assert len(refs) == 1 and refs[0]["report_format"] == "pdf"


def test_evidence_dedup_path_traversal_and_gps_validation(tmp_path: Path) -> None:
    db = InspectionDatabase(tmp_path / "ev.db")
    db.insert_inspection(_make_record("EV_01"))

    src1 = tmp_path / "orig_a.png"
    src2 = tmp_path / "orig_b.png"
    Image.new("RGB", (40, 40), color=(200, 100, 50)).save(src1)
    src2.write_bytes(src1.read_bytes())  # identical content

    p1, new1 = store_evidence_file(src1, "EV_01", "annotated", tmp_path / "evidence", db=db)
    p2, new2 = store_evidence_file(src2, "EV_01", "annotated", tmp_path / "evidence", db=db)
    assert new1 is True and p1.is_file()
    assert new2 is False and p2 == p1  # deduplicated!
    assert src1.is_file()  # original untouched

    # Path traversal rejected
    with pytest.raises(ValueError, match="Unsafe"):
        safe_output_path(tmp_path / "out", "../../etc/passwd")
    with pytest.raises(ValueError, match="Unsafe"):
        safe_output_path(tmp_path / "out", r"C:\Windows\evil.csv")

    # Invalid GPS coordinates rejected
    with pytest.raises(ValueError):
        validate_gps_pair(95.0, 72.0)
    assert validate_gps_pair(None, 72.0) == (None, None)


def test_six_section_pdf_empty_inspection_and_all_csv_exports(tmp_path: Path) -> None:
    ev_img = tmp_path / "ev.png"
    Image.new("RGB", (120, 80), color=(30, 80, 140)).save(ev_img)

    full_rec = _make_record("FULL_01", with_distance=True, evidence_paths=[str(ev_img), str(tmp_path / "absent.png")])
    pdf_path = generate_inspection_pdf(full_rec, tmp_path / "full.pdf")
    raw = pdf_path.read_bytes()
    assert raw.startswith(b"%PDF-") and len(raw) > 2500

    # Empty inspection PDF succeeds cleanly without fake values
    empty_rec = StoredInspectionRecord(
        inspection_id="EMPTY_01", road_name="Empty Test", segment_id="S0",
        location="", inspection_date="2026-12-26", inspector_name="QA",
    )
    empty_pdf = generate_inspection_pdf_bytes(empty_rec)
    assert empty_pdf.startswith(b"%PDF-")

    # All 6 validated CSV exports
    assert len(detections_to_df(full_rec)) == 1
    assert len(visibility_to_df(full_rec)) == 1
    assert len(obstructions_to_df(full_rec)) == 1
    assert len(missing_signs_to_df(full_rec)) == 1
    assert len(risk_to_df(full_rec)) == 1
    assert len(history_to_df([full_rec, empty_rec])) == 2

    csv_path = export_dataset_csv(risk_to_df(full_rec), tmp_path / "csvs", "risk_export.csv")
    assert csv_path.is_file() and "partial_obstruction" in csv_path.read_text(encoding="utf-8")


def test_geographical_mapping_valid_missing_gps_and_filters() -> None:
    r_gps = _make_record("M1", date_str="2026-12-20", seg_id="SEG-A", gps={"lat": 19.076, "lon": 72.8777, "end_lat": 19.082, "end_lon": 72.885})
    r_no_gps = _make_record("M2", date_str="2026-12-25", seg_id="SEG-B", gps=None)
    r_bad_gps = _make_record("M3", date_str="2026-12-26", seg_id="SEG-C", gps={"lat": 999.0, "lon": 72.0})

    points, lines, without = extract_map_records([r_gps, r_no_gps, r_bad_gps])
    assert len(points) == 1 and points[0]["inspection_id"] == "M1"
    assert len(lines) == 1 and lines[0]["segment_id"] == "SEG-A"
    assert {r.inspection_id for r in without} == {"M2", "M3"}

    # Date & segment filters
    p_filt, _, _ = extract_map_records([r_gps, r_no_gps], date_from="2026-12-22")
    assert p_filt == []
    p_seg, _, _ = extract_map_records([r_gps, r_no_gps], segment_filter="SEG-A")
    assert len(p_seg) == 1

    # PyDeck deck builds cleanly without errors
    deck = build_pydeck_map(points, lines)
    assert deck is not None and len(deck.layers) == 2
