"""Tests for Warning Distance sample videos/GT, PASS/FAIL/NEEDS VERIFICATION,
and Inspector Verification & Defect Correction persistence + PDF integration.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import cv2
import pytest

from config.settings import settings
from dashboard.components.views import _format_distance_verdict, _load_warning_distance_gt
from modules.distance_assessment import (
    HazardRecord,
    Point3D,
    SignObservationInput,
    evaluate_warning_adequacy,
    load_distance_references,
)
from modules.reporting import (
    InspectionDatabase,
    StoredInspectionRecord,
    generate_inspection_pdf_bytes,
    load_inspection_record,
    save_inspection_record,
)
from modules.reporting.verification import (
    DEFECT_CATEGORIES,
    apply_no_correction,
    apply_yes_confirmation,
    get_verification_state,
    save_inspector_evidence_image,
    verification_status_message,
)


def _make_sample_record(insp_id: str) -> StoredInspectionRecord:
    return StoredInspectionRecord(
        inspection_id=insp_id,
        road_name="NH-48 Test Segment",
        segment_id="SEG_01",
        location="KM 12.4",
        inspection_date="2026-12-26",
        inspector_name="Initial Inspector",
        potential_deficiencies=1,
        pending_verifications=1,
        high_priority_findings=1,
        priority_counts={"High inspection priority": 1},
        module_outputs={
            "risk": {
                "findings": [
                    {
                        "finding_id": "RISK_001",
                        "deficiency_category": "obstruction",
                        "source_module": "obstruction",
                        "confidence": 0.72,
                        "priority": "High inspection priority",
                        "priority_explanation": "Vegetation overlaps sign face.",
                        "recommendation": "Inspect vegetation around sign.",
                        "verification_status": "pending",
                        "action_status": "pending",
                        "created_at": "2026-12-26T10:00:00+00:00",
                    }
                ]
            }
        },
    )


def _pdf_story_text(record: StoredInspectionRecord) -> str:
    """Extract all rendered text from the ReportLab story built for `record`,
    while also ensuring `generate_inspection_pdf_bytes` outputs a valid PDF.
    """
    from reportlab.platypus import Paragraph, Table
    from modules.reporting.pdf_generator import _build_pdf_story

    pdf_bytes = generate_inspection_pdf_bytes(record)
    assert pdf_bytes.startswith(b"%PDF-") and len(pdf_bytes) > 1500

    story = _build_pdf_story(record)
    parts = []

    def _walk(item: object) -> None:
        if isinstance(item, Paragraph):
            parts.append(item.text)
        elif isinstance(item, Table):
            for row in item._cellvalues:
                for cell in row:
                    if isinstance(cell, str):
                        parts.append(cell)
                    else:
                        _walk(cell)

    for flowable in story:
        _walk(flowable)
    return "\n".join(parts)


def test_warning_distance_sample_videos_and_dynamic_gt_assessment() -> None:
    scenarios = _load_warning_distance_gt(settings)
    assert len(scenarios) == 3

    refs = load_distance_references(app_settings=settings)
    results_by_id = {}

    for sc in scenarios:
        vp = settings.project_root / sc["video_path"]
        assert vp.is_file(), f"Missing video: {vp}"
        cap = cv2.VideoCapture(str(vp))
        assert cap.isOpened()
        ok, frame = cap.read()
        fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        assert ok and frame is not None
        assert fc == 144 and (w, h) == (1280, 720)

        s_pos = sc["sign_position_m"]
        h_pos = sc["hazard_position_m"]
        sign = SignObservationInput(
            sign_id="S1",
            sign_code=sc["sign_type"],
            sign_name=sc["sign_type"],
            segment_id=sc["scenario_id"],
            position_3d=Point3D(float(s_pos), 0.0, 0.0) if s_pos is not None else None,
        )
        haz = HazardRecord(
            hazard_id="H1",
            hazard_type=sc["hazard_type"],
            segment_id=sc["scenario_id"],
            position_3d=Point3D(float(h_pos), 0.0, 0.0) if h_pos is not None else None,
        )
        res = evaluate_warning_adequacy(
            sign=sign,
            hazards=[haz] if h_pos is not None else [],
            road_type=sc["road_type"],
            speed_kmh=float(sc["speed_kmh"]),
            references=refs,
            allow_unverified_demo_reference=True,
            app_settings=settings,
        )
        verdict, tag = _format_distance_verdict(res)
        results_by_id[sc["scenario_id"]] = (verdict, tag, res.measurement.distance_value)

    assert results_by_id["SCENARIO_A_PASS"][0] == "PASS"
    assert results_by_id["SCENARIO_A_PASS"][1] == "DEMO ASSESSMENT"
    assert results_by_id["SCENARIO_A_PASS"][2] == pytest.approx(145.0)

    assert results_by_id["SCENARIO_B_FAIL"][0] == "FAIL"
    assert results_by_id["SCENARIO_B_FAIL"][1] == "DEMO ASSESSMENT"
    assert results_by_id["SCENARIO_B_FAIL"][2] == pytest.approx(55.0)

    assert results_by_id["SCENARIO_C_INSUFFICIENT"][0] == "NEEDS VERIFICATION"
    assert results_by_id["SCENARIO_C_INSUFFICIENT"][2] is None


def test_inspector_verification_yes_no_pending_and_persistence(tmp_path: Path) -> None:
    store_dir = tmp_path / "inspections"
    db_path = tmp_path / "roadsafe.db"
    ev_dir = tmp_path / "evidence"

    # TEST 5: Pending default state + PDF text
    rec_pending = _make_sample_record("VER_PENDING_01")
    st_p = get_verification_state(rec_pending)
    assert st_p["status"] == "Pending Inspector Review"
    assert verification_status_message(st_p) == "Pending Inspector Review."
    pdf_p = _pdf_story_text(rec_pending)
    assert "Pending Inspector Review" in pdf_p

    # TEST 1: YES confirmation preserves original AI findings and persists across restart
    rec_yes = _make_sample_record("VER_YES_01")
    apply_yes_confirmation(rec_yes, inspector_name="A. Sharma", comment="Evidence looks accurate.")
    assert rec_yes.module_outputs["risk"]["findings"][0]["deficiency_category"] == "obstruction"
    assert verification_status_message(get_verification_state(rec_yes)) == "Inspector confirmed the reported findings."
    save_inspection_record(rec_yes, store_dir)
    db = InspectionDatabase(db_path)
    db.insert_inspection(rec_yes)
    pdf_yes = _pdf_story_text(rec_yes)
    assert "Inspector confirmed the reported findings." in pdf_yes
    assert "A. Sharma" in pdf_yes

    # TEST 2, 3, 4: NO correction + additional defect + "Other" + real PNG evidence image
    from io import BytesIO
    from PIL import Image

    buf = BytesIO()
    Image.new("RGB", (64, 64), color=(200, 120, 40)).save(buf, format="PNG")
    rec_no = _make_sample_record("VER_NO_01")
    ev_file = save_inspector_evidence_image("VER_NO_01", "extra.png", buf.getvalue(), ev_dir)
    apply_no_correction(
        rec_no,
        inspector_name="R. Patel",
        correction={
            "finding_id": "RISK_001",
            "original_category": "obstruction",
            "corrected_category": "Faded or unreadable sign",
            "severity": "Critical",
            "location": "KM 12.45",
            "explanation": "Retro-reflective sheeting peeled, not tree obstruction.",
        },
        additional_defect={
            "category": "Other road-sign-related defect",
            "other_description": "Bent mounting pole",
            "severity": "High",
            "location": "KM 12.50",
            "description": "Pole tilted roughly 25 degrees.",
        },
        evidence_path=str(ev_file),
    )
    # Original AI finding MUST remain untouched
    assert rec_no.module_outputs["risk"]["findings"][0]["deficiency_category"] == "obstruction"
    assert get_verification_state(rec_no)["status"] == "Corrected by Inspector"
    assert verification_status_message(get_verification_state(rec_no)) == "Inspector corrections/additional defects recorded."
    assert len(DEFECT_CATEGORIES) == 7

    save_inspection_record(rec_no, store_dir)
    db.insert_inspection(rec_no)

    pdf_no = _pdf_story_text(rec_no)
    assert "Inspector corrections/additional defects recorded." in pdf_no
    assert "Faded or unreadable sign" in pdf_no
    assert "Bent mounting pole" in pdf_no

    # TEST 6: Re-open from fresh DB & JSON handles (simulating app restart)
    db_reopened = InspectionDatabase(db_path)
    assert db_reopened.get_schema_version() == 2
    reloaded_db = db_reopened.get_inspection("VER_NO_01")
    reloaded_json = load_inspection_record("VER_NO_01", store_dir)
    assert reloaded_db is not None
    assert get_verification_state(reloaded_db)["inspector_name"] == "R. Patel"
    assert len(get_verification_state(reloaded_db)["corrections"]) == 1
    assert len(get_verification_state(reloaded_json)["additional_defects"]) == 1
    assert len(db_reopened.list_inspections()) == 2  # No duplicates


def test_sqlite_v1_to_v2_non_destructive_migration(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_v1.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL, description TEXT NOT NULL);
        INSERT INTO schema_migrations VALUES (1, '2026-01-01T00:00:00+00:00', 'v1');
        CREATE TABLE inspections (
            inspection_id TEXT PRIMARY KEY, road_name TEXT NOT NULL, segment_id TEXT NOT NULL,
            location TEXT DEFAULT '', inspection_date TEXT NOT NULL, inspector_name TEXT NOT NULL,
            inspector_org TEXT DEFAULT '', input_type TEXT NOT NULL DEFAULT 'image',
            status TEXT NOT NULL DEFAULT 'saved', gps_lat REAL, gps_lon REAL, gps_end_lat REAL,
            gps_end_lon REAL, unique_signs_observed INTEGER NOT NULL DEFAULT 0,
            total_detections INTEGER NOT NULL DEFAULT 0, potential_deficiencies INTEGER NOT NULL DEFAULT 0,
            pending_verifications INTEGER NOT NULL DEFAULT 0, high_priority_findings INTEGER NOT NULL DEFAULT 0,
            completed_actions INTEGER NOT NULL DEFAULT 0, sign_class_counts_json TEXT NOT NULL DEFAULT '{}',
            deficiency_category_counts_json TEXT NOT NULL DEFAULT '{}', priority_counts_json TEXT NOT NULL DEFAULT '{}',
            evidence_paths_json TEXT NOT NULL DEFAULT '[]', notes TEXT DEFAULT '', comments_json TEXT NOT NULL DEFAULT '[]',
            module_outputs_json TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL, updated_at TEXT NOT NULL
        );
        INSERT INTO inspections (inspection_id, road_name, segment_id, inspection_date, inspector_name, created_at, updated_at)
        VALUES ('LEGACY_01', 'Old Road', 'SEG_OLD', '2026-01-01', 'Old Inspector', '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00');
        """
    )
    conn.commit()
    conn.close()

    migrated = InspectionDatabase(db_path)
    assert migrated.get_schema_version() == 2
    rec = migrated.get_inspection("LEGACY_01")
    assert rec is not None and rec.road_name == "Old Road"
    assert get_verification_state(rec)["status"] == "Pending Inspector Review"
