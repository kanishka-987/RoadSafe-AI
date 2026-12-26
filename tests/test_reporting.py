"""Tests for Module 9 inspection persistence, portfolio metrics & ReportLab PDF export."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from modules.reporting import (
    StoredInspectionRecord,
    compute_portfolio_metrics,
    generate_inspection_pdf,
    generate_inspection_pdf_bytes,
    list_inspection_records,
    load_inspection_record,
    save_inspection_record,
    update_inspection_record,
)


def _sample_record(
    insp_id: str = "INSP_TEST_001",
    date_str: str = "2026-12-26",
    evidence_paths: list[str] | None = None,
) -> StoredInspectionRecord:
    return StoredInspectionRecord(
        inspection_id=insp_id,
        road_name="Test Corridor NH-X",
        segment_id="SEG-001",
        location="km 10.0 – km 12.0",
        inspection_date=date_str,
        inspector_name="Inspector Demo",
        inspector_org="RoadSafe QA",
        input_type="video",
        status="saved",
        unique_signs_observed=3,
        total_detections=12,
        potential_deficiencies=2,
        pending_verifications=2,
        high_priority_findings=1,
        completed_actions=0,
        sign_class_counts={"Sharp Curve": 5, "No Entry": 7},
        deficiency_category_counts={"missing_sign": 1, "partial_obstruction": 1},
        priority_counts={"Critical inspection priority": 1, "Medium inspection priority": 1},
        evidence_paths=evidence_paths or [],
        notes="Test record only — synthetic fixture for persistence and PDF verification.",
        module_outputs={
            "risk": {
                "findings": [
                    {
                        "finding_id": "risk_f1",
                        "deficiency_category": "missing_sign",
                        "priority": "Critical inspection priority",
                        "source_module": "Module 6",
                        "recommendation": "Verify missing signage against authority inventory.",
                    }
                ]
            }
        },
    )


def test_storage_duplicate_guard_update_corrupt_skip_and_metrics(tmp_path: Path) -> None:
    store = tmp_path / "inspections"
    rec1 = _sample_record("INSP_A", "2026-12-25")
    rec2 = _sample_record("INSP_B", "2026-12-26")
    rec2.completed_actions = 1

    saved_path = save_inspection_record(rec1, store)
    assert saved_path.is_file()

    # Duplicate submission rejected unless overwrite explicitly requested
    with pytest.raises(FileExistsError, match="already exists"):
        save_inspection_record(rec1, store, allow_overwrite=False)

    # Update status & comments cleanly
    rec1.status = "completed"
    rec1.comments.append("Verified in field.")
    update_inspection_record(rec1, store)
    reloaded = load_inspection_record("INSP_A", store)
    assert reloaded.status == "completed"
    assert reloaded.comments == ["Verified in field."]

    save_inspection_record(rec2, store)

    # Inject a corrupt JSON file to prove listing skips it safely without crashing
    (store / "corrupt_entry.json").write_text("{bad json", encoding="utf-8")
    records, warnings = list_inspection_records(store)
    assert len(records) == 2
    assert len(warnings) == 1
    assert "corrupt_entry.json" in warnings[0]

    # Genuine portfolio aggregation
    metrics = compute_portfolio_metrics(records)
    assert metrics["total_inspections"] == 2
    assert metrics["unique_signs_observed"] == 6
    assert metrics["total_detections"] == 24
    assert metrics["potential_deficiencies"] == 4
    assert metrics["completed_actions"] == 1
    assert metrics["deficiencies_by_category"]["missing_sign"] == 2
    assert metrics["sign_class_distribution"]["No Entry"] == 14
    assert metrics["activity_by_date"] == {"2026-12-25": 1, "2026-12-26": 1}

    # Empty metrics cleanly zeroed (no fake numbers!)
    empty_metrics = compute_portfolio_metrics([])
    assert empty_metrics["total_inspections"] == 0
    assert empty_metrics["potential_deficiencies"] == 0
    assert empty_metrics["priority_distribution"] == {}


def test_reportlab_pdf_generation_with_and_without_evidence(tmp_path: Path) -> None:
    ev_img = tmp_path / "evidence.png"
    Image.new("RGB", (160, 90), color=(20, 60, 120)).save(ev_img)

    rec = _sample_record("INSP_PDF", evidence_paths=[str(ev_img), str(tmp_path / "missing.png")])
    pdf_bytes = generate_inspection_pdf_bytes(rec)
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 1500

    out_pdf = generate_inspection_pdf(rec, tmp_path / "reports" / "insp_report.pdf")
    assert out_pdf.is_file()
    assert out_pdf.read_bytes().startswith(b"%PDF-")
