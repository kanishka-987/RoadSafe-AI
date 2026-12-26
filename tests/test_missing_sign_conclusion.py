"""Tests for AI Inspection Conclusion classification states, zero-detection
safeguards, expandable finding rows, INSP_20261226_190913 diagnosis, and PDF export.
"""

from __future__ import annotations

from reportlab.platypus import Paragraph, Table

from modules.reporting import StoredInspectionRecord, generate_inspection_pdf_bytes
from modules.reporting.conclusion import (
    STATE_OBSERVED,
    STATE_PARTIALLY_OBSTRUCTED,
    STATE_POTENTIALLY_MISSING,
    STATE_POTENTIALLY_OBSTRUCTED,
    STATE_UNCERTAIN_INSUFFICIENT,
    ZERO_DETECTION_NOTICE,
    build_ai_inspection_conclusion,
    extract_expandable_findings,
)
from modules.reporting.pdf_generator import _build_pdf_story


def _story_text(rec: StoredInspectionRecord) -> str:
    story = _build_pdf_story(rec)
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

    for fl in story:
        _walk(fl)
    return "\n".join(parts)


def test_all_six_conclusion_states_and_zero_detection_safeguard() -> None:
    # 1. Clearly visible sign -> OBSERVED
    rec_clear = StoredInspectionRecord(
        inspection_id="C1",
        road_name="NH-48",
        segment_id="S1",
        location="",
        inspection_date="2026-12-26",
        inspector_name="Insp",
        input_type="video",
        total_detections=5,
        unique_signs_observed=1,
        sign_class_counts={"Sharp Curve": 5},
    )
    c1 = build_ai_inspection_conclusion(rec_clear)
    assert c1["assessment_status"] == STATE_OBSERVED
    assert c1["human_verification_required"] is False

    # 2. Partially obstructed sign (detected + obstruction evidence) -> PARTIALLY OBSERVED – OBSTRUCTED
    rec_part = StoredInspectionRecord(
        inspection_id="C2",
        road_name="NH-48",
        segment_id="S2",
        location="",
        inspection_date="2026-12-26",
        inspector_name="Insp",
        input_type="video",
        total_detections=3,
        unique_signs_observed=1,
        sign_class_counts={"Sharp Curve": 3},
        module_outputs={"obstruction": [{"status": "partial_obstruction", "obstruction_category": "vegetation"}]},
    )
    c2 = build_ai_inspection_conclusion(rec_part)
    assert c2["assessment_status"] == STATE_PARTIALLY_OBSTRUCTED
    assert c2["human_verification_required"] is True

    # 3. Completely obscured sign (0 detections + foliage context note like INSP_20261226_190913)
    rec_obsc = StoredInspectionRecord(
        inspection_id="INSP_20261226_190913_TEST",
        road_name="Synthetic Foliage Rd",
        segment_id="DEMO-MS-06",
        location="Demo",
        inspection_date="2026-12-26",
        inspector_name="Insp",
        input_type="video",
        total_detections=0,
        unique_signs_observed=0,
        potential_deficiencies=1,
        module_outputs={
            "missing_sign": {
                "is_sample_inventory": True,
                "inventory_freshness_status": "sample_data",
                "segment": {
                    "segment_id": "DEMO-MS-06",
                    "inventory_source": "DEMO_DATA_SYNTHETIC",
                    "description": "DEMO DATA - Obscured sign",
                    "notes": "Sign is obscured by foliage; requires verification.",
                },
                "coverage": {"total_frames_sampled": 60, "video_coverage_complete": True},
                "findings": [
                    {
                        "finding_id": "msf_9a5cd707",
                        "expected_sign": "sharp_curve",
                        "observed_status": "requires_inspector_verification",
                        "evidence_frame_refs": [],
                        "max_detection_confidence": None,
                        "reason": "Sample data only; confirm inventory accuracy.",
                        "verification_status": "pending",
                    }
                ],
            },
            "risk": {
                "findings": [
                    {
                        "finding_id": "risk_ms_msf_9a5cd707",
                        "deficiency_category": "uncertain_finding",
                        "severity_assessment": {"level": "Moderate", "score": 49.0},
                        "confidence": 0.4,
                        "priority": "Insufficient evidence",
                        "evidence_refs": ["segment:DEMO-MS-06"],
                        "priority_explanation": "Unverified sample inventory; zero detections.",
                        "verification_status": "pending",
                    }
                ]
            },
        },
    )
    c3 = build_ai_inspection_conclusion(rec_obsc)
    assert c3["assessment_status"] == STATE_POTENTIALLY_OBSTRUCTED
    assert ZERO_DETECTION_NOTICE in c3["what_ai_detected"]
    assert "POTENTIALLY MISSING" not in c3["assessment_status"]

    rows3 = extract_expandable_findings(rec_obsc)
    assert len(rows3) == 1
    assert rows3[0]["finding_id"] == "risk_ms_msf_9a5cd707"
    assert rows3[0]["human_verification_required"] == "Yes"

    # 4. No sign in footage (0 detections, no obstruction note) -> UNCERTAIN – INSUFFICIENT VISUAL EVIDENCE
    rec_none = StoredInspectionRecord(
        inspection_id="C4",
        road_name="Empty Road",
        segment_id="S4",
        location="",
        inspection_date="2026-12-26",
        inspector_name="Insp",
        input_type="video",
        total_detections=0,
        unique_signs_observed=0,
    )
    c4 = build_ai_inspection_conclusion(rec_none)
    assert c4["assessment_status"] == STATE_UNCERTAIN_INSUFFICIENT
    assert ZERO_DETECTION_NOTICE in c4["what_ai_detected"]

    # 5. Insufficient footage -> UNCERTAIN – INSUFFICIENT VISUAL EVIDENCE
    rec_short = StoredInspectionRecord(
        inspection_id="C5",
        road_name="Short Clip Rd",
        segment_id="S5",
        location="",
        inspection_date="2026-12-26",
        inspector_name="Insp",
        input_type="video",
        total_detections=0,
        unique_signs_observed=0,
        module_outputs={
            "missing_sign": {
                "is_sample_inventory": False,
                "inventory_freshness_status": "fresh",
                "coverage": {"total_frames_sampled": 2, "video_coverage_complete": False},
                "findings": [{"finding_id": "f5", "expected_sign": "sharp_curve", "observed_status": "uncertain_insufficient_footage"}],
            }
        },
    )
    c5 = build_ai_inspection_conclusion(rec_short)
    assert c5["assessment_status"] == STATE_UNCERTAIN_INSUFFICIENT

    # 6. Verified inventory + adequate coverage + expected sign absent -> POTENTIALLY MISSING
    rec_ver_miss = StoredInspectionRecord(
        inspection_id="C6",
        road_name="Verified Highway",
        segment_id="S6",
        location="",
        inspection_date="2026-12-26",
        inspector_name="Insp",
        input_type="video",
        total_detections=0,
        unique_signs_observed=0,
        module_outputs={
            "missing_sign": {
                "is_sample_inventory": False,
                "inventory_freshness_status": "fresh",
                "segment": {"segment_id": "S6", "inventory_source": "AUTHORITY_SURVEY"},
                "coverage": {"total_frames_sampled": 20, "video_coverage_complete": True},
                "findings": [{"finding_id": "f6", "expected_sign": "narrow_bridge", "observed_status": "potentially_missing"}],
            }
        },
    )
    c6 = build_ai_inspection_conclusion(rec_ver_miss)
    assert c6["assessment_status"] == STATE_POTENTIALLY_MISSING
    assert c6["human_verification_required"] is True

    # PDF includes AI Inspection Conclusion and zero-detection notice
    pdf_bytes = generate_inspection_pdf_bytes(rec_obsc)
    assert pdf_bytes.startswith(b"%PDF-") and len(pdf_bytes) > 1500
    txt = _story_text(rec_obsc)
    assert "AI Inspection Conclusion" in txt
    assert STATE_POTENTIALLY_OBSTRUCTED in txt
    assert ZERO_DETECTION_NOTICE in txt
