"""Controlled 10-scenario tests for Module 6 missing-sign intelligence.

NOTE: All segments and observations in this suite are SYNTHETIC controlled test
fixtures designed to validate false-positive and false-negative safeguards.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from config.settings import AppSettings
from modules.missing_sign import (
    CoverageSummary,
    InspectorContext,
    InventoryValidationError,
    ObservedSignEvidence,
    RoadSegment,
    assess_missing_signs,
    load_inventory_csv,
    load_inventory_json,
    load_missing_sign_rules,
    load_verification_history,
    record_verification_decision,
)


def _verified_segment(
    seg_id: str = "VER-001",
    warning: tuple[str, ...] = ("sharp_curve",),
    regulatory: tuple[str, ...] = (),
    temporary: tuple[str, ...] = (),
    hazards: tuple[str, ...] = (),
    last_verified: str = "2026-11-01",
    source: str = "TEST_VERIFIED_INVENTORY",
    is_sample: bool = False,
) -> RoadSegment:
    return RoadSegment(
        segment_id=seg_id,
        road_name="Test Verified Corridor",
        known_hazards=hazards,
        expected_warning_signs=warning,
        expected_regulatory_signs=regulatory,
        expected_temporary_signs=temporary,
        inventory_source=source,
        last_verification_date=last_verified,
        is_sample_data=is_sample,
    )


def _good_coverage(frames: int = 8) -> CoverageSummary:
    return CoverageSummary(
        total_frames_sampled=frames,
        good_quality_frames=frames,
        poor_visibility_frames=0,
        video_coverage_complete=True,
        detector_available=True,
    )


def test_sample_inventory_csv_and_json_load_and_validate() -> None:
    base = Path(__file__).resolve().parent.parent / "data" / "inventory"
    csv_segs = load_inventory_csv(base / "sample_inventory.csv")
    json_segs = load_inventory_json(base / "sample_inventory.json")
    assert len(csv_segs) == 3
    assert len(json_segs) == 3
    assert all(s.is_sample_data for s in csv_segs)
    assert all(s.is_sample_data for s in json_segs)


def test_invalid_inventory_rejected(tmp_path: Path) -> None:
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text(
        "segment_id,road_name,start_lat,last_verification_date\n"
        "SEG-1,Road A,120.0,2026-01-01\n",
        encoding="utf-8",
    )
    with pytest.raises(InventoryValidationError, match="start_lat"):
        load_inventory_csv(bad_csv)

    dup_json = tmp_path / "dup.json"
    dup_json.write_text(
        '{"segments":[{"segment_id":"S1","road_name":"A"},{"segment_id":"S1","road_name":"B"}]}',
        encoding="utf-8",
    )
    with pytest.raises(InventoryValidationError, match="Duplicate"):
        load_inventory_json(dup_json)


def test_ten_controlled_missing_sign_scenarios(
    tmp_path: Path, isolated_settings: AppSettings
) -> None:
    rules = load_missing_sign_rules()
    ref_date = date(2026, 12, 26)

    # 1. Expected sign present
    seg1 = _verified_segment(warning=("sharp_curve",))
    r1 = assess_missing_signs(
        seg1,
        [ObservedSignEvidence("sharp_curve", "Sharp Curve", 0.88, frame_number=2, detection_id="d1", track_id="t1")],
        _good_coverage(),
        rules=rules,
        reference_date=ref_date,
    )
    assert r1.findings[0].observed_status == "observed"

    # 2. Expected sign genuinely absent from complete simulated coverage
    r2 = assess_missing_signs(
        seg1, [], _good_coverage(frames=10), rules=rules, reference_date=ref_date
    )
    assert r2.findings[0].observed_status == "potentially_missing"

    # 3. Sign present but detector only hits below confidence threshold (possible miss)
    r3 = assess_missing_signs(
        seg1,
        [ObservedSignEvidence("sharp_curve", "Sharp Curve", 0.25, frame_number=4, detection_id="d2")],
        _good_coverage(),
        rules=rules,
        reference_date=ref_date,
    )
    assert r3.findings[0].observed_status == "requires_inspector_verification"

    # 4. Sign partially obstructed (still observed, with obstruction caveat in explanation)
    r4 = assess_missing_signs(
        seg1,
        [ObservedSignEvidence("sharp_curve", "Sharp Curve", 0.65, frame_number=5, detection_id="d3", track_id="t2", is_obstructed=True)],
        _good_coverage(),
        rules=rules,
        reference_date=ref_date,
    )
    assert r4.findings[0].observed_status == "observed"
    assert "obstruction" in r4.findings[0].reason.lower()

    # 5. Incomplete video coverage / single frame -> MUST NOT claim potentially_missing
    r5_inc = assess_missing_signs(
        seg1,
        [],
        CoverageSummary(total_frames_sampled=8, good_quality_frames=8, poor_visibility_frames=0, video_coverage_complete=False),
        rules=rules,
        reference_date=ref_date,
    )
    assert r5_inc.findings[0].observed_status == "uncertain_insufficient_footage"

    r5_single = assess_missing_signs(
        seg1, [], _good_coverage(frames=1), rules=rules, reference_date=ref_date
    )
    assert r5_single.findings[0].observed_status == "uncertain_insufficient_footage"

    # 6. Incorrect / sample inventory -> guarded with requires_inspector_verification
    seg_sample = _verified_segment(warning=("narrow_bridge",), is_sample=True, source="SAMPLE_DATA_NOT_AUTHORITATIVE")
    r6 = assess_missing_signs(
        seg_sample, [], _good_coverage(), rules=rules, reference_date=ref_date
    )
    assert r6.findings[0].observed_status == "requires_inspector_verification"
    assert r6.inventory_freshness_status == "sample_data"

    # 7. Duplicate sign observations across frames -> deduplicated single finding with unique frame/track refs
    r7 = assess_missing_signs(
        seg1,
        [
            ObservedSignEvidence("sharp_curve", "Sharp Curve", 0.80, frame_number=0, detection_id="d1", track_id="t1"),
            ObservedSignEvidence("sharp_curve", "Sharp Curve", 0.90, frame_number=5, detection_id="d2", track_id="t1"),
            ObservedSignEvidence("sharp_curve", "Sharp Curve", 0.85, frame_number=10, detection_id="d3", track_id="t1"),
        ],
        _good_coverage(),
        rules=rules,
        reference_date=ref_date,
    )
    assert len(r7.findings) == 1
    assert r7.findings[0].evidence_frame_refs == [0, 5, 10]
    assert r7.findings[0].track_refs == ["t1"]

    # 8. Outdated inventory (> 365 days old) -> guarded
    seg_old = _verified_segment(warning=("narrow_bridge",), last_verified="2024-01-01")
    r8 = assess_missing_signs(
        seg_old, [], _good_coverage(), rules=rules, reference_date=ref_date
    )
    assert r8.inventory_freshness_status == "outdated"
    assert r8.findings[0].observed_status == "requires_inspector_verification"

    # 9. Multiple signs within one road segment (1 observed, 1 potentially missing)
    seg_multi = _verified_segment(warning=("sharp_curve", "narrow_bridge"), regulatory=("speed_limit",))
    r9 = assess_missing_signs(
        seg_multi,
        [
            ObservedSignEvidence("sharp_curve", "Sharp Curve", 0.9, frame_number=1, detection_id="m1", track_id="tm1"),
            ObservedSignEvidence("speed_limit", "Speed Limit", 0.85, frame_number=3, detection_id="m2", track_id="tm2"),
        ],
        _good_coverage(),
        rules=rules,
        reference_date=ref_date,
    )
    status_by_sign = {f.expected_sign: f.observed_status for f in r9.findings}
    assert status_by_sign["sharp_curve"] == "observed"
    assert status_by_sign["speed_limit"] == "observed"
    assert status_by_sign["narrow_bridge"] == "potentially_missing"

    # 10. Temporary diversion signage triggered via inspector context advisory
    seg_wz = _verified_segment(warning=(), temporary=())
    r10 = assess_missing_signs(
        seg_wz,
        [],
        _good_coverage(),
        inspector_context=InspectorContext(temporary_conditions=("temporary_diversion",)),
        rules=rules,
        reference_date=ref_date,
        output_dir=tmp_path / "ms_out",
    )
    assert any(f.expected_sign == "diversion_ahead" for f in r10.findings)
    div_finding = next(f for f in r10.findings if f.expected_sign == "diversion_ahead")
    assert div_finding.requirement_basis == "context_advisory"
    assert div_finding.observed_status == "requires_inspector_verification"

    # Verify append-only inspector verification history
    hist_file = tmp_path / "ms_out" / "verification_history.jsonl"
    record_verification_decision(
        r10, div_finding.finding_id, "confirmed_deficiency", "Inspector A", "Diversion sign missing on site.", hist_file
    )
    record_verification_decision(
        r10, div_finding.finding_id, "reinspection_requested", "Inspector B", "Re-check after contractor fix.", hist_file
    )
    history = load_verification_history(hist_file)
    assert len(history) == 2
    assert history[0].new_status == "confirmed_deficiency"
    assert history[1].previous_status == "confirmed_deficiency"
    assert history[1].new_status == "reinspection_requested"
    assert (tmp_path / "ms_out" / "missing_sign_report.json").is_file()
    assert (tmp_path / "ms_out" / "missing_sign_report.csv").is_file()
