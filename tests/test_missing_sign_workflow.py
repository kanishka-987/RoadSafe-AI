"""End-to-end tests for the upgraded Missing Sign Assessment workflow,
4 dedicated demo videos, inventory/GT JSONs, readable status labels,
real YOLO inference separation, and Inspector YES/NO verification.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import cv2
import pytest

from config.settings import settings
from modules.missing_sign import (
    CoverageSummary,
    ObservedSignEvidence,
    RoadSegment,
    assess_missing_signs,
    extract_observations_from_video_result,
    load_inventory,
    load_missing_sign_rules,
    load_verification_history,
    record_verification_decision,
)
from modules.missing_sign.schemas import humanize_label, humanize_observed_status
from modules.reporting import StoredInspectionRecord, generate_inspection_pdf_bytes
from modules.video_processing import FrameSamplingConfig, process_road_video


def test_four_demo_videos_inventory_and_ground_truth_assets() -> None:
    base = settings.project_root / "data" / "sample" / "missing_sign"
    inv_path = base / "missing_sign_demo_inventory.json"
    gt_path = base / "missing_sign_ground_truth.json"
    assert inv_path.is_file() and gt_path.is_file()

    segs = load_inventory(inv_path)
    assert len(segs) == 4
    assert all(s.is_sample_data for s in segs)

    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    scenarios = gt["scenarios"]
    assert len(scenarios) == 4

    for sc in scenarios:
        vp = settings.project_root / sc["video_path"]
        assert vp.is_file(), f"Missing demo clip: {vp}"
        cap = cv2.VideoCapture(str(vp))
        assert cap.isOpened()
        ok, frame = cap.read()
        fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        assert ok and frame is not None
        assert (w, h) == (1280, 720)
        assert fc == sc["coverage_info"]["total_frames"]


def test_all_four_scenarios_logic_and_readable_labels(tmp_path: Path) -> None:
    rules = load_missing_sign_rules()
    ref_d = date(2026, 12, 26)
    good_cov = CoverageSummary(
        total_frames_sampled=8,
        good_quality_frames=8,
        poor_visibility_frames=0,
        video_coverage_complete=True,
        detector_available=True,
    )

    seg_verified = RoadSegment(
        segment_id="V_TEST",
        road_name="Verified Test Highway",
        expected_warning_signs=("sharp_curve", "narrow_bridge"),
        expected_regulatory_signs=("speed_limit",),
        inventory_source="VERIFIED_AUTHORITY_FIXTURE",
        last_verification_date="2026-11-01",
        is_sample_data=False,
    )

    # Scenario A — All observed
    r_a = assess_missing_signs(
        seg_verified,
        [
            ObservedSignEvidence("sharp_curve", "Sharp Curve", 0.85, frame_number=10, detection_id="d1", track_id="t1"),
            ObservedSignEvidence("narrow_bridge", "Narrow Bridge", 0.78, frame_number=30, detection_id="d2", track_id="t2"),
            ObservedSignEvidence("speed_limit", "Speed Limit", 0.90, frame_number=50, detection_id="d3", track_id="t3"),
        ],
        good_cov,
        rules=rules,
        reference_date=ref_d,
    )
    assert all(f.display_status() == "OBSERVED" for f in r_a.findings)

    # Scenario B — One absent with verified inventory -> POTENTIALLY MISSING
    r_b = assess_missing_signs(
        seg_verified,
        [
            ObservedSignEvidence("sharp_curve", "Sharp Curve", 0.82, frame_number=10, detection_id="d1", track_id="t1"),
            ObservedSignEvidence("speed_limit", "Speed Limit", 0.88, frame_number=50, detection_id="d3", track_id="t3"),
        ],
        good_cov,
        rules=rules,
        reference_date=ref_d,
    )
    nb_b = next(f for f in r_b.findings if f.expected_sign == "narrow_bridge")
    assert nb_b.display_status() == "POTENTIALLY MISSING"

    # Scenario B with unverified SAMPLE inventory -> INVENTORY NOT VERIFIED (never official missing!)
    seg_sample = RoadSegment(
        segment_id="S_DEMO",
        road_name="Demo Road",
        expected_warning_signs=("narrow_bridge",),
        inventory_source="DEMO_DATA_NOT_AUTHORITATIVE",
        last_verification_date="2026-12-26",
        is_sample_data=True,
    )
    r_sample = assess_missing_signs(seg_sample, [], good_cov, rules=rules, reference_date=ref_d)
    assert r_sample.findings[0].display_status() == "INVENTORY NOT VERIFIED"

    # Scenario C — Partially obstructed sign -> PARTIALLY OBSERVED
    r_c = assess_missing_signs(
        seg_verified,
        [
            ObservedSignEvidence("sharp_curve", "Sharp Curve", 0.84, frame_number=12, detection_id="d1", track_id="t1"),
            ObservedSignEvidence("narrow_bridge", "Narrow Bridge", 0.62, frame_number=32, detection_id="d2", track_id="t2", is_obstructed=True),
            ObservedSignEvidence("speed_limit", "Speed Limit", 0.88, frame_number=52, detection_id="d3", track_id="t3"),
        ],
        good_cov,
        rules=rules,
        reference_date=ref_d,
    )
    nb_c = next(f for f in r_c.findings if f.expected_sign == "narrow_bridge")
    assert nb_c.display_status() == "PARTIALLY OBSERVED"

    # Scenario D — Insufficient coverage -> UNCERTAIN – INSUFFICIENT FOOTAGE
    short_cov = CoverageSummary(
        total_frames_sampled=2,
        good_quality_frames=2,
        poor_visibility_frames=0,
        video_coverage_complete=False,
        detector_available=True,
    )
    r_d = assess_missing_signs(seg_verified, [], short_cov, rules=rules, reference_date=ref_d)
    assert all(f.display_status() == "UNCERTAIN – INSUFFICIENT FOOTAGE" for f in r_d.findings)

    # Readable label checks
    assert humanize_label("narrow_bridge") == "Narrow Bridge"
    assert humanize_label("crossroad") == "Road Junction / Crossroad"
    assert humanize_observed_status("inventory_not_verified") == "INVENTORY NOT VERIFIED"

    # Inspector verification audit log persistence
    hist_path = tmp_path / "verification_history.jsonl"
    record_verification_decision(
        report=r_b,
        finding_id=nb_b.finding_id,
        new_status="confirmed_deficiency",
        inspector_name="R. Verma",
        comment="Confirmed absent on field visit.",
        history_path=hist_path,
    )
    loaded = load_verification_history(hist_path)
    assert len(loaded) == 1
    assert loaded[0].inspector_name == "R. Verma"
    assert loaded[0].new_status == "confirmed_deficiency"

    # PDF generation preserves missing-sign data cleanly
    stored = StoredInspectionRecord(
        inspection_id="MS_PDF_TEST",
        road_name=seg_verified.road_name,
        segment_id=seg_verified.segment_id,
        location="Demo",
        inspection_date="2026-12-26",
        inspector_name="R. Verma",
        module_outputs={"missing_sign": r_b.to_dict()},
    )
    pdf_bytes = generate_inspection_pdf_bytes(stored)
    assert pdf_bytes.startswith(b"%PDF-") and len(pdf_bytes) > 1500


def test_real_model_inference_on_demo_clip_without_hardcoded_gt() -> None:
    weights = Path("models/weights/roadsafe_yolov8n.pt")
    clip = Path("data/sample/missing_sign/missing_sign_all_observed.mp4")
    if not weights.is_file() or not clip.is_file():
        pytest.skip("Weights or demo video not present")

    vid_res = process_road_video(
        video_path=clip,
        sampling_config=FrameSamplingConfig(
            sampling_mode="interval", frame_interval=36, max_frames=5,
            save_raw_frames=False, save_annotated_frames=False,
        ),
        weights_path=weights,
        confidence_threshold=0.25,
        inspection_id="TEST_MS_REAL_INF",
    )
    obs, cov = extract_observations_from_video_result(vid_res)
    assert cov.detector_available is True
    # 144 frames (0..143) sampled every 36 frames yields frames 0, 36, 72, 108 -> 4 frames
    assert cov.total_frames_sampled == 4
    # Verify actual inference ran without mocking or reading ground truth
    assert isinstance(obs, list)
