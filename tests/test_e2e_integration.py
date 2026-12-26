"""Module 11 End-to-End Integration, Controlled Demo, Failure & Security Tests.

Tests the full RoadSafe AI pipeline across Modules 1–10 using isolated `tmp_path`
storage and clearly labelled SYNTHETIC fixtures (never touches existing DB,
datasets, weights, or inspection history).
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from config.settings import AppSettings
from dashboard.components.views import load_cached_detector
from modules.detection import (
    IncompatibleModelError,
    ModelNotFoundError,
    TrafficSignDetector,
)
from modules.distance_assessment import (
    HazardRecord,
    Point3D,
    SignObservationInput,
    estimate_monocular_ground_plane_distance,
    evaluate_warning_adequacy,
    load_distance_references,
    measure_pixel_distance,
)
from modules.missing_sign import (
    CoverageSummary,
    InventoryValidationError,
    ObservedSignEvidence,
    RoadSegment,
    assess_missing_signs,
    load_inventory_csv,
    load_verification_history,
    record_verification_decision,
)
from modules.obstruction import assess_sign_obstruction
from modules.reporting import (
    InspectionDatabase,
    StoredInspectionRecord,
    detections_to_df,
    export_dataset_csv,
    extract_map_records,
    generate_inspection_pdf,
    missing_signs_to_df,
    obstructions_to_df,
    risk_to_df,
    safe_output_path,
    store_evidence_file,
    visibility_to_df,
)
from modules.risk_assessment import (
    apply_inspector_feedback,
    assess_inspection_risks,
    from_distance_assessment,
    from_missing_sign_finding,
    from_obstruction_assessment,
    from_visibility_assessment,
    load_risk_audit_history,
)
from modules.video_processing import (
    FrameSamplingConfig,
    InvalidVideoError,
    process_road_video,
    validate_video_file,
)
from modules.visibility import assess_sign_crop
from utils.validators import validate_image_bytes


class _FakeTensor:
    def __init__(self, data):
        self._data = np.asarray(data, dtype=np.float32)

    def cpu(self):
        return self

    def numpy(self):
        return self._data


class _StubBoxes:
    def __init__(self, xyxy, conf, cls):
        self.xyxy = _FakeTensor(xyxy)
        self.conf = _FakeTensor(conf)
        self.cls = _FakeTensor(cls)

    def __len__(self) -> int:
        return len(self.xyxy._data)


class _StubSignModel:
    """Minimal stub YOLO detector emitting deterministic traffic-sign boxes (SYNTHETIC)."""

    task = "detect"
    names = {0: "sharp_curve", 1: "speed_limit"}

    def __init__(self, box_xyxy=(210, 140, 430, 340), cls_id=0, conf=0.88):
        self._box = box_xyxy
        self._cls = cls_id
        self._conf = conf

    def predict(self, **_kwargs):
        boxes = _StubBoxes([self._box], [self._conf], [self._cls])
        return [SimpleNamespace(boxes=boxes)]


def _make_synthetic_sign_bgr(add_foliage: bool = False) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    canvas = np.full((480, 640, 3), (175, 195, 210), dtype=np.uint8)
    pts = np.array([(320, 150), (230, 310), (410, 310)], dtype=np.int32)
    cv2.fillPoly(canvas, [pts], (245, 245, 245))
    cv2.polylines(canvas, [pts], True, (30, 30, 215), 12)
    cv2.ellipse(canvas, (335, 260), (35, 45), 0, 180, 290, (25, 25, 25), 8)
    bbox = (224, 144, 416, 316)
    if add_foliage:
        for ox in range(300, 455, 16):
            for oy in range(145, 315, 16):
                cv2.ellipse(canvas, (ox, oy), (18, 13), 25, 0, 360, (25, 135, 35), -1)
    return canvas, bbox


def _write_synthetic_video(path: Path, frame_bgr: np.ndarray, frames: int = 15) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (640, 480))
    for i in range(frames):
        f = frame_bgr.copy()
        cv2.putText(f, f"SYNTH {i}", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        writer.write(f)
    writer.release()
    return path


def test_full_22_step_e2e_pipeline_and_restart_persistence(tmp_path: Path) -> None:
    """Verify data flows across Modules 1–10 and persists after simulated restart."""
    # Step 1–6: Inputs & validation
    obs_bgr, bbox = _make_synthetic_sign_bgr(add_foliage=True)
    ok, buf = cv2.imencode(".png", obs_bgr)
    assert ok
    assert validate_image_bytes(buf.tobytes(), "synth_road.png").is_valid

    vid_path = _write_synthetic_video(tmp_path / "synth_road.avi", obs_bgr, frames=15)
    v_ok, _, _ = validate_video_file(vid_path)
    assert v_ok

    # Fake weights file strictly for stub loader
    weights = tmp_path / "stub_sign_model.pt"
    weights.write_bytes(b"stub-weights")
    detector = TrafficSignDetector(
        weights_path=weights,
        model_loader=lambda _p: _StubSignModel(box_xyxy=bbox, cls_id=0, conf=0.89),
    )
    detector.load_model()

    # Step 7–10: Video extraction + detection + tracking (isolated inside tmp_path)
    test_settings = AppSettings(project_root=tmp_path)
    vid_res = process_road_video(
        video_path=vid_path,
        sampling_config=FrameSamplingConfig(
            sampling_mode="interval",
            frame_interval=5,
            max_frames=3,
            save_raw_frames=True,
            save_annotated_frames=True,
        ),
        detector=detector,
        inspection_id="E2E_INSP_01",
        app_settings=test_settings,
    )
    assert vid_res.frames_extracted == 3
    assert vid_res.frame_level_detections_total == 3

    # Step 11–12: Visibility & Obstruction
    vis_res = assess_sign_crop(obs_bgr, bbox, class_name="Sharp Curve", inspection_id="E2E_INSP_01")
    obs_res = assess_sign_obstruction(
        obs_bgr,
        bbox,
        class_name="Sharp Curve",
        inspection_id="E2E_INSP_01",
        evidence_output_dir=tmp_path / "obs_ev",
    )
    assert obs_res.obstruction_category == "vegetation"

    # Step 13: Missing-sign comparison (speed_limit missing, sharp_curve observed)
    seg = RoadSegment(
        segment_id="SEG_E2E",
        road_name="E2E Test Road",
        known_hazards=("sharp_curve",),
        expected_warning_signs=("sharp_curve",),
        expected_regulatory_signs=("speed_limit",),
        inventory_source="SYNTHETIC_INVENTORY",
        last_verification_date=date.today().isoformat(),
    )
    ms_obs = [
        ObservedSignEvidence(
            sign_code="sharp_curve",
            class_name="Sharp Curve",
            confidence=0.89,
            frame_number=0,
            timestamp_sec=0.0,
            detection_id="d0",
            track_id="trk_0",
        )
    ]
    ms_cov = CoverageSummary(
        total_frames_sampled=10,
        good_quality_frames=10,
        poor_visibility_frames=0,
        video_coverage_complete=True,
        detector_available=True,
        video_duration_sec=10.0,
    )
    ms_rep = assess_missing_signs(seg, ms_obs, ms_cov, inspection_id="E2E_INSP_01")
    ms_statuses = {f.expected_sign: f.observed_status for f in ms_rep.findings}
    assert ms_statuses["sharp_curve"] == "observed"
    assert ms_statuses["speed_limit"] == "potentially_missing"

    # Step 14: Distance assessment (known GT)
    dist_res = evaluate_warning_adequacy(
        sign=SignObservationInput("S1", "sharp_curve", "Sharp Curve", "SEG_E2E", position_3d=Point3D(0, 0, 0)),
        hazards=[HazardRecord("H1", "sharp_curve", "SEG_E2E", position_3d=Point3D(0, 80, 0))],
        road_type="national_highway",
        speed_kmh=80.0,
        inspection_id="E2E_INSP_01",
        references=load_distance_references(),
        allow_unverified_demo_reference=True,
    )
    assert dist_res.measurement.distance_value == pytest.approx(80.0)
    assert dist_res.adequacy_assessment == "Potentially inadequate"

    # Step 15–17: Risk prioritisation + inspector override audit
    candidates = [
        c
        for c in (
            from_visibility_assessment(vis_res, segment_id="SEG_E2E"),
            from_obstruction_assessment(obs_res, segment_id="SEG_E2E"),
            from_distance_assessment(dist_res, segment_id="SEG_E2E"),
            *[from_missing_sign_finding(f) for f in ms_rep.findings],
        )
        if c is not None
    ]
    risk_rep = assess_inspection_risks(candidates, inspection_id="E2E_INSP_01")
    assert len(risk_rep.findings) >= 2

    audit_path = tmp_path / "risk_audit.jsonl"
    target_finding = risk_rep.findings[0]
    original_ai_prio = target_finding.ai_priority
    apply_inspector_feedback(
        risk_rep,
        target_finding.finding_id,
        inspector_name="QA Lead",
        action_type="override_priority",
        explanation="Elevated manually after field review.",
        override_priority="Critical inspection priority",
        audit_log_path=audit_path,
    )
    assert target_finding.ai_priority == original_ai_prio
    assert len(load_risk_audit_history(audit_path)) == 1

    # Step 18–20: Persist to SQLite + deduplicated evidence + PDF + 6 CSVs
    db_path = tmp_path / "inspections.db"
    db = InspectionDatabase(db_path)
    ev_src = Path(obs_res.evidence_image_path)
    dedup_1_path, created_1 = store_evidence_file(
        source_path=ev_src,
        inspection_id="E2E_INSP_01",
        evidence_type="obstruction",
        evidence_root=tmp_path / "ev_store",
    )
    dedup_2_path, created_2 = store_evidence_file(
        source_path=ev_src,
        inspection_id="E2E_INSP_01",
        evidence_type="obstruction",
        evidence_root=tmp_path / "ev_store",
    )
    assert created_1 is True and created_2 is False
    assert dedup_1_path == dedup_2_path

    rec = StoredInspectionRecord(
        inspection_id="E2E_INSP_01",
        road_name="E2E Test Road",
        segment_id="SEG_E2E",
        location="Synthetic Corridor",
        inspection_date=date.today().isoformat(),
        inspector_name="QA Lead",
        input_type="video",
        unique_signs_observed=1,
        total_detections=vid_res.frame_level_detections_total,
        potential_deficiencies=len(risk_rep.findings),
        pending_verifications=len(risk_rep.findings),
        sign_class_counts={"Sharp Curve": 1},
        deficiency_category_counts=risk_rep.category_counts(),
        priority_counts=risk_rep.priority_counts(),
        evidence_paths=[str(dedup_1_path)],
        module_outputs={
            "video": vid_res.to_dict(),
            "visibility": [vis_res.to_dict()],
            "obstruction": [obs_res.to_dict()],
            "missing_sign": ms_rep.to_dict(),
            "distance": [dist_res.to_dict()],
            "risk": risk_rep.to_dict(),
            "gps": {"lat": 12.9716, "lon": 77.5946},
        },
    )
    db.insert_inspection(rec)

    # PDF generation & non-empty valid PDF header
    pdf_path = tmp_path / "e2e_report.pdf"
    generate_inspection_pdf(rec, pdf_path)
    assert pdf_path.is_file() and pdf_path.read_bytes().startswith(b"%PDF")

    # All CSV exports succeed
    export_dir = tmp_path / "csvs"
    assert not detections_to_df(rec).empty
    assert not visibility_to_df(rec).empty
    assert not obstructions_to_df(rec).empty
    assert not missing_signs_to_df(rec).empty
    assert not risk_to_df(rec).empty
    csv_out = export_dataset_csv(risk_to_df(rec), export_dir, "risk_e2e.csv")
    assert csv_out.is_file()

    # Step 21–22: Simulated restart — fresh DB instance reads record back + mapping works
    db_restarted = InspectionDatabase(db_path)
    loaded = db_restarted.get_inspection("E2E_INSP_01")
    assert loaded is not None
    assert loaded.road_name == "E2E Test Road"
    pts, _, no_gps = extract_map_records([loaded])
    assert len(pts) == 1 and len(no_gps) == 0


def test_edge_cases_and_security_safeguards(tmp_path: Path) -> None:
    """Verify graceful failure handling and security safeguards."""
    # Missing weights raise explicit ModelNotFoundError (even via cached helper)
    missing_w = tmp_path / "does_not_exist.pt"
    custom_settings = AppSettings(project_root=tmp_path)
    with pytest.raises(ModelNotFoundError):
        load_cached_detector(missing_w, custom_settings)

    # Corrupt image rejected
    assert not validate_image_bytes(b"not-an-image", "fake.png").is_valid

    # Corrupt video rejected without crashing FFmpeg
    bad_vid = tmp_path / "corrupt.mp4"
    bad_vid.write_bytes(b"garbage_bytes_not_a_video")
    ok, msg, _ = validate_video_file(bad_vid)
    assert not ok and msg

    # Unsupported video format rejected
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("hello", encoding="utf-8")
    ok_txt, _, _ = validate_video_file(txt_file)
    assert not ok_txt

    # Zero-frame video rejected gracefully
    empty_vid = tmp_path / "empty.avi"
    writer = cv2.VideoWriter(str(empty_vid), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (320, 240))
    writer.release()
    with pytest.raises(InvalidVideoError):
        process_road_video(empty_vid, FrameSamplingConfig(), weights_path=missing_w)

    # Malformed inventory CSV raises InventoryValidationError
    bad_inv = tmp_path / "bad_inv.csv"
    bad_inv.write_text("foo,bar\n1,2\n", encoding="utf-8")
    with pytest.raises(InventoryValidationError):
        load_inventory_csv(bad_inv)

    # Pixel-only distance never reports metres
    px_meas = measure_pixel_distance((0, 0), (100, 0))
    assert px_meas.units == "px"

    # Missing calibration / invalid GPS never crash
    pts, _, without_gps = extract_map_records(
        [
            StoredInspectionRecord(
                inspection_id="NO_GPS_01",
                road_name="No GPS Road",
                segment_id="S0",
                location="",
                inspection_date=date.today().isoformat(),
                inspector_name="QA",
                module_outputs={},
            )
        ]
    )
    assert len(pts) == 0 and len(without_gps) == 1

    # Path traversal rejected
    for unsafe in ("../escape.csv", "sub/../../x.pdf", "C:\\Windows\\win.ini", "/etc/passwd"):
        with pytest.raises(ValueError):
            safe_output_path(tmp_path, unsafe)

    # Duplicate inspection ID overwrite prevented by default
    db = InspectionDatabase(tmp_path / "dup.db")
    rec = StoredInspectionRecord(
        inspection_id="DUP_01",
        road_name="Road A",
        segment_id="S1",
        location="",
        inspection_date=date.today().isoformat(),
        inspector_name="QA",
    )
    db.insert_inspection(rec)
    with pytest.raises(FileExistsError):
        db.insert_inspection(rec)

    # Validate that allow_overwrite=True preserves linked report_references & evidence_files
    # (guards against SQLite INSERT OR REPLACE ON DELETE CASCADE wipe bug)
    dummy_ev = tmp_path / "ev_keep.png"
    dummy_ev.write_bytes(b"evidence-bytes")
    db.register_evidence_file("DUP_01", "obstruction", dummy_ev, "deadbeef1234")
    db.register_report_reference("DUP_01", "pdf", tmp_path / "dup_report.pdf")
    rec.status = "in_review"
    rec.comments = ["Audit status updated"]
    db.insert_inspection(rec, allow_overwrite=True)
    reloaded_dup = db.get_inspection("DUP_01")
    assert reloaded_dup is not None and reloaded_dup.status == "in_review"
    assert len(db.list_report_references("DUP_01")) == 1
    _, is_new_ev = db.register_evidence_file("DUP_01", "obstruction", dummy_ev, "deadbeef1234")
    assert is_new_ev is False

    # Missing evidence image inside PDF does not crash report generation
    rec_missing_ev = StoredInspectionRecord(
        inspection_id="MISS_EV_01",
        road_name="Road B",
        segment_id="S2",
        location="",
        inspection_date=date.today().isoformat(),
        inspector_name="QA",
        evidence_paths=[str(tmp_path / "missing_evidence.png")],
    )
    pdf_out = tmp_path / "missing_ev.pdf"
    generate_inspection_pdf(rec_missing_ev, pdf_out)
    assert pdf_out.is_file() and pdf_out.read_bytes().startswith(b"%PDF")

    # Incompatible generic COCO model rejected
    class _FakeCocoModel:
        task = "detect"
        names = {
            0: "person",
            1: "bicycle",
            2: "car",
            3: "motorcycle",
            4: "airplane",
            5: "bus",
            6: "truck",
        }

    coco_w = tmp_path / "yolov8n_coco.pt"
    coco_w.write_bytes(b"coco")
    coco_det = TrafficSignDetector(weights_path=coco_w, model_loader=lambda _p: _FakeCocoModel())
    with pytest.raises(IncompatibleModelError):
        coco_det.load_model()


def test_controlled_demo_scenarios_end_to_end() -> None:
    """Validate that `scripts/run_validation_suite.py` passes all 4 scenarios cleanly."""
    from scripts.run_validation_suite import (
        run_scenario_1_missing_sign,
        run_scenario_2_obstructed_sign,
        run_scenario_3_insufficient_distance,
        run_scenario_4_poor_visibility,
    )
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        assert run_scenario_1_missing_sign(base)["passed"] is True
        assert run_scenario_2_obstructed_sign(base)["passed"] is True
        assert run_scenario_3_insufficient_distance(base)["passed"] is True
        assert run_scenario_4_poor_visibility(base)["passed"] is True
