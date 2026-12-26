"""Controlled geometric and synthetic obstruction tests (Module 5).

NOTE: All images in this suite are SYNTHETIC OpenCV fixtures with known exact
geometry—they do NOT represent accuracy on real-world Indian road imagery.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from config.settings import AppSettings
from modules.detection import BoundingBox, DetectionResult, SignDetection
from modules.obstruction import (
    AuxiliaryObstructionDetector,
    CandidateObject,
    ObstructionError,
    assess_detection_result_obstructions,
    assess_sign_obstruction,
    assess_video_obstructions,
    evaluate_obstruction_predictions,
    load_obstruction_config,
    validate_temporal_obstructions,
)
from modules.video_processing import (
    ExtractedFrameInfo,
    FrameDetectionRecord,
    FrameQualityMetrics,
    FrameSamplingConfig,
    VideoInspectionResult,
    VideoMetadata,
)


def _make_synthetic_sign_scene(w: int = 320, h: int = 240, sign_box=(100, 60, 200, 160)) -> np.ndarray:
    """Create a clean SYNTHETIC red/white road sign on neutral grey background."""
    img = np.full((h, w, 3), (125, 130, 135), dtype=np.uint8)
    x1, y1, x2, y2 = sign_box
    cv2.rectangle(img, (x1, y1), (x2, y2), (30, 30, 210), -1)
    cv2.rectangle(img, (x1 + 10, y1 + 10), (x2 - 10, y2 - 10), (240, 240, 240), -1)
    return img


def test_fully_visible_and_nearby_non_overlapping_vehicle() -> None:
    scene = _make_synthetic_sign_scene()
    original = scene.copy()
    cfg = load_obstruction_config()

    nearby_car = CandidateObject(
        object_id="car_1",
        raw_label="car",
        category="parked_vehicle",
        confidence=0.92,
        bbox=(220, 100, 310, 200),  # adjacent, ZERO overlap with (100,60,200,160)
    )
    res = assess_sign_obstruction(
        image=scene,
        sign_bbox=(100, 60, 200, 160),
        class_name="Stop",
        candidate_objects=[nearby_car],
        config=cfg,
    )
    assert np.array_equal(scene, original), "Source image must be preserved unchanged."
    assert res.status == "no_obstruction_detected"
    assert res.obstruction_category == "none"
    assert res.estimated_overlap_ratio == pytest.approx(0.0)
    assert res.spatial_relations[0].is_potential_obstruction is False
    assert res.spatial_relations[0].relative_position == "nearby_right"


def test_partial_substantial_and_mask_based_obstructions() -> None:
    scene = _make_synthetic_sign_scene()
    cfg = load_obstruction_config()

    # Partial bbox overlap: 20x100 / 100x100 = 0.20 (between 0.10 and 0.35)
    partial_pole = CandidateObject(
        object_id="pole_1",
        raw_label="pole",
        category="pole",
        confidence=0.80,
        bbox=(100, 40, 120, 200),
    )
    res_part = assess_sign_obstruction(scene, (100, 60, 200, 160), candidate_objects=[partial_pole], config=cfg)
    assert res_part.status == "partial_obstruction"
    assert res_part.obstruction_category == "pole"
    assert res_part.estimated_overlap_ratio == pytest.approx(0.20)
    assert res_part.measurement_basis == "bounding_box_approximation"
    assert res_part.estimated_visible_ratio is None  # no fake exact % from bbox!
    assert "top" in res_part.spatial_relations[0].boundary_edges_crossed
    assert "bottom" in res_part.spatial_relations[0].boundary_edges_crossed

    # Substantial mask overlap: exact 50% pixel mask inside sign box
    mask = np.zeros((240, 320), dtype=np.uint8)
    mask[60:160, 100:150] = 255
    seg_board = CandidateObject(
        object_id="board_1",
        raw_label="billboard",
        category="advertisement_board",
        confidence=0.90,
        bbox=(80, 50, 150, 170),
        mask=mask,
    )
    res_sub = assess_sign_obstruction(scene, (100, 60, 200, 160), candidate_objects=[seg_board], config=cfg)
    assert res_sub.status == "substantial_obstruction"
    assert res_sub.measurement_basis == "segmentation_mask"
    assert res_sub.estimated_overlap_ratio == pytest.approx(0.50)
    assert res_sub.estimated_visible_ratio == pytest.approx(0.50)


def test_vegetation_crossing_vs_contained_green_and_green_informatory_sign() -> None:
    scene = _make_synthetic_sign_scene()
    cfg = load_obstruction_config()

    # Exterior green foliage encroaching across the LEFT boundary into ~40% of sign
    veg_scene = scene.copy()
    cv2.rectangle(veg_scene, (40, 70), (140, 150), (30, 180, 30), -1)  # BGR vivid green
    res_veg = assess_sign_obstruction(
        veg_scene, (100, 60, 200, 160), class_name="Sharp Curve", config=cfg
    )
    assert res_veg.vegetation_result is not None
    assert res_veg.vegetation_result.crosses_boundary is True
    assert res_veg.vegetation_result.is_potential_obstruction is True
    assert res_veg.obstruction_category == "vegetation"
    assert res_veg.status == "substantial_obstruction"

    # Interior-only green patch (no exterior foliage crossing sign border) -> suppressed!
    inner_green = scene.copy()
    cv2.rectangle(inner_green, (125, 85), (175, 135), (30, 180, 30), -1)
    res_inner = assess_sign_obstruction(
        inner_green, (100, 60, 200, 160), class_name="Sharp Curve", config=cfg
    )
    assert res_inner.vegetation_result is not None
    assert res_inner.vegetation_result.crosses_boundary is False
    assert res_inner.status == "no_obstruction_detected"

    # Green informatory direction board skipped to avoid false vegetation alerts
    res_dir = assess_sign_obstruction(
        veg_scene, (100, 60, 200, 160), class_name="Direction / Destination Sign", config=cfg
    )
    assert res_dir.status == "no_obstruction_detected"


def test_object_behind_sign_small_sign_and_overlapping_signs() -> None:
    scene = _make_synthetic_sign_scene()
    cfg = load_obstruction_config()

    # Huge bus/wall enclosing the entire sign box -> depth-ambiguous, flagged uncertain!
    bg_bus = CandidateObject(
        object_id="bus_bg",
        raw_label="bus",
        category="parked_vehicle",
        confidence=0.88,
        bbox=(20, 10, 300, 230),
    )
    res_bg = assess_sign_obstruction(scene, (100, 60, 200, 160), candidate_objects=[bg_bus], config=cfg)
    assert res_bg.status == "uncertain"
    assert res_bg.spatial_relations[0].is_depth_ambiguous is True
    assert res_bg.manual_verification_status == "required"

    # Small sign (20x20 = 400 px < 1600 px) -> uncertain
    res_small = assess_sign_obstruction(scene, (100, 60, 120, 80), config=cfg)
    assert res_small.status == "uncertain"
    assert res_small.manual_verification_status == "required"

    # Multiple overlapping Module 2 signs detected automatically as sibling sign overlap
    det_res = DetectionResult(
        image_id="multi.png",
        image_width=320,
        image_height=240,
        detections=[
            SignDetection("s1", 10, "No Entry", 0.9, BoundingBox(100, 60, 200, 160, 320, 240), "multi.png", "t"),
            SignDetection("s2", 9, "Speed Limit", 0.85, BoundingBox(170, 60, 270, 160, 320, 240), "multi.png", "t"),
        ],
    )
    multi = assess_detection_result_obstructions(scene, det_res, config=cfg)
    assert len(multi) == 2
    assert multi[0].obstruction_category == "other_traffic_sign"
    assert multi[0].estimated_overlap_ratio == pytest.approx(0.30)

    # Invalid empty box raises cleanly
    with pytest.raises(ObstructionError):
        assess_sign_obstruction(scene, (50, 50, 50, 100), config=cfg)


def test_temporal_validation_evidence_export_and_evaluation(
    tmp_path: Path, isolated_settings: AppSettings
) -> None:
    scene = _make_synthetic_sign_scene()
    veg_scene = scene.copy()
    cv2.rectangle(veg_scene, (40, 70), (140, 150), (30, 180, 30), -1)
    cfg = load_obstruction_config()

    # Auxiliary detector gracefully reports unavailable when weights missing
    aux = AuxiliaryObstructionDetector(cfg)
    assert aux.load() is False

    # Case A: 1 obstructed frame out of 3 -> one_frame_anomaly
    a1 = assess_sign_obstruction(veg_scene, (100, 60, 200, 160), track_id="trk_a", frame_number=0, config=cfg)
    a2 = assess_sign_obstruction(scene, (100, 60, 200, 160), track_id="trk_a", frame_number=5, config=cfg)
    a3 = assess_sign_obstruction(scene, (100, 60, 200, 160), track_id="trk_a", frame_number=10, config=cfg)
    t_a = validate_temporal_obstructions([a1, a2, a3], config=cfg)[0]
    assert t_a.temporal_status == "one_frame_anomaly"

    # Case B: 2 of 3 frames obstructed -> persistent_obstruction
    b1 = assess_sign_obstruction(veg_scene, (100, 60, 200, 160), track_id="trk_b", frame_number=0, config=cfg)
    b2 = assess_sign_obstruction(veg_scene, (100, 60, 200, 160), track_id="trk_b", frame_number=5, config=cfg)
    b3 = assess_sign_obstruction(scene, (100, 60, 200, 160), track_id="trk_b", frame_number=10, config=cfg)
    t_b = validate_temporal_obstructions([b1, b2, b3], config=cfg)[0]
    assert t_b.temporal_status == "persistent_obstruction"
    assert t_b.dominant_category == "vegetation"

    # Full Module 3 video integration + saved evidence image + JSON/CSV reports
    f0 = tmp_path / "f0.jpg"
    cv2.imwrite(str(f0), veg_scene)
    meta = VideoMetadata("s.avi", "s.avi", ".avi", "MJPG", 320, 240, 10.0, 10, 1.0, 0.1, True)
    q = FrameQualityMetrics(120.0, 200.0, False, "good")
    vid = VideoInspectionResult(
        inspection_id="insp_obs",
        video_metadata=meta,
        sampling_config=FrameSamplingConfig(),
        evidence_dir=str(tmp_path),
        status="completed",
        model_available=True,
        model_status_message="ok",
        tracking_enabled=True,
        frames=[
            FrameDetectionRecord(
                frame_info=ExtractedFrameInfo(0, 0.0, 320, 240, 320, 240, q, saved_raw_path=str(f0)),
                detection_count=1,
                detections=[{"detection_id": "d0", "track_id": "trk_1", "class_id": 0, "class_name": "Sharp Curve", "confidence": 0.9, "bbox": {"x1": 100, "y1": 60, "x2": 200, "y2": 160}}],
            )
        ],
    )
    rep = assess_video_obstructions(vid, config=cfg, output_dir=tmp_path / "obs_out", app_settings=isolated_settings)
    assert Path(rep["json_report_path"]).is_file()
    assert Path(rep["csv_report_path"]).is_file()
    ev_img = rep["assessments"][0].evidence_image_path
    assert ev_img is not None and Path(ev_img).is_file()
    payload = json.loads(Path(rep["json_report_path"]).read_text(encoding="utf-8"))
    assert "disclaimer" in payload

    # Honest evaluation helper (precision, recall, FPR)
    metrics = evaluate_obstruction_predictions(
        ground_truth_obstructed=[True, True, False, False],
        predicted_obstructed=[True, False, True, False],
    )
    assert metrics.precision == pytest.approx(0.5)
    assert metrics.recall == pytest.approx(0.5)
    assert metrics.false_positive_rate == pytest.approx(0.5)
    assert evaluate_obstruction_predictions([], []).precision is None
