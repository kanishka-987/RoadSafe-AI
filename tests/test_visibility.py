"""Controlled synthetic degradation tests for Module 4 visibility assessment.

NOTE: All sign images in this suite are SYNTHETIC OpenCV shapes created to
verify deterministic image-quality math and multi-metric heuristic behaviour.
No human-labelled condition accuracy is claimed.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from config.settings import AppSettings
from modules.detection import BoundingBox, DetectionResult, SignDetection
from modules.video_processing import (
    ExtractedFrameInfo,
    FrameDetectionRecord,
    FrameQualityMetrics,
    FrameSamplingConfig,
    VideoInspectionResult,
    VideoMetadata,
)
from modules.visibility import (
    InvalidROIError,
    assess_detection_result,
    assess_sign_crop,
    assess_temporal_visibility,
    assess_video_inspection,
    extract_sign_roi,
    load_visibility_thresholds,
)


def _make_synthetic_road_with_sign(
    canvas_w: int = 320,
    canvas_h: int = 240,
    sign_box: tuple[int, int, int, int] = (90, 50, 230, 190),
) -> np.ndarray:
    """Create a crisp SYNTHETIC warning-sign scene (red border + white interior + black bar)."""
    img = np.full((canvas_h, canvas_w, 3), (120, 130, 135), dtype=np.uint8)
    x1, y1, x2, y2 = sign_box
    # High-contrast red-bordered sign with sharp internal symbol bars
    cv2.rectangle(img, (x1, y1), (x2, y2), (30, 30, 220), -1)
    pad = max(6, (x2 - x1) // 10)
    cv2.rectangle(img, (x1 + pad, y1 + pad), (x2 - pad, y2 - pad), (245, 245, 245), -1)
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    bar_w = max(4, (x2 - x1) // 12)
    cv2.rectangle(img, (cx - bar_w, y1 + pad * 2), (cx + bar_w, y2 - pad * 2), (15, 15, 15), -1)
    cv2.rectangle(img, (x1 + pad * 2, cy - bar_w), (x2 - pad * 2, cy + bar_w), (15, 15, 15), -1)
    return img


def test_clear_sign_reports_no_basic_concern_and_preserves_original() -> None:
    scene = _make_synthetic_road_with_sign()
    original_copy = scene.copy()
    thresholds = load_visibility_thresholds()

    assessment = assess_sign_crop(
        image=scene,
        bbox=(90, 50, 230, 190),
        class_name="Crossroad Ahead",
        inspection_id="test_insp",
        detection_id="det_clear",
        thresholds=thresholds,
    )
    assert np.array_equal(scene, original_copy), "Input image must not be mutated."
    assert assessment.condition_observation.condition_label == "No basic quality concern detected"
    assert assessment.condition_observation.model_prediction_used is False
    assert assessment.visibility_concerns == []
    assert assessment.evidence_strength == "strong"
    assert assessment.measured_quality.roi_width == 140
    assert assessment.measured_quality.roi_height == 140


def test_controlled_blur_dark_low_contrast_bright_and_faded_degradations() -> None:
    clear_scene = _make_synthetic_road_with_sign()
    bbox = (90, 50, 230, 190)
    thresholds = load_visibility_thresholds()

    # Blurred
    blurred = cv2.GaussianBlur(clear_scene, (25, 25), sigmaX=9.0)
    res_blur = assess_sign_crop(blurred, bbox, thresholds=thresholds)
    assert "Possible blur" in res_blur.visibility_concerns
    assert res_blur.measured_quality.laplacian_variance < thresholds.min_laplacian_variance

    # Dark
    dark = (clear_scene.astype(np.float32) * 0.15).astype(np.uint8)
    res_dark = assess_sign_crop(dark, bbox, thresholds=thresholds)
    assert "Low-light / dark exposure" in res_dark.visibility_concerns
    assert res_dark.environmental_visibility.low_light_detected is True

    # Low contrast
    low_c = np.clip(128.0 + (clear_scene.astype(np.float32) - 128.0) * 0.12, 0, 255).astype(np.uint8)
    res_low_c = assess_sign_crop(low_c, bbox, thresholds=thresholds)
    assert "Possible low contrast" in res_low_c.visibility_concerns

    # Bright / glare
    bright = np.clip(clear_scene.astype(np.float32) * 0.4 + 195.0, 0, 255).astype(np.uint8)
    res_bright = assess_sign_crop(bright, bbox, thresholds=thresholds)
    assert "Bright glare / overexposure" in res_bright.visibility_concerns
    assert res_bright.environmental_visibility.glare_or_overexposure is True

    # Faded (desaturate while keeping brightness & edges legible)
    hsv = cv2.cvtColor(clear_scene, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] *= 0.08
    faded = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    res_faded = assess_sign_crop(faded, bbox, thresholds=thresholds)
    assert res_faded.condition_observation.possible_fading is True
    assert res_faded.condition_observation.condition_label == "Possible fading"


def test_compressed_truncated_small_and_invalid_rois() -> None:
    scene = _make_synthetic_road_with_sign()
    thresholds = load_visibility_thresholds()

    # Heavy JPEG compression
    ok, buf = cv2.imencode(".jpg", scene, [int(cv2.IMWRITE_JPEG_QUALITY), 5])
    assert ok
    compressed = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    res_comp = assess_sign_crop(compressed, (90, 50, 230, 190), thresholds=thresholds)
    assert res_comp.measured_quality.noise_estimate >= 0.0
    assert res_comp.assessment_explanation

    # Partially cropped / touching boundary
    res_trunc = assess_sign_crop(scene, (0, 50, 140, 190), thresholds=thresholds)
    assert res_trunc.condition_observation.possible_truncation is True
    assert res_trunc.evidence_strength == "limited"

    # Very small sign region (20x20 = 400 px < 1600 px)
    small_scene = _make_synthetic_road_with_sign(sign_box=(100, 100, 120, 120))
    res_small = assess_sign_crop(small_scene, (100, 100, 120, 120), thresholds=thresholds)
    assert res_small.measured_quality.is_low_resolution is True
    assert res_small.evidence_strength == "limited"

    # Invalid / empty ROIs
    with pytest.raises(InvalidROIError):
        extract_sign_roi(np.array([], dtype=np.uint8), (0, 0, 10, 10), thresholds)
    with pytest.raises(InvalidROIError):
        extract_sign_roi(scene, (50, 50, 50, 100), thresholds)
    with pytest.raises(InvalidROIError):
        extract_sign_roi(scene, (500, 500, 600, 600), thresholds)


def test_module2_detection_result_and_module3_temporal_integration(
    tmp_path: Path, isolated_settings: AppSettings
) -> None:
    clear_scene = _make_synthetic_road_with_sign()
    blurred_scene = cv2.GaussianBlur(clear_scene, (25, 25), sigmaX=9.0)
    thresholds = load_visibility_thresholds()

    # Module 2 DetectionResult integration
    bbox = BoundingBox(90, 50, 230, 190, 320, 240)
    det_res = DetectionResult(
        image_id="road.png",
        image_width=320,
        image_height=240,
        detections=[
            SignDetection(
                detection_id="d_01",
                class_id=8,
                class_name="Crossroad Ahead",
                confidence=0.91,
                bbox=bbox,
                image_id="road.png",
                timestamp="2026-12-26T00:00:00+00:00",
            )
        ],
    )
    img_assessments = assess_detection_result(
        clear_scene, det_res, inspection_id="img_01", thresholds=thresholds, save_crops_dir=tmp_path / "crops"
    )
    assert len(img_assessments) == 1
    assert Path(img_assessments[0].crop_path).is_file()

    # Temporal aggregation: 2 sharp frames + 1 motion-blurred frame -> blur is TRANSIENT!
    obs1 = assess_sign_crop(clear_scene, bbox, class_name="Crossroad Ahead", track_id="trk_001", detection_id="f0", frame_number=0, timestamp_sec=0.0, thresholds=thresholds)
    obs2 = assess_sign_crop(blurred_scene, bbox, class_name="Crossroad Ahead", track_id="trk_001", detection_id="f5", frame_number=5, timestamp_sec=0.5, thresholds=thresholds)
    obs3 = assess_sign_crop(clear_scene, bbox, class_name="Crossroad Ahead", track_id="trk_001", detection_id="f10", frame_number=10, timestamp_sec=1.0, thresholds=thresholds)
    temporal = assess_temporal_visibility([obs1, obs2, obs3], thresholds=thresholds)
    assert len(temporal) == 1
    assert "Possible blur" in temporal[0].transient_concerns
    assert "Possible blur" not in temporal[0].persistent_concerns
    assert temporal[0].best_frame_number in (0, 10)  # never selects blurred frame 5!

    # End-to-end Module 3 VideoInspectionResult integration + exports
    f0_path = tmp_path / "f0.jpg"
    cv2.imwrite(str(f0_path), clear_scene)
    f5_path = tmp_path / "f5.jpg"
    cv2.imwrite(str(f5_path), blurred_scene)

    vid_meta = VideoMetadata(
        file_path="synthetic.avi", filename="synthetic.avi", format_extension=".avi",
        codec_fourcc="MJPG", width=320, height=240, fps=10.0, total_frames=10,
        duration_seconds=1.0, file_size_mb=0.1, is_readable=True,
    )
    q_dummy = FrameQualityMetrics(brightness=120.0, blur_score=200.0, is_blank=False, quality_status="good")
    vid_result = VideoInspectionResult(
        inspection_id="insp_vis_test",
        video_metadata=vid_meta,
        sampling_config=FrameSamplingConfig(),
        evidence_dir=str(tmp_path),
        status="completed",
        model_available=True,
        model_status_message="test",
        tracking_enabled=True,
        frame_level_detections_total=2,
        unique_track_count=1,
        frames=[
            FrameDetectionRecord(
                frame_info=ExtractedFrameInfo(0, 0.0, 320, 240, 320, 240, q_dummy, saved_raw_path=str(f0_path)),
                detection_count=1,
                detections=[{"detection_id": "d0", "track_id": "trk_001", "class_id": 8, "class_name": "Crossroad Ahead", "bbox": bbox.to_dict()}],
            ),
            FrameDetectionRecord(
                frame_info=ExtractedFrameInfo(5, 0.5, 320, 240, 320, 240, q_dummy, saved_raw_path=str(f5_path)),
                detection_count=1,
                detections=[{"detection_id": "d5", "track_id": "trk_001", "class_id": 8, "class_name": "Crossroad Ahead", "bbox": bbox.to_dict()}],
            ),
        ],
    )
    out = assess_video_inspection(
        vid_result, thresholds=thresholds, output_dir=tmp_path / "vis_out", app_settings=isolated_settings
    )
    json_payload = json.loads(Path(out["json_report_path"]).read_text(encoding="utf-8"))
    assert json_payload["model_damage_classifier_used"] is False
    assert json_payload["total_assessments"] == 2
    assert json_payload["tracked_sign_count"] == 1
    assert Path(out["csv_report_path"]).is_file()
