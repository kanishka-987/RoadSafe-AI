"""Tests for direct image & video upload workflows across individual analysis pages."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from dashboard.components.sample_library import load_sample_video_manifest
from modules.obstruction import assess_video_obstructions
from modules.video_processing import (
    FrameSamplingConfig,
    InvalidVideoError,
    process_road_video,
    validate_video_file,
)
from modules.visibility import assess_video_inspection
from config.settings import settings


APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_all_video_enabled_pages_render_without_errors() -> None:
    app = AppTest.from_file(str(APP_PATH), default_timeout=25)
    app.run()
    for page_key in (
        "nav_btn_traffic_sign_detection",
        "nav_btn_sign_visibility_and_condition",
        "nav_btn_obstruction_analysis",
        "nav_btn_missing_sign_assessment",
    ):
        app.sidebar.button(key=page_key).click().run()
        assert not app.exception, f"Page {page_key} raised: {app.exception}"


def test_sample_video_manifest_loads_all_categories() -> None:
    entries = load_sample_video_manifest(settings)
    assert len(entries) >= 39
    cats = {e.get("category") for e in entries}
    for required in (
        "Traffic Sign Detection",
        "Visibility & Condition",
        "Obstruction Analysis",
        "Missing Sign Assessment",
        "Complete Road Inspection",
    ):
        assert required in cats


def test_visibility_and_obstruction_video_pipelines_on_real_sample_clips(tmp_path: Path) -> None:
    weights = Path("models/weights/roadsafe_yolov8n.pt")
    if not weights.is_file():
        pytest.skip("Trained weights not present")

    vis_sample = Path("data/sample/visibility_condition/visibility_low_light.mp4")
    obs_sample = Path("data/sample/obstruction_analysis/obstruction_tree_branches.mp4")
    clr_sample = Path("data/sample/obstruction_analysis/obstruction_clear_unobstructed.mp4")

    for sp in (vis_sample, obs_sample, clr_sample):
        ok, msg, meta = validate_video_file(sp)
        assert ok and meta is not None, msg

    # Run visibility & obstruction pipelines cleanly without mocking detections
    vid_res_vis = process_road_video(
        video_path=vis_sample,
        sampling_config=FrameSamplingConfig(
            sampling_mode="interval", frame_interval=60, max_frames=5,
            save_raw_frames=False, save_annotated_frames=False,
        ),
        weights_path=weights,
        confidence_threshold=0.25,
        inspection_id="TEST_VIS_VID",
    )
    assert vid_res_vis.frames_extracted == 5
    if vid_res_vis.frame_level_detections_total > 0:
        v_rep = assess_video_inspection(vid_res_vis)
        assert "assessments" in v_rep

    vid_res_obs = process_road_video(
        video_path=obs_sample,
        sampling_config=FrameSamplingConfig(
            sampling_mode="interval", frame_interval=60, max_frames=5,
            save_raw_frames=False, save_annotated_frames=False,
        ),
        weights_path=weights,
        confidence_threshold=0.25,
        inspection_id="TEST_OBS_VID",
    )
    assert vid_res_obs.frames_extracted == 5
    if vid_res_obs.frame_level_detections_total > 0:
        o_rep = assess_video_obstructions(vid_res_obs)
        assert "assessments" in o_rep

    # Unsupported, corrupt, and zero-frame video checks
    bad_ext = tmp_path / "notes.txt"
    bad_ext.write_text("not a video", encoding="utf-8")
    assert not validate_video_file(bad_ext)[0]

    corrupt = tmp_path / "corrupt.mp4"
    corrupt.write_bytes(b"corrupt-bytes")
    assert not validate_video_file(corrupt)[0]

    empty_vid = tmp_path / "empty.avi"
    wr = cv2.VideoWriter(str(empty_vid), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (320, 240))
    wr.release()
    with pytest.raises(InvalidVideoError):
        process_road_video(empty_vid, FrameSamplingConfig(), weights_path=weights)

    # Blank no-sign video produces zero false positives
    blank_vid = tmp_path / "blank.mp4"
    wr2 = cv2.VideoWriter(str(blank_vid), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
    for _ in range(10):
        wr2.write(np.full((240, 320, 3), 120, dtype=np.uint8))
    wr2.release()
    b_res = process_road_video(
        blank_vid,
        FrameSamplingConfig(frame_interval=5, max_frames=2, save_raw_frames=False, save_annotated_frames=False),
        weights_path=weights,
        inspection_id="TEST_BLANK_VID",
    )
    assert b_res.frame_level_detections_total == 0
