"""Comprehensive tests for Module 3 road video processing and frame analysis.

NOTE: All videos generated in this test suite are SYNTHETIC test fixtures built
with OpenCV for deterministic unit/integration testing—they are NOT real road
recordings and do NOT represent model detection accuracy.
"""

from __future__ import annotations

import json
import tracemalloc
from pathlib import Path
from typing import Any, List

import cv2
import numpy as np
import pytest

from config.settings import AppSettings
from modules.detection import (
    BoundingBox,
    DetectionResult,
    SignDetection,
    TrafficSignDetector,
    load_detection_config,
)
from modules.video_processing import (
    FrameSamplingConfig,
    InvalidVideoError,
    SignTrackManager,
    assess_frame_quality,
    compute_effective_frame_step,
    extract_frames_to_disk,
    extract_video_metadata,
    format_timestamp,
    iter_sampled_frames,
    process_road_video,
    temporary_video_file,
    validate_video_file,
)


def _create_synthetic_video(
    path: Path,
    width: int = 320,
    height: int = 240,
    fps: float = 10.0,
    num_frames: int = 20,
    fourcc_code: str = "MJPG",
    color_fn=None,
) -> Path:
    """Create a short SYNTHETIC video fixture for deterministic testing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*fourcc_code), fps, (width, height)
    )
    assert writer.isOpened(), f"OpenCV failed to open writer for {path}"
    for i in range(num_frames):
        if color_fn is not None:
            frame = color_fn(i, width, height)
        else:
            # Draw moving rectangle so frames have texture (not blank) and clear indices
            frame = np.full((height, width, 3), (80 + (i * 4) % 100, 110, 140), dtype=np.uint8)
            x = (i * 10) % max(1, width - 50)
            cv2.rectangle(frame, (x, 40), (x + 40, 80), (0, 200, 255), -1)
            cv2.putText(frame, f"F{i}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        writer.write(frame)
    writer.release()
    return path


class _ScriptedBoxes:
    def __init__(self, xyxy: List[List[float]], conf: List[float], cls_ids: List[int]) -> None:
        self.xyxy = np.asarray(xyxy, dtype=np.float32) if xyxy else np.zeros((0, 4), dtype=np.float32)
        self.conf = np.asarray(conf, dtype=np.float32)
        self.cls = np.asarray(cls_ids, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.xyxy)


class _ScriptedResult:
    def __init__(self, boxes: _ScriptedBoxes) -> None:
        self.boxes = boxes


class _ScriptedSignModel:
    """Deterministic stub matching Ultralytics interface (NOT a trained model)."""

    def __init__(self, names: dict, frame_outputs: List[tuple]) -> None:
        self.names = names
        self.task = "detect"
        self._outputs = frame_outputs
        self._call_idx = 0

    def predict(self, **kwargs: Any) -> List[_ScriptedResult]:
        if self._call_idx < len(self._outputs):
            xyxy, conf, cls_ids = self._outputs[self._call_idx]
        else:
            xyxy, conf, cls_ids = [], [], []
        self._call_idx += 1
        return [_ScriptedResult(_ScriptedBoxes(xyxy, conf, cls_ids))]


def _make_stub_detector(
    tmp_path: Path,
    isolated_settings: AppSettings,
    frame_outputs: List[tuple],
) -> TrafficSignDetector:
    cfg = load_detection_config()
    weights = tmp_path / "stub_signs.pt"
    weights.write_bytes(b"STUB_WEIGHTS_FOR_UNIT_TEST_ONLY")
    detector = TrafficSignDetector(
        weights_path=weights,
        config_path=cfg.config_path,
        device="cpu",
        app_settings=isolated_settings,
        model_loader=lambda _p: _ScriptedSignModel(cfg.class_names_map(), frame_outputs),
    )
    detector.load_model()
    return detector


def test_validate_and_metadata_valid_and_invalid_videos(
    tmp_path: Path, isolated_settings: AppSettings
) -> None:
    # Synthetic valid AVI
    avi_path = _create_synthetic_video(
        tmp_path / "synthetic_road.avi", width=320, height=240, fps=10.0, num_frames=15, fourcc_code="MJPG"
    )
    ok, msg, meta = validate_video_file(avi_path, isolated_settings)
    assert ok is True and meta is not None
    assert meta.resolution_label == "320x240"
    assert meta.fps == pytest.approx(10.0, rel=1e-2)
    assert meta.total_frames == 15
    assert meta.duration_seconds == pytest.approx(1.5, rel=1e-2)
    assert "320x240" in msg

    # Synthetic valid MP4 (mp4v)
    mp4_path = _create_synthetic_video(
        tmp_path / "synthetic_road.mp4", width=640, height=360, fps=20.0, num_frames=20, fourcc_code="mp4v"
    )
    mp4_meta = extract_video_metadata(mp4_path, isolated_settings)
    assert mp4_meta.format_extension == ".mp4"
    assert mp4_meta.resolution_label == "640x360"
    assert mp4_meta.fps == pytest.approx(20.0, rel=1e-2)

    # Unsupported extension
    txt_file = tmp_path / "not_a_video.txt"
    txt_file.write_text("hello", encoding="utf-8")
    ok_txt, msg_txt, meta_txt = validate_video_file(txt_file, isolated_settings)
    assert ok_txt is False and meta_txt is None
    assert "Unsupported" in msg_txt

    # Corrupted video file
    corrupt = tmp_path / "corrupt.mp4"
    corrupt.write_bytes(b"THIS_IS_NOT_A_VALID_VIDEO_STREAM")
    ok_bad, _, _ = validate_video_file(corrupt, isolated_settings)
    assert ok_bad is False

    # Zero-byte empty video file
    empty = tmp_path / "empty.avi"
    empty.write_bytes(b"")
    with pytest.raises(InvalidVideoError, match="empty"):
        extract_video_metadata(empty, isolated_settings)

    # Zero-frame video container
    zero_frames = _create_synthetic_video(
        tmp_path / "synthetic_zero_frames.avi", num_frames=0, fourcc_code="MJPG"
    )
    ok_zero, msg_zero, _ = validate_video_file(zero_frames, isolated_settings)
    assert ok_zero is False
    assert "zero" in msg_zero.lower() or "could not be opened" in msg_zero.lower()


def test_frame_sampling_modes_timestamps_and_resizing(
    tmp_path: Path, isolated_settings: AppSettings
) -> None:
    vid = _create_synthetic_video(
        tmp_path / "synthetic_20fps.avi", width=1280, height=720, fps=20.0, num_frames=40
    )

    # Interval sampling
    cfg_int = FrameSamplingConfig(
        sampling_mode="interval", frame_interval=10, max_frames=10, resize_max_width=640
    )
    frames_int = list(iter_sampled_frames(vid, cfg_int, app_settings=isolated_settings))
    indices = [info.frame_index for info, _ in frames_int]
    assert indices == [0, 10, 20, 30]
    assert [round(info.timestamp_sec, 2) for info, _ in frames_int] == [0.0, 0.5, 1.0, 1.5]
    assert frames_int[0][0].timestamp_formatted == "00:00:00.000"
    assert frames_int[2][0].timestamp_formatted == "00:00:01.000"
    assert frames_int[0][0].processed_width == 640
    assert frames_int[0][0].processed_height == 360

    # FPS sampling (2 FPS from 20 FPS -> step 10)
    cfg_fps = FrameSamplingConfig(sampling_mode="fps", target_fps=2.0, max_frames=10)
    assert compute_effective_frame_step(cfg_fps, 20.0) == 10

    # Time-based sampling (every 0.5 s at 20 FPS -> step 10)
    cfg_time = FrameSamplingConfig(sampling_mode="time", time_interval_sec=0.5, max_frames=10)
    assert compute_effective_frame_step(cfg_time, 20.0) == 10

    # Extract to disk check
    saved = extract_frames_to_disk(vid, tmp_path / "raw_out", cfg_int, app_settings=isolated_settings)
    assert len(saved) == 4
    assert all(Path(s.saved_raw_path).is_file() for s in saved if s.saved_raw_path)
    assert format_timestamp(3661.25) == "01:01:01.250"


def test_frame_quality_checks_detect_blank_and_dark_frames() -> None:
    cfg = FrameSamplingConfig(min_brightness=10.0, max_brightness=245.0)
    blank = np.zeros((100, 100, 3), dtype=np.uint8)
    q_blank = assess_frame_quality(blank, cfg)
    assert q_blank.is_blank is True
    assert q_blank.quality_status == "blank"

    noisy_dark = np.random.default_rng(0).integers(0, 10, size=(100, 100, 3), dtype=np.uint8)
    assert assess_frame_quality(noisy_dark, cfg).quality_status == "dark"


def test_iou_tracker_associates_same_sign_and_separates_classes() -> None:
    tracker = SignTrackManager(min_iou=0.30, max_frame_gap=2)

    d1 = SignDetection(
        detection_id="a1", class_id=10, class_name="No Entry", confidence=0.80,
        bbox=BoundingBox(100, 50, 160, 110, 320, 240), image_id="f0", timestamp="t0",
    )
    d2 = SignDetection(
        detection_id="b1", class_id=10, class_name="No Entry", confidence=0.92,
        bbox=BoundingBox(105, 52, 165, 112, 320, 240), image_id="f5", timestamp="t1",
    )
    d3 = SignDetection(
        detection_id="b2", class_id=9, class_name="Speed Limit", confidence=0.75,
        bbox=BoundingBox(105, 52, 165, 112, 320, 240), image_id="f5", timestamp="t1",
    )

    m1 = tracker.update([d1], frame_index=0, timestamp_sec=0.0, evidence_frame_path="f0.jpg")
    m2 = tracker.update([d2, d3], frame_index=5, timestamp_sec=0.5, evidence_frame_path="f5.jpg")

    # Same class & overlapping box keeps same track ID; different class gets new track ID.
    assert m1["a1"] == m2["b1"]
    assert m2["b2"] != m2["b1"]

    obs = tracker.get_observations()
    assert len(obs) == 2
    no_entry_obs = next(o for o in obs if o.class_name == "No Entry")
    assert no_entry_obs.observation_count == 2
    assert no_entry_obs.reliability == "consistent"
    assert no_entry_obs.first_frame_index == 0
    assert no_entry_obs.last_frame_index == 5
    assert no_entry_obs.evidence_frame_path == "f5.jpg"  # highest-confidence frame!

    speed_obs = next(o for o in obs if o.class_name == "Speed Limit")
    assert speed_obs.reliability == "single_observation"


def test_pipeline_with_missing_weights_never_mocks_detections(
    tmp_path: Path, isolated_settings: AppSettings
) -> None:
    vid = _create_synthetic_video(tmp_path / "synthetic_missing_w.avi", num_frames=10, fps=10.0)
    cfg = FrameSamplingConfig(sampling_mode="interval", frame_interval=5, max_frames=5)

    # Copy real detection config into isolated_settings so we explicitly test missing weights
    real_det_cfg = load_detection_config().config_path
    isolated_settings.model_config_dir.mkdir(parents=True, exist_ok=True)
    (isolated_settings.model_config_dir / real_det_cfg.name).write_bytes(
        real_det_cfg.read_bytes()
    )

    result = process_road_video(
        video_path=vid,
        sampling_config=cfg,
        weights_path=isolated_settings.model_weights_dir / "does_not_exist.pt",
        evidence_root=tmp_path / "evidence_frames",
        app_settings=isolated_settings,
    )
    assert result.model_available is False
    assert "not found" in result.model_status_message.lower()
    assert result.status == "frames_only_model_unavailable"
    assert result.frame_level_detections_total == 0
    assert result.unique_track_count == 0
    assert result.frames_extracted == 2
    assert (Path(result.evidence_dir) / "inspection_summary.json").is_file()


def test_pipeline_multi_sign_tracking_and_no_sign_video(
    tmp_path: Path, isolated_settings: AppSettings
) -> None:
    vid = _create_synthetic_video(tmp_path / "synthetic_signs.avi", width=320, height=240, fps=10.0, num_frames=15)
    cfg = FrameSamplingConfig(
        sampling_mode="interval", frame_interval=5, max_frames=10, resize_max_width=320, batch_size=2
    )
    # Script 3 sampled frames (0, 5, 10):
    # - Frame 0: No Entry + Speed Limit
    # - Frame 5: No Entry shifted slightly + Speed Limit shifted slightly
    # - Frame 10: No Entry shifted slightly (Speed Limit gone)
    detector = _make_stub_detector(
        tmp_path,
        isolated_settings,
        [
            ([[40, 40, 100, 100], [200, 60, 260, 120]], [0.85, 0.78], [10, 9]),
            ([[45, 42, 105, 102], [205, 62, 265, 122]], [0.91, 0.80], [10, 9]),
            ([[50, 44, 110, 104]], [0.87], [10]),
        ],
    )
    progress_events: List[float] = []
    result = process_road_video(
        video_path=vid,
        sampling_config=cfg,
        detector=detector,
        enable_tracking=True,
        tracking_min_iou=0.25,
        evidence_root=tmp_path / "evidence_frames",
        progress_callback=lambda p, _msg: progress_events.append(p),
        app_settings=isolated_settings,
    )
    assert result.status == "completed"
    assert result.model_available is True
    assert result.frames_extracted == 3
    assert result.frame_level_detections_total == 5
    assert result.unique_track_count == 2
    assert result.repeated_detection_count == 3
    assert progress_events and progress_events[-1] == 1.0

    # Ensure unique inspection evidence folder contains summary, CSV, raw & annotated frames
    insp_dir = Path(result.evidence_dir)
    assert (insp_dir / "inspection_summary.json").is_file()
    assert (insp_dir / "tracked_observations.csv").is_file()
    payload = json.loads((insp_dir / "inspection_summary.json").read_text(encoding="utf-8"))
    assert "tracking_disclaimer" in payload
    assert all(
        Path(r.frame_info.saved_annotated_path).is_file()
        for r in result.frames
        if r.frame_info.saved_annotated_path
    )

    # Video with no signs
    no_sign_detector = _make_stub_detector(tmp_path, isolated_settings, [])
    empty_res = process_road_video(
        video_path=vid,
        sampling_config=cfg,
        detector=no_sign_detector,
        evidence_root=tmp_path / "evidence_frames",
        app_settings=isolated_settings,
    )
    assert empty_res.status == "completed_no_detections"
    assert empty_res.frame_level_detections_total == 0
    # Ensure distinct inspection IDs never overwrite previous runs
    assert empty_res.inspection_id != result.inspection_id


def test_streaming_memory_stays_bounded_and_temp_file_cleans_up(
    tmp_path: Path, isolated_settings: AppSettings
) -> None:
    # 120-frame synthetic video; sample only every 20th frame (6 frames).
    vid = _create_synthetic_video(
        tmp_path / "synthetic_long.avi", width=640, height=480, fps=30.0, num_frames=120
    )
    cfg = FrameSamplingConfig(
        sampling_mode="interval", frame_interval=20, max_frames=6, resize_max_width=640
    )

    tracemalloc.start()
    count = 0
    for _info, _frame in iter_sampled_frames(vid, cfg, app_settings=isolated_settings):
        count += 1
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert count == 6
    # Peak Python heap stayed well below full decoded video size (120 * 640*480*3 ≈ 110 MB)
    assert peak < 40 * 1024 * 1024

    # Verify temp upload copy is cleaned up automatically
    raw_bytes = vid.read_bytes()
    with temporary_video_file(raw_bytes, "upload.avi", isolated_settings) as temp_p:
        assert temp_p.is_file()
        assert temp_p.parent == isolated_settings.processed_videos_dir
    assert not temp_p.exists()
