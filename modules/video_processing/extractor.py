"""Memory-efficient streaming video frame extraction, sampling, and quality checks.

Uses `cv2.VideoCapture` sequentially with `cap.grab()` to skip non-selected
frames cheaply without decoding unused pixel arrays or loading the full video
into RAM.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import cv2
import numpy as np

from config.settings import AppSettings, settings
from modules.video_processing.metadata import extract_video_metadata
from modules.video_processing.schemas import (
    ExtractedFrameInfo,
    FrameQualityMetrics,
    FrameSamplingConfig,
    InvalidVideoError,
    VideoMetadata,
)


def compute_effective_frame_step(
    config: FrameSamplingConfig,
    source_fps: float,
) -> int:
    """Resolve sampling configuration (`interval`, `fps`, or `time`) to frame step."""
    if config.sampling_mode == "interval":
        return max(1, int(config.frame_interval))

    if source_fps <= 0.0:
        return max(1, int(config.frame_interval))

    if config.sampling_mode == "fps":
        target = config.target_fps if config.target_fps is not None else 1.0
        return max(1, int(round(source_fps / target)))

    # sampling_mode == "time"
    interval_sec = config.time_interval_sec if config.time_interval_sec is not None else 1.0
    return max(1, int(round(source_fps * interval_sec)))


def resize_frame_keep_aspect(
    frame_bgr: np.ndarray,
    max_width: Optional[int] = None,
    max_height: Optional[int] = None,
) -> np.ndarray:
    """Downscale a BGR frame proportionally if it exceeds configured bounds."""
    h, w = frame_bgr.shape[:2]
    scale = 1.0
    if max_width is not None and w > max_width:
        scale = min(scale, max_width / float(w))
    if max_height is not None and h > max_height:
        scale = min(scale, max_height / float(h))
    if scale >= 1.0:
        return frame_bgr

    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


def assess_frame_quality(
    frame_bgr: np.ndarray,
    config: FrameSamplingConfig,
) -> FrameQualityMetrics:
    """Compute lightweight brightness, blur (Laplacian variance), and blank checks."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray))
    std_dev = float(np.std(gray))
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    is_blank = std_dev < 1.0

    if is_blank:
        status = "blank"
    elif brightness < config.min_brightness:
        status = "dark"
    elif brightness > config.max_brightness:
        status = "overexposed"
    elif config.min_blur_variance > 0.0 and blur_score < config.min_blur_variance:
        status = "blurred"
    else:
        status = "good"

    return FrameQualityMetrics(
        brightness=brightness,
        blur_score=blur_score,
        is_blank=is_blank,
        quality_status=status,
    )


def save_frame_bgr(
    frame_bgr: np.ndarray,
    output_path: Path,
    jpeg_quality: int = 90,
) -> Path:
    """Save a BGR frame to disk cleanly as JPEG or PNG."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ext = output_path.suffix.lower()
    if ext in (".jpg", ".jpeg"):
        ok = cv2.imwrite(
            str(output_path),
            frame_bgr,
            [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)],
        )
    else:
        ok = cv2.imwrite(str(output_path), frame_bgr)
    if not ok:
        raise RuntimeError(f"Failed to write frame image to '{output_path}'.")
    return output_path


def iter_sampled_frames(
    video_path: Path,
    config: FrameSamplingConfig,
    metadata: Optional[VideoMetadata] = None,
    app_settings: AppSettings = settings,
) -> Iterator[Tuple[ExtractedFrameInfo, np.ndarray]]:
    """Yield `(ExtractedFrameInfo, frame_bgr)` one sampled frame at a time.

    Never loads the entire video into memory; guarantees `cap.release()`.
    """
    meta = metadata or extract_video_metadata(video_path, app_settings=app_settings)
    step = compute_effective_frame_step(config, meta.fps)
    use_time_gate = config.sampling_mode == "time" and config.time_interval_sec is not None and meta.fps <= 0.0
    next_time_sec = 0.0

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise InvalidVideoError(f"Failed to open video stream: '{video_path}'.")

    frame_index = 0
    yielded = 0
    try:
        while yielded < config.max_frames:
            if not cap.grab():
                break

            if use_time_gate:
                pos_sec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0) / 1000.0
                if frame_index > 0 and pos_sec < next_time_sec:
                    frame_index += 1
                    continue
                next_time_sec = pos_sec + float(config.time_interval_sec or 1.0)
            else:
                if frame_index % step != 0:
                    frame_index += 1
                    continue

            ok, frame_bgr = cap.retrieve()
            if not ok or frame_bgr is None or frame_bgr.size == 0:
                frame_index += 1
                continue

            orig_h, orig_w = frame_bgr.shape[:2]
            if meta.fps > 0.0:
                timestamp_sec = frame_index / meta.fps
            else:
                timestamp_sec = max(
                    0.0, float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0) / 1000.0
                )

            processed = resize_frame_keep_aspect(
                frame_bgr,
                max_width=config.resize_max_width,
                max_height=config.resize_max_height,
            )
            proc_h, proc_w = processed.shape[:2]
            quality = assess_frame_quality(processed, config)

            info = ExtractedFrameInfo(
                frame_index=frame_index,
                timestamp_sec=timestamp_sec,
                original_width=orig_w,
                original_height=orig_h,
                processed_width=proc_w,
                processed_height=proc_h,
                quality=quality,
            )
            yield info, processed
            yielded += 1
            frame_index += 1
    finally:
        cap.release()


def extract_frames_to_disk(
    video_path: Path,
    output_dir: Path,
    config: FrameSamplingConfig,
    metadata: Optional[VideoMetadata] = None,
    app_settings: AppSettings = settings,
) -> List[ExtractedFrameInfo]:
    """Stream sampled frames from a video and save them cleanly to `output_dir`."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: List[ExtractedFrameInfo] = []

    for info, frame_bgr in iter_sampled_frames(
        video_path=video_path,
        config=config,
        metadata=metadata,
        app_settings=app_settings,
    ):
        if config.skip_low_quality and info.quality.quality_status != "good":
            continue
        frame_file = output_dir / f"frame_{info.frame_index:06d}.jpg"
        save_frame_bgr(frame_bgr, frame_file, jpeg_quality=config.jpeg_quality)
        saved.append(
            ExtractedFrameInfo(
                frame_index=info.frame_index,
                timestamp_sec=info.timestamp_sec,
                original_width=info.original_width,
                original_height=info.original_height,
                processed_width=info.processed_width,
                processed_height=info.processed_height,
                quality=info.quality,
                saved_raw_path=str(frame_file),
            )
        )
    return saved
