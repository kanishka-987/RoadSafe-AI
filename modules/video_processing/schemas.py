"""Structured schemas and exceptions for RoadSafe AI video processing (Module 3)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd


class VideoProcessingError(Exception):
    """Base exception for Module 3 video-processing errors."""


class InvalidVideoError(VideoProcessingError):
    """Raised when a video is missing, unsupported, corrupted, or unreadable."""


def format_timestamp(seconds: float) -> str:
    """Format a non-negative timestamp in seconds as `HH:MM:SS.mmm`."""
    safe_sec = max(0.0, float(seconds))
    total_ms = int(round(safe_sec * 1000.0))
    ms = total_ms % 1000
    total_s = total_ms // 1000
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True)
class VideoMetadata:
    """Container and stream metadata extracted from a road inspection video."""

    file_path: str
    filename: str
    format_extension: str
    codec_fourcc: str
    width: int
    height: int
    fps: float
    total_frames: Optional[int]
    duration_seconds: Optional[float]
    file_size_mb: float
    is_readable: bool
    status: str = "valid"
    warnings: Tuple[str, ...] = field(default_factory=tuple)

    @property
    def resolution_label(self) -> str:
        return f"{self.width}x{self.height}"

    @property
    def dimensions(self) -> Tuple[int, int]:
        return (self.width, self.height)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "file_path": self.file_path,
            "filename": self.filename,
            "format_extension": self.format_extension,
            "codec_fourcc": self.codec_fourcc,
            "width": self.width,
            "height": self.height,
            "resolution": self.resolution_label,
            "fps": round(self.fps, 3),
            "total_frames": self.total_frames,
            "duration_seconds": (
                round(self.duration_seconds, 3)
                if self.duration_seconds is not None
                else None
            ),
            "duration_formatted": (
                format_timestamp(self.duration_seconds)
                if self.duration_seconds is not None
                else "Unknown"
            ),
            "file_size_mb": round(self.file_size_mb, 3),
            "is_readable": self.is_readable,
            "status": self.status,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class FrameSamplingConfig:
    """User-configurable sampling, resizing, quality, and evidence options."""

    sampling_mode: str = "interval"  # "interval", "fps", or "time"
    frame_interval: int = 5
    target_fps: Optional[float] = None
    time_interval_sec: Optional[float] = None
    max_frames: int = 120
    resize_max_width: Optional[int] = 960
    resize_max_height: Optional[int] = None
    min_brightness: float = 8.0
    max_brightness: float = 248.0
    min_blur_variance: float = 0.0
    skip_low_quality: bool = False
    save_raw_frames: bool = True
    save_annotated_frames: bool = True
    jpeg_quality: int = 90
    batch_size: int = 4

    def __post_init__(self) -> None:
        if self.sampling_mode not in ("interval", "fps", "time"):
            raise ValueError(
                f"sampling_mode must be 'interval', 'fps', or 'time'; got '{self.sampling_mode}'."
            )
        if self.frame_interval <= 0:
            raise ValueError(f"frame_interval must be > 0, got {self.frame_interval}.")
        if self.target_fps is not None and self.target_fps <= 0:
            raise ValueError(f"target_fps must be > 0, got {self.target_fps}.")
        if self.time_interval_sec is not None and self.time_interval_sec <= 0:
            raise ValueError(
                f"time_interval_sec must be > 0, got {self.time_interval_sec}."
            )
        if self.max_frames <= 0:
            raise ValueError(f"max_frames must be > 0, got {self.max_frames}.")
        if self.resize_max_width is not None and self.resize_max_width < 32:
            raise ValueError("resize_max_width must be >= 32 when specified.")
        if self.resize_max_height is not None and self.resize_max_height < 32:
            raise ValueError("resize_max_height must be >= 32 when specified.")
        if not (1 <= self.jpeg_quality <= 100):
            raise ValueError(f"jpeg_quality must be in [1, 100], got {self.jpeg_quality}.")
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {self.batch_size}.")


@dataclass(frozen=True)
class FrameQualityMetrics:
    """Lightweight CPU image-quality diagnostics for an extracted video frame."""

    brightness: float
    blur_score: float
    is_blank: bool
    quality_status: str  # "good", "dark", "overexposed", "blurred", or "blank"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "brightness": round(self.brightness, 2),
            "blur_score": round(self.blur_score, 2),
            "is_blank": self.is_blank,
            "quality_status": self.quality_status,
        }


@dataclass(frozen=True)
class ExtractedFrameInfo:
    """Metadata for a single sampled video frame."""

    frame_index: int
    timestamp_sec: float
    original_width: int
    original_height: int
    processed_width: int
    processed_height: int
    quality: FrameQualityMetrics
    saved_raw_path: Optional[str] = None
    saved_annotated_path: Optional[str] = None

    @property
    def timestamp_formatted(self) -> str:
        return format_timestamp(self.timestamp_sec)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "frame_index": self.frame_index,
            "timestamp_sec": round(self.timestamp_sec, 3),
            "timestamp_formatted": self.timestamp_formatted,
            "original_resolution": f"{self.original_width}x{self.original_height}",
            "processed_resolution": f"{self.processed_width}x{self.processed_height}",
            "quality": self.quality.to_dict(),
            "saved_raw_path": self.saved_raw_path,
            "saved_annotated_path": self.saved_annotated_path,
        }


@dataclass
class FrameDetectionRecord:
    """Frame-level detection output preserving frame index, timestamp, and track IDs."""

    frame_info: ExtractedFrameInfo
    detection_count: int = 0
    detections: List[Dict[str, Any]] = field(default_factory=list)
    inference_time_ms: float = 0.0
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "frame": self.frame_info.to_dict(),
            "detection_count": self.detection_count,
            "inference_time_ms": round(self.inference_time_ms, 2),
            "warnings": self.warnings,
            "detections": self.detections,
        }


@dataclass
class TrackedSignObservation:
    """Aggregated sign observation linked across consecutive sampled frames."""

    track_id: str
    class_id: int
    class_name: str
    group: str
    priority: str
    first_frame_index: int
    last_frame_index: int
    first_timestamp_sec: float
    last_timestamp_sec: float
    observation_count: int
    min_confidence: float
    max_confidence: float
    avg_confidence: float
    last_bbox: Dict[str, Any]
    reliability: str = "single_observation"  # "consistent" or "single_observation"
    evidence_frame_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "track_id": self.track_id,
            "class_id": self.class_id,
            "class_name": self.class_name,
            "group": self.group,
            "priority": self.priority,
            "first_frame_index": self.first_frame_index,
            "last_frame_index": self.last_frame_index,
            "first_timestamp_sec": round(self.first_timestamp_sec, 3),
            "first_timestamp_formatted": format_timestamp(self.first_timestamp_sec),
            "last_timestamp_sec": round(self.last_timestamp_sec, 3),
            "last_timestamp_formatted": format_timestamp(self.last_timestamp_sec),
            "observation_count": self.observation_count,
            "min_confidence": round(self.min_confidence, 4),
            "max_confidence": round(self.max_confidence, 4),
            "avg_confidence": round(self.avg_confidence, 4),
            "last_bbox": self.last_bbox,
            "reliability": self.reliability,
            "evidence_frame_path": self.evidence_frame_path,
        }


@dataclass
class VideoInspectionResult:
    """End-to-end result returned by `process_road_video`."""

    inspection_id: str
    video_metadata: VideoMetadata
    sampling_config: FrameSamplingConfig
    evidence_dir: str
    status: str
    model_available: bool
    model_status_message: str
    tracking_enabled: bool
    frames_read: int = 0
    frames_extracted: int = 0
    frames_skipped_quality: int = 0
    frame_level_detections_total: int = 0
    unique_track_count: int = 0
    processing_time_sec: float = 0.0
    created_at: str = field(default_factory=utc_now_iso)
    frames: List[FrameDetectionRecord] = field(default_factory=list)
    tracks: List[TrackedSignObservation] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def repeated_detection_count(self) -> int:
        if not self.tracking_enabled:
            return 0
        return max(0, self.frame_level_detections_total - self.unique_track_count)

    @property
    def processing_fps(self) -> float:
        if self.processing_time_sec <= 0:
            return 0.0
        return self.frames_extracted / self.processing_time_sec

    def to_frames_dataframe(self) -> pd.DataFrame:
        rows = [
            {
                "frame_index": rec.frame_info.frame_index,
                "timestamp": rec.frame_info.timestamp_formatted,
                "timestamp_sec": round(rec.frame_info.timestamp_sec, 3),
                "resolution": f"{rec.frame_info.processed_width}x{rec.frame_info.processed_height}",
                "quality": rec.frame_info.quality.quality_status,
                "brightness": round(rec.frame_info.quality.brightness, 1),
                "blur_score": round(rec.frame_info.quality.blur_score, 1),
                "detections": rec.detection_count,
                "inference_ms": round(rec.inference_time_ms, 1),
            }
            for rec in self.frames
        ]
        return pd.DataFrame(rows)

    def to_tracks_dataframe(self) -> pd.DataFrame:
        rows = [
            {
                "track_id": t.track_id,
                "class_name": t.class_name,
                "group": t.group,
                "observations": t.observation_count,
                "first_frame": t.first_frame_index,
                "last_frame": t.last_frame_index,
                "first_time": format_timestamp(t.first_timestamp_sec),
                "last_time": format_timestamp(t.last_timestamp_sec),
                "max_conf": round(t.max_confidence, 3),
                "avg_conf": round(t.avg_confidence, 3),
                "reliability": t.reliability,
            }
            for t in self.tracks
        ]
        return pd.DataFrame(rows)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "inspection_id": self.inspection_id,
            "created_at": self.created_at,
            "status": self.status,
            "evidence_dir": self.evidence_dir,
            "model_available": self.model_available,
            "model_status_message": self.model_status_message,
            "tracking_enabled": self.tracking_enabled,
            "video_metadata": self.video_metadata.to_dict(),
            "sampling_config": {
                "sampling_mode": self.sampling_config.sampling_mode,
                "frame_interval": self.sampling_config.frame_interval,
                "target_fps": self.sampling_config.target_fps,
                "time_interval_sec": self.sampling_config.time_interval_sec,
                "max_frames": self.sampling_config.max_frames,
                "resize_max_width": self.sampling_config.resize_max_width,
                "resize_max_height": self.sampling_config.resize_max_height,
                "batch_size": self.sampling_config.batch_size,
            },
            "summary": {
                "frames_read": self.frames_read,
                "frames_extracted": self.frames_extracted,
                "frames_skipped_quality": self.frames_skipped_quality,
                "frame_level_detections_total": self.frame_level_detections_total,
                "unique_track_count": self.unique_track_count,
                "repeated_detection_count": self.repeated_detection_count,
                "processing_time_sec": round(self.processing_time_sec, 3),
                "processing_fps": round(self.processing_fps, 2),
            },
            "tracking_disclaimer": (
                "IoU-based tracking associates detections across consecutive sampled "
                "frames without appearance embeddings; physical object identity is not "
                "guaranteed across occlusion, large camera motion, or sparse intervals."
            ),
            "warnings": self.warnings,
            "tracks": [t.to_dict() for t in self.tracks],
            "frames": [f.to_dict() for f in self.frames],
        }

    def export_summary_json(self, output_path: Path) -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return output_path

    def export_tracks_csv(self, output_path: Path) -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self.to_tracks_dataframe().to_csv(output_path, index=False)
        return output_path
