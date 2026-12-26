"""Road video processing, sampling, tracking, and evidence management (Module 3).

Public interface:
    - `validate_video_file`, `extract_video_metadata`
    - `iter_sampled_frames`, `extract_frames_to_disk`, `assess_frame_quality`
    - `SignTrackManager`
    - `process_road_video`, `generate_inspection_id`, `temporary_video_file`
    - `VideoMetadata`, `FrameSamplingConfig`, `VideoInspectionResult`
"""

from modules.video_processing.extractor import (
    assess_frame_quality,
    compute_effective_frame_step,
    extract_frames_to_disk,
    iter_sampled_frames,
    resize_frame_keep_aspect,
    save_frame_bgr,
)
from modules.video_processing.metadata import (
    SUPPORTED_VIDEO_FORMATS,
    extract_video_metadata,
    validate_video_file,
)
from modules.video_processing.pipeline import (
    generate_inspection_id,
    process_road_video,
    render_annotated_video_frame,
    temporary_video_file,
)
from modules.video_processing.schemas import (
    ExtractedFrameInfo,
    FrameDetectionRecord,
    FrameQualityMetrics,
    FrameSamplingConfig,
    InvalidVideoError,
    TrackedSignObservation,
    VideoInspectionResult,
    VideoMetadata,
    VideoProcessingError,
    format_timestamp,
)
from modules.video_processing.tracker import SignTrackManager


MODULE_METADATA = {
    "key": "video_processing",
    "name": "Video Frame Processing",
    "phase": "Module 3",
    "status": "Implemented",
    "description": (
        "Streaming OpenCV frame extraction, configurable sampling, quality checks, "
        "Module 2 YOLO integration, optional IoU tracking, and evidence export."
    ),
    "package_path": "modules/video_processing/",
}


__all__ = [
    "ExtractedFrameInfo",
    "FrameDetectionRecord",
    "FrameQualityMetrics",
    "FrameSamplingConfig",
    "InvalidVideoError",
    "MODULE_METADATA",
    "SUPPORTED_VIDEO_FORMATS",
    "SignTrackManager",
    "TrackedSignObservation",
    "VideoInspectionResult",
    "VideoMetadata",
    "VideoProcessingError",
    "assess_frame_quality",
    "compute_effective_frame_step",
    "extract_frames_to_disk",
    "extract_video_metadata",
    "format_timestamp",
    "generate_inspection_id",
    "iter_sampled_frames",
    "process_road_video",
    "render_annotated_video_frame",
    "resize_frame_keep_aspect",
    "save_frame_bgr",
    "temporary_video_file",
    "validate_video_file",
]
