"""Video validation and metadata extraction using OpenCV."""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Optional, Tuple

import cv2

from config.settings import AppSettings, settings
from modules.video_processing.schemas import InvalidVideoError, VideoMetadata


SUPPORTED_VIDEO_FORMATS: Tuple[str, ...] = (".mp4", ".avi", ".mov", ".mkv", ".webm")


def _decode_fourcc(fourcc_value: float) -> str:
    """Convert OpenCV numeric FOURCC value into a readable 4-character string."""
    code = int(fourcc_value)
    if code <= 0:
        return "UNKNOWN"
    chars = [chr((code >> (8 * i)) & 0xFF) for i in range(4)]
    text = "".join(c if 32 <= ord(c) <= 126 else "?" for c in chars).strip()
    return text or "UNKNOWN"


def _has_known_container_signature(header: bytes) -> bool:
    """Fast container magic-byte guard before invoking OpenCV/FFmpeg demuxers."""
    if len(header) < 12:
        return False
    # MP4 / MOV ISO Base Media File Format
    if header[4:8] == b"ftyp":
        return True
    # AVI container
    if header[0:4] == b"RIFF" and header[8:12] == b"AVI ":
        return True
    # Matroska (MKV) / WebM EBML header
    if header[0:4] == b"\x1a\x45\xdf\xa3":
        return True
    return False


def extract_video_metadata(
    video_path: Path,
    app_settings: AppSettings = settings,
    verify_first_frame: bool = True,
) -> VideoMetadata:
    """Inspect a video file and extract duration, FPS, resolution, and readability.

    Raises:
        InvalidVideoError: If the file is missing, empty, unsupported, corrupted,
            or cannot be decoded by the installed OpenCV backend.
    """
    path = Path(video_path)
    if not path.is_file():
        raise InvalidVideoError(f"Video file not found: '{path}'.")

    allowed = {ext.lower() for ext in app_settings.supported_video_extensions}
    ext = path.suffix.lower()
    if ext not in allowed:
        raise InvalidVideoError(
            f"Unsupported video format '{ext or '<none>'}'. "
            f"Supported formats: {', '.join(sorted(allowed))}."
        )

    size_bytes = path.stat().st_size
    if size_bytes <= 0:
        raise InvalidVideoError(f"Video file '{path.name}' is empty (0 bytes).")

    size_mb = size_bytes / (1024 * 1024)
    if size_mb > app_settings.max_video_size_mb:
        raise InvalidVideoError(
            f"Video '{path.name}' ({size_mb:.2f} MB) exceeds configured limit "
            f"of {app_settings.max_video_size_mb:.1f} MB."
        )

    with open(path, "rb") as handle:
        header = handle.read(32)
    if not _has_known_container_signature(header):
        raise InvalidVideoError(
            f"Video '{path.name}' does not have a recognised video container header "
            "(corrupted or renamed file)."
        )

    cap = cv2.VideoCapture(str(path))
    warnings: List[str] = []
    try:
        if not cap.isOpened():
            raise InvalidVideoError(
                f"Video '{path.name}' could not be opened by OpenCV "
                "(corrupted file or unsupported codec)."
            )

        raw_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        raw_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        raw_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        codec = _decode_fourcc(cap.get(cv2.CAP_PROP_FOURCC))

        fps = raw_fps if (math.isfinite(raw_fps) and raw_fps > 0.0) else 0.0
        if fps == 0.0:
            warnings.append(
                "Video frame rate could not be determined from container metadata; "
                "timestamp estimation may rely on stream positions."
            )

        total_frames: Optional[int] = raw_frames if raw_frames > 0 else None
        if total_frames is None:
            warnings.append(
                "Container did not report a reliable total frame count; "
                "frames will be processed sequentially until end of stream."
            )

        if verify_first_frame:
            ok, first_frame = cap.read()
            if not ok or first_frame is None or first_frame.size == 0:
                raise InvalidVideoError(
                    f"Video '{path.name}' contains zero decodable frames."
                )
            if raw_width <= 0 or raw_height <= 0:
                raw_height, raw_width = first_frame.shape[:2]

        if raw_width <= 0 or raw_height <= 0:
            raise InvalidVideoError(
                f"Video '{path.name}' reported invalid dimensions ({raw_width}x{raw_height})."
            )

        duration_sec: Optional[float] = None
        if total_frames is not None and fps > 0.0:
            duration_sec = total_frames / fps

        return VideoMetadata(
            file_path=str(path.resolve()),
            filename=path.name,
            format_extension=ext,
            codec_fourcc=codec,
            width=raw_width,
            height=raw_height,
            fps=fps,
            total_frames=total_frames,
            duration_seconds=duration_sec,
            file_size_mb=size_mb,
            is_readable=True,
            status="valid",
            warnings=tuple(warnings),
        )
    finally:
        cap.release()


def validate_video_file(
    video_path: Path,
    app_settings: AppSettings = settings,
) -> Tuple[bool, str, Optional[VideoMetadata]]:
    """Non-throwing validator returning `(is_valid, message, metadata)`."""
    try:
        metadata = extract_video_metadata(video_path, app_settings=app_settings)
    except InvalidVideoError as exc:
        return False, str(exc), None
    except Exception as exc:  # pragma: no cover - defensive guard
        return False, f"Unexpected video validation error: {exc}", None

    frames_label = (
        str(metadata.total_frames) if metadata.total_frames is not None else "unknown"
    )
    msg = (
        f"Valid video ({metadata.resolution_label}, {metadata.fps:.2f} FPS, "
        f"{frames_label} frames, codec {metadata.codec_fourcc})."
    )
    return True, msg, metadata
