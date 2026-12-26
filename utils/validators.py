"""Reusable input validation utilities for RoadSafe AI.

All validators return structured `ValidationResult` objects rather than raising
uncaught exceptions for user-facing input errors.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from PIL import Image, UnidentifiedImageError

from config.settings import AppSettings, settings
from utils.file_manager import ensure_directory, get_file_size_mb

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover - fallback when OpenCV is absent
    cv2 = None


@dataclass(frozen=True)
class ValidationResult:
    """Structured outcome returned by RoadSafe AI input validators."""

    is_valid: bool
    message: str
    media_type: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)


def _extract_extension(filename: str) -> str:
    """Extract a normalized lowercase extension (including leading dot)."""
    return Path(filename.strip()).suffix.lower()


def validate_file_extension(
    filename: str,
    allowed_extensions: Sequence[str],
    label: str = "File",
) -> ValidationResult:
    """Check whether `filename` uses one of the allowed extensions."""
    if not filename or not filename.strip():
        return ValidationResult(
            is_valid=False,
            message=f"{label} name is empty. Please select a valid file.",
        )

    normalized_allowed = tuple(
        ext.lower() if ext.startswith(".") else f".{ext.lower()}"
        for ext in allowed_extensions
    )
    ext = _extract_extension(filename)

    if not ext:
        return ValidationResult(
            is_valid=False,
            message=(
                f"{label} '{filename}' has no file extension. "
                f"Supported formats: {', '.join(normalized_allowed)}."
            ),
            details={"filename": filename, "extension": ""},
        )

    if ext not in normalized_allowed:
        return ValidationResult(
            is_valid=False,
            message=(
                f"Unsupported {label.lower()} format '{ext}'. "
                f"Supported formats: {', '.join(normalized_allowed)}."
            ),
            details={"filename": filename, "extension": ext},
        )

    return ValidationResult(
        is_valid=True,
        message=f"Extension '{ext}' is supported.",
        details={"filename": filename, "extension": ext},
    )


def validate_image_extension(
    filename: str,
    app_settings: AppSettings = settings,
) -> ValidationResult:
    """Validate that a filename has a supported image extension."""
    result = validate_file_extension(
        filename=filename,
        allowed_extensions=app_settings.supported_image_extensions,
        label="Image",
    )
    return ValidationResult(
        is_valid=result.is_valid,
        message=result.message,
        media_type="image",
        details=result.details,
    )


def validate_video_extension(
    filename: str,
    app_settings: AppSettings = settings,
) -> ValidationResult:
    """Validate that a filename has a supported video extension."""
    result = validate_file_extension(
        filename=filename,
        allowed_extensions=app_settings.supported_video_extensions,
        label="Video",
    )
    return ValidationResult(
        is_valid=result.is_valid,
        message=result.message,
        media_type="video",
        details=result.details,
    )


def validate_file_size(
    size_bytes: int,
    max_size_mb: float,
    label: str = "File",
) -> ValidationResult:
    """Validate that file content is non-empty and within the configured limit."""
    if size_bytes <= 0:
        return ValidationResult(
            is_valid=False,
            message=f"{label} is empty (0 bytes). Please upload a valid file.",
            details={"size_bytes": size_bytes},
        )

    size_mb = size_bytes / (1024 * 1024)
    if size_mb > max_size_mb:
        return ValidationResult(
            is_valid=False,
            message=(
                f"{label} size ({size_mb:.2f} MB) exceeds the configured limit "
                f"of {max_size_mb:.1f} MB."
            ),
            details={"size_bytes": size_bytes, "size_mb": round(size_mb, 2)},
        )

    return ValidationResult(
        is_valid=True,
        message=f"{label} size ({size_mb:.2f} MB) is within limits.",
        details={"size_bytes": size_bytes, "size_mb": round(size_mb, 2)},
    )


def validate_image_bytes(
    data: bytes,
    filename: str,
    app_settings: AppSettings = settings,
) -> ValidationResult:
    """Validate extension, size, and decodable integrity of uploaded image bytes."""
    ext_check = validate_image_extension(filename, app_settings)
    if not ext_check.is_valid:
        return ext_check

    size_check = validate_file_size(
        len(data), app_settings.max_image_size_mb, label="Image"
    )
    if not size_check.is_valid:
        return ValidationResult(
            is_valid=False,
            message=size_check.message,
            media_type="image",
            details=size_check.details,
        )

    try:
        with Image.open(BytesIO(data)) as img:
            img.verify()
        with Image.open(BytesIO(data)) as img:
            width, height = img.size
            image_format = img.format or "UNKNOWN"
            mode = img.mode
    except (
        UnidentifiedImageError,
        OSError,
        SyntaxError,
        ValueError,
        Image.DecompressionBombError,
    ) as exc:
        return ValidationResult(
            is_valid=False,
            message=(
                f"Image '{filename}' appears corrupted or invalid and could not "
                f"be decoded ({type(exc).__name__})."
            ),
            media_type="image",
            details={"filename": filename, "error": str(exc)},
        )

    if width <= 0 or height <= 0:
        return ValidationResult(
            is_valid=False,
            message=f"Image '{filename}' has invalid dimensions ({width}x{height}).",
            media_type="image",
            details={"filename": filename, "width": width, "height": height},
        )

    return ValidationResult(
        is_valid=True,
        message=f"Valid image ({width}x{height} px, {image_format}).",
        media_type="image",
        details={
            "filename": filename,
            "width": width,
            "height": height,
            "format": image_format,
            "mode": mode,
            "size_mb": size_check.details["size_mb"],
        },
    )


def _has_known_video_signature(header: bytes) -> bool:
    """Check common video container magic bytes to reject obvious non-video files."""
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


def validate_video_bytes(
    data: bytes,
    filename: str,
    app_settings: AppSettings = settings,
) -> ValidationResult:
    """Validate extension, size, container signature, and OpenCV readability."""
    ext_check = validate_video_extension(filename, app_settings)
    if not ext_check.is_valid:
        return ext_check

    size_check = validate_file_size(
        len(data), app_settings.max_video_size_mb, label="Video"
    )
    if not size_check.is_valid:
        return ValidationResult(
            is_valid=False,
            message=size_check.message,
            media_type="video",
            details=size_check.details,
        )

    if not _has_known_video_signature(data[:32]):
        return ValidationResult(
            is_valid=False,
            message=(
                f"Video '{filename}' does not have a recognised video container "
                "header. The file may be corrupted or renamed."
            ),
            media_type="video",
            details={"filename": filename},
        )

    details: Dict[str, Any] = {
        "filename": filename,
        "extension": ext_check.details.get("extension"),
        "size_mb": size_check.details["size_mb"],
    }

    if cv2 is None:
        return ValidationResult(
            is_valid=True,
            message=(
                "Video passed extension, size, and header checks "
                "(OpenCV metadata inspection unavailable)."
            ),
            media_type="video",
            details=details,
        )

    # Keep temporary validation files inside the project workspace and remove immediately.
    temp_dir = ensure_directory(app_settings.processed_videos_dir)
    ext = ext_check.details.get("extension", ".mp4")
    temp_path: Optional[Path] = None
    capture = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            suffix=ext,
            dir=temp_dir,
            delete=False,
        ) as temp_file:
            temp_file.write(data)
            temp_path = Path(temp_file.name)

        capture = cv2.VideoCapture(str(temp_path))
        if not capture.isOpened():
            return ValidationResult(
                is_valid=False,
                message=(
                    f"Video '{filename}' could not be opened by OpenCV. "
                    "The file may be corrupted or use an unsupported codec."
                ),
                media_type="video",
                details=details,
            )

        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        duration_sec = round(frame_count / fps, 2) if fps > 0 and frame_count > 0 else 0.0

        details.update(
            {
                "frame_count": frame_count,
                "fps": round(fps, 2),
                "width": width,
                "height": height,
                "duration_sec": duration_sec,
            }
        )

        if width <= 0 or height <= 0:
            return ValidationResult(
                is_valid=False,
                message=f"Video '{filename}' has invalid frame dimensions.",
                media_type="video",
                details=details,
            )

        return ValidationResult(
            is_valid=True,
            message=(
                f"Valid video ({width}x{height} px, {details['fps']} FPS, "
                f"{frame_count} frames)."
            ),
            media_type="video",
            details=details,
        )
    except Exception as exc:  # pragma: no cover - defensive guard for OpenCV crashes
        return ValidationResult(
            is_valid=False,
            message=f"Video '{filename}' failed integrity validation ({exc}).",
            media_type="video",
            details={**details, "error": str(exc)},
        )
    finally:
        if capture is not None:
            capture.release()
        if temp_path is not None and temp_path.exists():
            try:
                os.unlink(temp_path)
            except OSError:
                pass


def validate_model_weights(
    weights_path: Optional[Path] = None,
    app_settings: AppSettings = settings,
) -> ValidationResult:
    """Gracefully verify whether configured model weights exist and are usable."""
    target = (
        Path(weights_path)
        if weights_path is not None
        else app_settings.default_model_weights_path
    )
    allowed = tuple(ext.lower() for ext in app_settings.supported_model_extensions)

    if not target.exists():
        return ValidationResult(
            is_valid=False,
            message=(
                f"Model weights file not found at '{target}'. "
                "Traffic-sign detection (Module 2) requires placing trained "
                f"weights ({', '.join(allowed)}) in '{app_settings.model_weights_dir}'."
            ),
            media_type="model",
            details={"path": str(target), "exists": False},
        )

    if not target.is_file():
        return ValidationResult(
            is_valid=False,
            message=f"Model weights path '{target}' is not a regular file.",
            media_type="model",
            details={"path": str(target), "exists": True, "is_file": False},
        )

    ext = target.suffix.lower()
    if ext not in allowed:
        return ValidationResult(
            is_valid=False,
            message=(
                f"Unsupported model-weight format '{ext}'. "
                f"Expected one of: {', '.join(allowed)}."
            ),
            media_type="model",
            details={"path": str(target), "extension": ext},
        )

    size_bytes = target.stat().st_size
    if size_bytes <= 0:
        return ValidationResult(
            is_valid=False,
            message=f"Model weights file '{target.name}' is empty (0 bytes).",
            media_type="model",
            details={"path": str(target), "size_bytes": size_bytes},
        )

    return ValidationResult(
        is_valid=True,
        message=(
            f"Model weights file '{target.name}' found "
            f"({get_file_size_mb(target):.2f} MB)."
        ),
        media_type="model",
        details={
            "path": str(target),
            "size_bytes": size_bytes,
            "size_mb": get_file_size_mb(target),
            "extension": ext,
        },
    )
