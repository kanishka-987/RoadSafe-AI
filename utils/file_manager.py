"""Workspace directory and file-handling utilities for RoadSafe AI."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

from config.settings import AppSettings, settings


_UNSAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass(frozen=True)
class DirectoryStatus:
    """Represents the runtime verification status of a required directory."""

    label: str
    path: Path
    exists: bool
    status: str  # "exists", "created", "missing", or "error"
    message: str


def ensure_directory(path: Path) -> Path:
    """Ensure a single directory exists, creating parent folders if needed.

    Raises:
        RuntimeError: If the path exists as a file or cannot be created.
    """
    if path.exists() and not path.is_dir():
        raise RuntimeError(
            f"Expected a directory at '{path}', but found an existing file."
        )
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise RuntimeError(f"Failed to create directory '{path}': {exc}") from exc
    return path


def check_required_directories(
    app_settings: AppSettings = settings,
) -> List[DirectoryStatus]:
    """Inspect required project directories without modifying the filesystem."""
    statuses: List[DirectoryStatus] = []
    for label, path in app_settings.get_path_map().items():
        if path.is_dir():
            statuses.append(
                DirectoryStatus(
                    label=label,
                    path=path,
                    exists=True,
                    status="exists",
                    message="Ready",
                )
            )
        elif path.exists():
            statuses.append(
                DirectoryStatus(
                    label=label,
                    path=path,
                    exists=False,
                    status="error",
                    message="Path exists but is not a directory.",
                )
            )
        else:
            statuses.append(
                DirectoryStatus(
                    label=label,
                    path=path,
                    exists=False,
                    status="missing",
                    message="Directory does not exist yet.",
                )
            )
    return statuses


def ensure_required_directories(
    app_settings: AppSettings = settings,
) -> List[DirectoryStatus]:
    """Verify required directories exist and automatically create missing ones."""
    statuses: List[DirectoryStatus] = []
    for label, path in app_settings.get_path_map().items():
        existed_before = path.is_dir()
        try:
            ensure_directory(path)
            status_code = "exists" if existed_before else "created"
            message = "Ready" if existed_before else "Created automatically"
            statuses.append(
                DirectoryStatus(
                    label=label,
                    path=path,
                    exists=True,
                    status=status_code,
                    message=message,
                )
            )
        except RuntimeError as exc:
            statuses.append(
                DirectoryStatus(
                    label=label,
                    path=path,
                    exists=False,
                    status="error",
                    message=str(exc),
                )
            )
    return statuses


def list_model_weights(app_settings: AppSettings = settings) -> List[Path]:
    """Return sorted candidate model-weight files found in `models/weights/`."""
    weights_dir = app_settings.model_weights_dir
    if not weights_dir.is_dir():
        return []
    allowed = {ext.lower() for ext in app_settings.supported_model_extensions}
    return sorted(
        path
        for path in weights_dir.iterdir()
        if path.is_file() and path.suffix.lower() in allowed
    )


def sanitize_filename(filename: str) -> str:
    """Return a filesystem-safe filename with path traversal removed."""
    cleaned_name = Path(filename.replace("\\", "/")).name.strip()
    if not cleaned_name:
        return "unnamed_file"
    sanitized = _UNSAFE_FILENAME_RE.sub("_", cleaned_name).strip("._")
    return sanitized or "unnamed_file"


def save_uploaded_bytes(
    data: bytes,
    filename: str,
    target_dir: Path,
) -> Path:
    """Safely save raw bytes inside `target_dir` without overwriting existing files."""
    if not data:
        raise ValueError("Cannot save empty file data.")

    ensure_directory(target_dir)
    safe_name = sanitize_filename(filename)
    destination = target_dir / safe_name

    counter = 1
    stem = destination.stem
    suffix = destination.suffix
    while destination.exists():
        destination = target_dir / f"{stem}_{counter}{suffix}"
        counter += 1

    try:
        destination.write_bytes(data)
    except OSError as exc:
        raise RuntimeError(
            f"Failed to save file to '{destination}': {exc}"
        ) from exc
    return destination


def get_file_size_mb(path: Path) -> float:
    """Return a file's size in megabytes, rounded to two decimals."""
    if not path.is_file():
        return 0.0
    return round(path.stat().st_size / (1024 * 1024), 2)


def get_directory_summary(statuses: List[DirectoryStatus]) -> Dict[str, int]:
    """Count directory verification outcomes by status category."""
    summary = {"exists": 0, "created": 0, "missing": 0, "error": 0}
    for item in statuses:
        summary[item.status] = summary.get(item.status, 0) + 1
    return summary
