"""Tests for directory management, file handling, and input validators."""

from __future__ import annotations

from pathlib import Path

import pytest

from config.settings import AppSettings
from utils.file_manager import (
    check_required_directories,
    ensure_directory,
    ensure_required_directories,
    list_model_weights,
    sanitize_filename,
    save_uploaded_bytes,
)
from utils.validators import (
    validate_image_bytes,
    validate_image_extension,
    validate_model_weights,
    validate_video_bytes,
    validate_video_extension,
)


def test_directory_check_and_auto_creation(isolated_settings: AppSettings) -> None:
    before = check_required_directories(isolated_settings)
    assert any(item.status == "missing" for item in before)

    created = ensure_required_directories(isolated_settings)
    assert all(item.exists for item in created)
    assert all(item.status in ("exists", "created") for item in created)

    second_pass = ensure_required_directories(isolated_settings)
    assert all(item.status == "exists" for item in second_pass)


def test_ensure_directory_fails_when_path_is_file(tmp_path: Path) -> None:
    file_path = tmp_path / "not_a_dir"
    file_path.write_text("blocking file", encoding="utf-8")

    with pytest.raises(RuntimeError, match="existing file"):
        ensure_directory(file_path)


def test_sanitize_and_safe_save_avoids_overwrite(tmp_path: Path) -> None:
    assert sanitize_filename("../../etc/passwd") == "passwd"
    assert sanitize_filename(r"C:\Temp\road sign (1).jpg") == "road_sign_1_.jpg"
    assert sanitize_filename("   ") == "unnamed_file"

    first = save_uploaded_bytes(b"hello", "sample.jpg", tmp_path)
    second = save_uploaded_bytes(b"world", "sample.jpg", tmp_path)
    assert first != second
    assert first.read_bytes() == b"hello"
    assert second.read_bytes() == b"world"


@pytest.mark.parametrize(
    "filename,expected",
    [
        ("highway.jpg", True),
        ("SIGN.PNG", True),
        ("frame.jpeg", True),
        ("notes.txt", False),
        ("script.exe", False),
        ("no_extension", False),
        ("", False),
    ],
)
def test_validate_image_extension(
    filename: str, expected: bool, isolated_settings: AppSettings
) -> None:
    result = validate_image_extension(filename, isolated_settings)
    assert result.is_valid is expected
    assert result.media_type == "image"


@pytest.mark.parametrize(
    "filename,expected",
    [
        ("dashcam.mp4", True),
        ("survey.AVI", True),
        ("clip.mov", True),
        ("photo.png", False),
        ("archive.zip", False),
        ("no_extension", False),
    ],
)
def test_validate_video_extension(
    filename: str, expected: bool, isolated_settings: AppSettings
) -> None:
    result = validate_video_extension(filename, isolated_settings)
    assert result.is_valid is expected
    assert result.media_type == "video"


def test_validate_image_bytes_valid_and_corrupted(
    isolated_settings: AppSettings,
    valid_png_bytes: bytes,
    valid_jpeg_bytes: bytes,
) -> None:
    ok_png = validate_image_bytes(valid_png_bytes, "sign.png", isolated_settings)
    assert ok_png.is_valid is True
    assert ok_png.details["width"] == 64
    assert ok_png.details["height"] == 48

    ok_jpg = validate_image_bytes(valid_jpeg_bytes, "road.jpg", isolated_settings)
    assert ok_jpg.is_valid is True
    assert ok_jpg.details["format"] == "JPEG"

    empty = validate_image_bytes(b"", "empty.png", isolated_settings)
    assert empty.is_valid is False
    assert "empty" in empty.message.lower()

    corrupted = validate_image_bytes(b"NOT_A_REAL_PNG_FILE", "fake.png", isolated_settings)
    assert corrupted.is_valid is False
    assert "corrupted" in corrupted.message.lower() or "invalid" in corrupted.message.lower()

    bad_ext = validate_image_bytes(valid_png_bytes, "malware.exe", isolated_settings)
    assert bad_ext.is_valid is False
    assert "Unsupported" in bad_ext.message


def test_validate_video_bytes_rejects_corrupted_and_invalid_files(
    isolated_settings: AppSettings,
) -> None:
    bad_ext = validate_video_bytes(b"data", "clip.txt", isolated_settings)
    assert bad_ext.is_valid is False

    empty = validate_video_bytes(b"", "clip.mp4", isolated_settings)
    assert empty.is_valid is False

    fake_mp4 = validate_video_bytes(b"definitely not a video container", "fake.mp4", isolated_settings)
    assert fake_mp4.is_valid is False
    assert "container" in fake_mp4.message.lower() or "corrupted" in fake_mp4.message.lower()


def test_validate_model_weights_handles_missing_and_invalid_files(
    isolated_settings: AppSettings,
) -> None:
    missing = validate_model_weights(app_settings=isolated_settings)
    assert missing.is_valid is False
    assert "not found" in missing.message.lower()
    assert list_model_weights(isolated_settings) == []

    ensure_directory(isolated_settings.model_weights_dir)

    wrong_ext = isolated_settings.model_weights_dir / "model.txt"
    wrong_ext.write_text("oops", encoding="utf-8")
    assert validate_model_weights(wrong_ext, isolated_settings).is_valid is False

    empty_pt = isolated_settings.model_weights_dir / "empty.pt"
    empty_pt.write_bytes(b"")
    assert validate_model_weights(empty_pt, isolated_settings).is_valid is False

    valid_pt = isolated_settings.model_weights_dir / "roadsafe_yolov8n.pt"
    valid_pt.write_bytes(b"\x00" * 64)
    ok = validate_model_weights(valid_pt, isolated_settings)
    assert ok.is_valid is True
    assert list_model_weights(isolated_settings) == [empty_pt, valid_pt]
