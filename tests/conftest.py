"""Shared pytest fixtures for RoadSafe AI tests."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

from config.settings import AppSettings, load_settings


@pytest.fixture()
def isolated_settings(tmp_path: Path) -> AppSettings:
    """Provide an AppSettings instance rooted inside a temporary directory."""
    return load_settings(project_root=tmp_path, env={}, env_file=tmp_path / ".env")


@pytest.fixture()
def valid_png_bytes() -> bytes:
    """Generate a genuine in-memory PNG image for validation tests."""
    image = Image.new("RGB", (64, 48), color=(240, 180, 40))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture()
def valid_jpeg_bytes() -> bytes:
    """Generate a genuine in-memory JPEG image for validation tests."""
    image = Image.new("RGB", (80, 60), color=(30, 80, 160))
    buffer = BytesIO()
    image.save(buffer, format="JPEG")
    return buffer.getvalue()
