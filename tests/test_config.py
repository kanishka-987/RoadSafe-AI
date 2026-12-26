"""Tests for centralised configuration and Indian traffic-sign class schema."""

from __future__ import annotations

from pathlib import Path

import pytest

from config.settings import AppSettings, get_settings, load_settings
from config.sign_classes import (
    SignCategory,
    get_all_sign_classes,
    get_category_summary,
    get_class_by_code,
    get_class_by_id,
    get_class_names,
    get_classes_by_category,
)


def test_default_settings_load_cleanly() -> None:
    cfg = get_settings()
    assert cfg.project_name == "RoadSafe AI"
    assert cfg.default_device == "cpu"
    assert 0.0 < cfg.default_confidence_threshold <= 1.0
    assert cfg.max_video_frames > 0
    assert cfg.frame_sample_interval > 0
    assert cfg.project_root.is_dir()
    assert cfg.default_model_weights_path.parent == cfg.model_weights_dir


def test_dotenv_and_env_precedence(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "# comment line",
                "ROADSAFE_CONFIDENCE_THRESHOLD=0.55",
                "ROADSAFE_MAX_VIDEO_FRAMES=300",
                "ROADSAFE_MODEL_WEIGHTS_FILENAME='custom_model.pt'",
            ]
        ),
        encoding="utf-8",
    )

    cfg = load_settings(
        project_root=tmp_path,
        env={"ROADSAFE_CONFIDENCE_THRESHOLD": "0.65"},
        env_file=env_file,
    )
    # Explicit OS environment variable overrides .env
    assert cfg.default_confidence_threshold == pytest.approx(0.65)
    # .env value overrides default
    assert cfg.max_video_frames == 300
    assert cfg.default_model_weights_filename == "custom_model.pt"
    assert cfg.data_dir == (tmp_path / "data").resolve()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"default_confidence_threshold": 0.0},
        {"default_confidence_threshold": 1.2},
        {"default_iou_threshold": -0.1},
        {"max_image_size_mb": 0},
        {"max_video_size_mb": -5},
        {"max_video_frames": 0},
        {"frame_sample_interval": 0},
        {"default_device": "tpu"},
        {"log_level": "VERBOSE"},
    ],
)
def test_invalid_settings_raise_value_error(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        AppSettings(**kwargs)


def test_settings_to_dict_contains_expected_keys(isolated_settings: AppSettings) -> None:
    data = isolated_settings.to_dict()
    for key in (
        "project_name",
        "project_version",
        "project_root",
        "default_device",
        "default_confidence_threshold",
        "default_model_weights_path",
        "max_video_frames",
        "supported_image_extensions",
        "supported_video_extensions",
    ):
        assert key in data


def test_sign_classes_integrity_and_lookups() -> None:
    classes = get_all_sign_classes()
    assert len(classes) > 0

    ids = [c.class_id for c in classes]
    codes = [c.code for c in classes]
    assert len(ids) == len(set(ids)), "Duplicate class_id detected"
    assert len(codes) == len(set(codes)), "Duplicate sign code detected"
    assert len(get_class_names()) == len(classes)

    stop = get_class_by_code("stop")
    assert stop is not None
    assert stop.category == SignCategory.MANDATORY
    assert get_class_by_id(stop.class_id) == stop
    assert get_class_by_code("NON_EXISTENT_SIGN") is None
    assert get_class_by_id(9999) is None

    summary = get_category_summary()
    assert sum(summary.values()) == len(classes)
    for category in SignCategory:
        assert len(get_classes_by_category(category)) == summary[category.value]
