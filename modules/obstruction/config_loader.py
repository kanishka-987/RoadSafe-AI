"""Configuration loader for Module 5 obstruction detection."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from config.settings import AppSettings, settings
from modules.detection.config_loader import read_yaml_file
from modules.obstruction.schemas import ObstructionConfig


def _resolve_optional_path(root: Path, raw: Optional[str]) -> Optional[Path]:
    if not raw:
        return None
    candidate = Path(str(raw)).expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate
    return candidate.resolve()


def load_obstruction_config(
    config_path: Optional[Path] = None,
    app_settings: AppSettings = settings,
) -> ObstructionConfig:
    """Load `ObstructionConfig` from YAML, falling back to safe defaults."""
    resolved = (
        Path(config_path)
        if config_path is not None
        else app_settings.default_obstruction_config_path
    )
    if not resolved.is_file():
        return ObstructionConfig()

    raw = read_yaml_file(resolved)
    aux = raw.get("auxiliary_detector", {}) or {}
    spatial = raw.get("spatial", {}) or {}
    veg = raw.get("vegetation", {}) or {}
    temp = raw.get("temporal", {}) or {}

    class_map = {
        str(k).strip().lower(): str(v).strip().lower()
        for k, v in (aux.get("class_category_map", {}) or {}).items()
    }

    return ObstructionConfig(
        aux_enabled=bool(aux.get("enabled", False)),
        aux_weights_path=_resolve_optional_path(
            app_settings.project_root, aux.get("weights_path")
        ),
        aux_task=str(aux.get("task", "detect")).lower(),
        aux_device=str(aux.get("device", app_settings.default_device)).lower(),
        aux_confidence=float(aux.get("confidence_threshold", 0.30)),
        aux_iou=float(aux.get("iou_threshold", 0.45)),
        aux_imgsz=int(aux.get("imgsz", 640)),
        class_category_map=class_map,
        context_padding_ratio=float(spatial.get("context_padding_ratio", 0.40)),
        partial_overlap_threshold=float(spatial.get("partial_overlap_threshold", 0.10)),
        substantial_overlap_threshold=float(spatial.get("substantial_overlap_threshold", 0.35)),
        containing_ratio_uncertain=float(spatial.get("containing_ratio_uncertain", 0.90)),
        containing_area_multiplier=float(spatial.get("containing_area_multiplier", 3.0)),
        min_sign_area_for_certainty_px=int(spatial.get("min_sign_area_for_certainty_px", 1600)),
        sign_overlap_threshold=float(spatial.get("sign_overlap_threshold", 0.12)),
        veg_enabled=bool(veg.get("enabled", True)),
        hsv_hue_min=int(veg.get("hsv_hue_min", 30)),
        hsv_hue_max=int(veg.get("hsv_hue_max", 90)),
        hsv_sat_min=int(veg.get("hsv_sat_min", 40)),
        hsv_val_min=int(veg.get("hsv_val_min", 35)),
        exg_min_threshold=float(veg.get("exg_min_threshold", 18.0)),
        veg_min_overlap_ratio=float(veg.get("min_overlap_ratio", 0.08)),
        veg_substantial_overlap_ratio=float(veg.get("substantial_overlap_ratio", 0.30)),
        veg_require_boundary_crossing=bool(veg.get("require_boundary_crossing", True)),
        skip_informatory_green_signs=bool(veg.get("skip_informatory_green_signs", True)),
        persistence_ratio=float(temp.get("persistence_ratio", 0.60)),
        min_observations_for_persistence=int(temp.get("min_observations_for_persistence", 2)),
    )
