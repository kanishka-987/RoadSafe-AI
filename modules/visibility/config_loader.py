"""Configuration loader for Module 4 visibility & condition thresholds."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from config.settings import AppSettings, settings
from modules.detection.config_loader import read_yaml_file
from modules.visibility.schemas import VisibilityThresholds


def load_visibility_thresholds(
    config_path: Optional[Path] = None,
    app_settings: AppSettings = settings,
) -> VisibilityThresholds:
    """Load `VisibilityThresholds` from YAML, falling back to documented defaults."""
    resolved = (
        Path(config_path)
        if config_path is not None
        else app_settings.default_visibility_config_path
    )
    if not resolved.is_file():
        return VisibilityThresholds()

    raw = read_yaml_file(resolved)
    roi = raw.get("roi", {}) or {}
    iq = raw.get("image_quality", {}) or {}
    cc = raw.get("color_and_condition", {}) or {}
    env = raw.get("environmental", {}) or {}
    temp = raw.get("temporal", {}) or {}

    return VisibilityThresholds(
        padding_ratio=float(roi.get("padding_ratio", 0.18)),
        analysis_min_size=int(roi.get("analysis_min_size", 64)),
        analysis_max_size=int(roi.get("analysis_max_size", 256)),
        min_valid_side_px=int(roi.get("min_valid_side_px", 12)),
        low_resolution_area_px=int(roi.get("low_resolution_area_px", 1600)),
        min_mean_brightness=float(iq.get("min_mean_brightness", 45.0)),
        max_mean_brightness=float(iq.get("max_mean_brightness", 215.0)),
        min_rms_contrast=float(iq.get("min_rms_contrast", 28.0)),
        min_percentile_contrast=float(iq.get("min_percentile_contrast", 65.0)),
        min_laplacian_variance=float(iq.get("min_laplacian_variance", 80.0)),
        min_tenengrad_sharpness=float(iq.get("min_tenengrad_sharpness", 60.0)),
        max_noise_estimate=float(iq.get("max_noise_estimate", 12.0)),
        min_mean_saturation=float(cc.get("min_mean_saturation", 35.0)),
        min_vivid_pixel_ratio=float(cc.get("min_vivid_pixel_ratio", 0.08)),
        vivid_saturation_cutoff=int(cc.get("vivid_saturation_cutoff", 90)),
        max_color_uniformity_anomaly=float(cc.get("max_color_uniformity_anomaly", 0.22)),
        min_surface_irregularity_score=float(cc.get("min_surface_irregularity_score", 0.55)),
        max_dark_pixel_ratio=float(env.get("max_dark_pixel_ratio", 0.45)),
        max_overexposed_pixel_ratio=float(env.get("max_overexposed_pixel_ratio", 0.65)),
        max_illumination_quadrant_std=float(env.get("max_illumination_quadrant_std", 45.0)),
        min_backlighting_delta=float(env.get("min_backlighting_delta", 45.0)),
        max_haze_index=float(env.get("max_haze_index", 0.62)),
        persistence_ratio=float(temp.get("persistence_ratio", 0.50)),
        min_observations_for_persistence=int(temp.get("min_observations_for_persistence", 2)),
    )
