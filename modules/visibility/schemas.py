"""Structured data schemas and exceptions for Module 4 visibility assessment."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd


class VisibilityAssessmentError(Exception):
    """Base exception for Module 4 visibility/condition assessment errors."""


class InvalidROIError(VisibilityAssessmentError):
    """Raised when an image or bounding-box ROI is empty, invalid, or unusable."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True)
class VisibilityThresholds:
    """Configurable thresholds for explainable image-quality and condition checks."""

    # ROI extraction
    padding_ratio: float = 0.18
    analysis_min_size: int = 64
    analysis_max_size: int = 256
    min_valid_side_px: int = 12
    low_resolution_area_px: int = 1600

    # Image quality
    min_mean_brightness: float = 45.0
    max_mean_brightness: float = 215.0
    min_rms_contrast: float = 28.0
    min_percentile_contrast: float = 65.0
    min_laplacian_variance: float = 80.0
    min_tenengrad_sharpness: float = 60.0
    max_noise_estimate: float = 12.0

    # Colour & condition heuristics
    min_mean_saturation: float = 35.0
    min_vivid_pixel_ratio: float = 0.08
    vivid_saturation_cutoff: int = 90
    max_color_uniformity_anomaly: float = 0.22
    min_surface_irregularity_score: float = 0.55

    # Environmental visibility
    max_dark_pixel_ratio: float = 0.45
    max_overexposed_pixel_ratio: float = 0.65
    max_illumination_quadrant_std: float = 45.0
    min_backlighting_delta: float = 45.0
    max_haze_index: float = 0.62

    # Temporal aggregation
    persistence_ratio: float = 0.50
    min_observations_for_persistence: int = 2

    def __post_init__(self) -> None:
        if not (0.0 <= self.padding_ratio <= 1.0):
            raise ValueError("padding_ratio must be in [0.0, 1.0].")
        if self.min_valid_side_px < 4:
            raise ValueError("min_valid_side_px must be >= 4.")
        if not (0.0 < self.min_mean_brightness < self.max_mean_brightness <= 255.0):
            raise ValueError("Brightness bounds must satisfy 0 < min < max <= 255.")
        if not (0.0 < self.persistence_ratio <= 1.0):
            raise ValueError("persistence_ratio must be in (0.0, 1.0].")


@dataclass(frozen=True)
class ImageQualityMetrics:
    """Measured pixel-level image-quality properties of a sign ROI crop."""

    mean_brightness: float
    rms_contrast: float
    percentile_contrast: float
    laplacian_variance: float
    tenengrad_sharpness: float
    edge_density: float
    noise_estimate: float
    mean_saturation: float
    vivid_pixel_ratio: float
    rgb_means: Tuple[float, float, float]
    roi_width: int
    roi_height: int
    pixel_area: int
    is_low_resolution: bool
    was_upscaled_for_analysis: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mean_brightness": round(self.mean_brightness, 2),
            "rms_contrast": round(self.rms_contrast, 2),
            "percentile_contrast": round(self.percentile_contrast, 2),
            "laplacian_variance": round(self.laplacian_variance, 2),
            "tenengrad_sharpness": round(self.tenengrad_sharpness, 2),
            "edge_density": round(self.edge_density, 4),
            "noise_estimate": round(self.noise_estimate, 2),
            "mean_saturation": round(self.mean_saturation, 2),
            "vivid_pixel_ratio": round(self.vivid_pixel_ratio, 4),
            "rgb_means": {
                "r": round(self.rgb_means[0], 2),
                "g": round(self.rgb_means[1], 2),
                "b": round(self.rgb_means[2], 2),
            },
            "roi_width": self.roi_width,
            "roi_height": self.roi_height,
            "pixel_area": self.pixel_area,
            "is_low_resolution": self.is_low_resolution,
            "was_upscaled_for_analysis": self.was_upscaled_for_analysis,
        }


@dataclass(frozen=True)
class EnvironmentalVisibilityMetrics:
    """Measured illumination and atmospheric-clarity proxies for a sign region."""

    dark_pixel_ratio: float
    overexposed_pixel_ratio: float
    illumination_quadrant_std: float
    backlighting_delta: float
    haze_index: float
    low_light_detected: bool
    glare_or_overexposure: bool
    uneven_illumination: bool
    possible_backlighting: bool
    possible_haze_or_fog: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dark_pixel_ratio": round(self.dark_pixel_ratio, 4),
            "overexposed_pixel_ratio": round(self.overexposed_pixel_ratio, 4),
            "illumination_quadrant_std": round(self.illumination_quadrant_std, 2),
            "backlighting_delta": round(self.backlighting_delta, 2),
            "haze_index": round(self.haze_index, 4),
            "low_light_detected": self.low_light_detected,
            "glare_or_overexposure": self.glare_or_overexposure,
            "uneven_illumination": self.uneven_illumination,
            "possible_backlighting": self.possible_backlighting,
            "possible_haze_or_fog": self.possible_haze_or_fog,
        }


@dataclass(frozen=True)
class SignConditionObservation:
    """Potential visual anomalies derived from explainable CV heuristics.

    Note: `model_prediction_used` is `False` until a validated sign-damage
    classifier or segmentation model is trained and integrated.
    """

    condition_label: str
    possible_fading: bool
    possible_color_deterioration: bool
    possible_surface_anomaly: bool
    possible_truncation: bool
    surface_irregularity_score: float
    color_uniformity_score: float
    requires_manual_verification: bool
    model_prediction_used: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "condition_label": self.condition_label,
            "possible_fading": self.possible_fading,
            "possible_color_deterioration": self.possible_color_deterioration,
            "possible_surface_anomaly": self.possible_surface_anomaly,
            "possible_truncation": self.possible_truncation,
            "surface_irregularity_score": round(self.surface_irregularity_score, 4),
            "color_uniformity_score": round(self.color_uniformity_score, 4),
            "requires_manual_verification": self.requires_manual_verification,
            "model_prediction_used": self.model_prediction_used,
            "assessment_basis": (
                "Measured computer-vision heuristics (no trained damage model)."
                if not self.model_prediction_used
                else "Trained condition model prediction."
            ),
        }


@dataclass
class SignVisibilityAssessment:
    """Complete explainable visibility & condition record for one detected sign."""

    inspection_id: str
    detection_id: str
    class_id: int
    class_name: str
    frame_number: Optional[int]
    timestamp_sec: Optional[float]
    timestamp_formatted: str
    bbox_original: Tuple[int, int, int, int]
    bbox_padded: Tuple[int, int, int, int]
    measured_quality: ImageQualityMetrics
    environmental_visibility: EnvironmentalVisibilityMetrics
    condition_observation: SignConditionObservation
    visibility_concerns: List[str]
    evidence_strength: str  # "strong", "moderate", or "limited"
    assessment_explanation: str
    track_id: Optional[str] = None
    crop_path: Optional[str] = None
    context_crop_path: Optional[str] = None
    source_image_path: Optional[str] = None
    assessed_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "inspection_id": self.inspection_id,
            "detection_id": self.detection_id,
            "track_id": self.track_id,
            "class_id": self.class_id,
            "class_name": self.class_name,
            "frame_number": self.frame_number,
            "timestamp_sec": (
                round(self.timestamp_sec, 3) if self.timestamp_sec is not None else None
            ),
            "timestamp_formatted": self.timestamp_formatted,
            "bbox_original": list(self.bbox_original),
            "bbox_padded": list(self.bbox_padded),
            "crop_path": self.crop_path,
            "context_crop_path": self.context_crop_path,
            "source_image_path": self.source_image_path,
            "measured_image_properties": self.measured_quality.to_dict(),
            "environmental_visibility": self.environmental_visibility.to_dict(),
            "condition_observation": self.condition_observation.to_dict(),
            "visibility_concerns": self.visibility_concerns,
            "evidence_strength": self.evidence_strength,
            "assessment_explanation": self.assessment_explanation,
            "assessed_at": self.assessed_at,
        }

    def to_flat_row(self) -> Dict[str, Any]:
        return {
            "inspection_id": self.inspection_id,
            "detection_id": self.detection_id,
            "track_id": self.track_id or "",
            "class_name": self.class_name,
            "frame_number": self.frame_number if self.frame_number is not None else -1,
            "timestamp": self.timestamp_formatted,
            "roi_size": f"{self.measured_quality.roi_width}x{self.measured_quality.roi_height}",
            "brightness": round(self.measured_quality.mean_brightness, 1),
            "contrast_rms": round(self.measured_quality.rms_contrast, 1),
            "blur_laplacian": round(self.measured_quality.laplacian_variance, 1),
            "sharpness": round(self.measured_quality.tenengrad_sharpness, 1),
            "noise_proxy": round(self.measured_quality.noise_estimate, 2),
            "saturation": round(self.measured_quality.mean_saturation, 1),
            "condition_label": self.condition_observation.condition_label,
            "concerns": "; ".join(self.visibility_concerns) or "None",
            "evidence_strength": self.evidence_strength,
            "manual_check": self.condition_observation.requires_manual_verification,
        }


@dataclass
class TemporalTrackAssessment:
    """Multi-frame visibility summary selecting the best-quality observation."""

    inspection_id: str
    track_id: str
    class_name: str
    observation_count: int
    best_frame_number: Optional[int]
    best_detection_id: str
    best_observation: SignVisibilityAssessment
    persistent_concerns: List[str]
    transient_concerns: List[str]
    summary_label: str
    explanation: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "inspection_id": self.inspection_id,
            "track_id": self.track_id,
            "class_name": self.class_name,
            "observation_count": self.observation_count,
            "best_frame_number": self.best_frame_number,
            "best_detection_id": self.best_detection_id,
            "persistent_concerns": self.persistent_concerns,
            "transient_concerns": self.transient_concerns,
            "summary_label": self.summary_label,
            "explanation": self.explanation,
            "best_observation": self.best_observation.to_dict(),
        }


def export_visibility_report_json(
    assessments: List[SignVisibilityAssessment],
    temporal_summaries: List[TemporalTrackAssessment],
    output_path: Path,
    inspection_id: str = "",
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "inspection_id": inspection_id,
        "generated_at": utc_now_iso(),
        "model_damage_classifier_used": False,
        "disclaimer": (
            "All findings reflect measured pixel-level image properties and "
            "configurable CV heuristics—not trained damage-model predictions. "
            "Flagged signs require manual field verification."
        ),
        "total_assessments": len(assessments),
        "tracked_sign_count": len(temporal_summaries),
        "temporal_summaries": [t.to_dict() for t in temporal_summaries],
        "assessments": [a.to_dict() for a in assessments],
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def export_visibility_report_csv(
    assessments: List[SignVisibilityAssessment],
    output_path: Path,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [a.to_flat_row() for a in assessments]
    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    return output_path
