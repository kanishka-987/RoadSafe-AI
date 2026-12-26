"""Structured schemas and exceptions for Module 5 obstruction detection."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


class ObstructionError(Exception):
    """Base exception for Module 5 obstruction-assessment errors."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True)
class ObstructionConfig:
    """Configurable spatial, vegetation, temporal, and auxiliary-model settings."""

    # Auxiliary model interface (optional; never auto-downloads weights)
    aux_enabled: bool = False
    aux_weights_path: Optional[Path] = None
    aux_task: str = "detect"
    aux_device: str = "cpu"
    aux_confidence: float = 0.30
    aux_iou: float = 0.45
    aux_imgsz: int = 640
    class_category_map: Dict[str, str] = field(default_factory=dict)

    # Spatial overlap thresholds
    context_padding_ratio: float = 0.40
    partial_overlap_threshold: float = 0.10
    substantial_overlap_threshold: float = 0.35
    containing_ratio_uncertain: float = 0.90
    containing_area_multiplier: float = 3.0
    min_sign_area_for_certainty_px: int = 1600
    sign_overlap_threshold: float = 0.12

    # Vegetation mask thresholds
    veg_enabled: bool = True
    hsv_hue_min: int = 30
    hsv_hue_max: int = 90
    hsv_sat_min: int = 40
    hsv_val_min: int = 35
    exg_min_threshold: float = 18.0
    veg_min_overlap_ratio: float = 0.08
    veg_substantial_overlap_ratio: float = 0.30
    veg_require_boundary_crossing: bool = True
    skip_informatory_green_signs: bool = True

    # Temporal aggregation thresholds
    persistence_ratio: float = 0.60
    min_observations_for_persistence: int = 2


@dataclass
class CandidateObject:
    """Detected or supplied surrounding object evaluated spatially against a sign."""

    object_id: str
    raw_label: str
    category: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2) in full-image pixel coordinates
    mask: Optional[np.ndarray] = None  # Optional binary mask aligned to full image shape


@dataclass(frozen=True)
class SpatialRelation:
    """Measured geometric relationship between a sign box and another object."""

    object_id: str
    raw_label: str
    category: str
    object_confidence: float
    object_bbox: Tuple[int, int, int, int]
    intersection_area: int
    sign_overlap_ratio: float  # intersection / sign_area (or mask overlap when mask exists)
    object_iou: float
    boundary_edges_crossed: Tuple[str, ...]
    relative_position: str  # "nearby_left", "nearby_right", "nearby_above", "nearby_below", "overlapping", "containing"
    measurement_basis: str  # "segmentation_mask" or "bounding_box_approximation"
    is_depth_ambiguous: bool
    is_potential_obstruction: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "object_id": self.object_id,
            "raw_label": self.raw_label,
            "category": self.category,
            "object_confidence": round(self.object_confidence, 4),
            "object_bbox": list(self.object_bbox),
            "intersection_area": self.intersection_area,
            "sign_overlap_ratio": round(self.sign_overlap_ratio, 4),
            "object_iou": round(self.object_iou, 4),
            "boundary_edges_crossed": list(self.boundary_edges_crossed),
            "relative_position": self.relative_position,
            "measurement_basis": self.measurement_basis,
            "is_depth_ambiguous": self.is_depth_ambiguous,
            "is_potential_obstruction": self.is_potential_obstruction,
        }


@dataclass(frozen=True)
class VegetationAnalysisResult:
    """Result of pixel-mask vegetation intrusion check on a sign ROI."""

    foliage_overlap_ratio: float
    estimated_visible_ratio: float
    crosses_boundary: bool
    boundary_edges_crossed: Tuple[str, ...]
    is_potential_obstruction: bool
    measurement_basis: str = "hsv_exg_vegetation_mask"
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "foliage_overlap_ratio": round(self.foliage_overlap_ratio, 4),
            "estimated_visible_ratio": round(self.estimated_visible_ratio, 4),
            "crosses_boundary": self.crosses_boundary,
            "boundary_edges_crossed": list(self.boundary_edges_crossed),
            "is_potential_obstruction": self.is_potential_obstruction,
            "measurement_basis": self.measurement_basis,
            "note": self.note,
        }


@dataclass
class SignObstructionAssessment:
    """Complete explainable obstruction assessment for one detected traffic sign."""

    inspection_id: str
    detection_id: str
    class_id: int
    class_name: str
    frame_number: Optional[int]
    timestamp_sec: Optional[float]
    timestamp_formatted: str
    sign_bbox: Tuple[int, int, int, int]
    status: str  # "no_obstruction_detected", "partial_obstruction", "substantial_obstruction", "uncertain"
    obstruction_category: str  # "none", "vegetation", "tree_branch", "parked_vehicle", "pole", "advertisement_board", "other_traffic_sign", "other_roadside_object", "uncertain"
    estimated_overlap_ratio: float
    estimated_visible_ratio: Optional[float]
    measurement_basis: str  # "segmentation_mask", "hsv_exg_vegetation_mask", "bounding_box_approximation", "combined", "none"
    confidence: float
    manual_verification_status: str  # "not_required" or "required"
    explanation: str
    spatial_relations: List[SpatialRelation] = field(default_factory=list)
    vegetation_result: Optional[VegetationAnalysisResult] = None
    track_id: Optional[str] = None
    evidence_image_path: Optional[str] = None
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
            "sign_bbox": list(self.sign_bbox),
            "status": self.status,
            "obstruction_category": self.obstruction_category,
            "estimated_overlap_ratio": round(self.estimated_overlap_ratio, 4),
            "estimated_visible_ratio": (
                round(self.estimated_visible_ratio, 4)
                if self.estimated_visible_ratio is not None
                else None
            ),
            "measurement_basis": self.measurement_basis,
            "confidence": round(self.confidence, 4),
            "manual_verification_status": self.manual_verification_status,
            "evidence_image_path": self.evidence_image_path,
            "explanation": self.explanation,
            "vegetation_analysis": (
                self.vegetation_result.to_dict() if self.vegetation_result else None
            ),
            "spatial_relations": [rel.to_dict() for rel in self.spatial_relations],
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
            "status": self.status,
            "obstruction_category": self.obstruction_category,
            "overlap_ratio": round(self.estimated_overlap_ratio, 3),
            "visible_ratio": (
                round(self.estimated_visible_ratio, 3)
                if self.estimated_visible_ratio is not None
                else None
            ),
            "basis": self.measurement_basis,
            "confidence": round(self.confidence, 3),
            "manual_check": self.manual_verification_status,
        }


@dataclass
class TemporalObstructionSummary:
    """Deduplicated obstruction decision per physical tracked sign."""

    inspection_id: str
    track_id: str
    class_name: str
    observation_count: int
    obstructed_frame_count: int
    uncertain_frame_count: int
    temporal_status: str  # "persistent_obstruction", "temporary_obstruction", "one_frame_anomaly", "uncertain_obstruction", "no_obstruction_detected"
    dominant_category: str
    max_overlap_ratio: float
    avg_overlap_ratio: float
    representative_frame_number: Optional[int]
    representative_evidence_path: Optional[str]
    manual_verification_status: str
    explanation: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "inspection_id": self.inspection_id,
            "track_id": self.track_id,
            "class_name": self.class_name,
            "observation_count": self.observation_count,
            "obstructed_frame_count": self.obstructed_frame_count,
            "uncertain_frame_count": self.uncertain_frame_count,
            "temporal_status": self.temporal_status,
            "dominant_category": self.dominant_category,
            "max_overlap_ratio": round(self.max_overlap_ratio, 4),
            "avg_overlap_ratio": round(self.avg_overlap_ratio, 4),
            "representative_frame_number": self.representative_frame_number,
            "representative_evidence_path": self.representative_evidence_path,
            "manual_verification_status": self.manual_verification_status,
            "explanation": self.explanation,
        }


def export_obstruction_report_json(
    assessments: List[SignObstructionAssessment],
    temporal_summaries: List[TemporalObstructionSummary],
    output_path: Path,
    inspection_id: str = "",
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "inspection_id": inspection_id,
        "generated_at": utc_now_iso(),
        "disclaimer": (
            "Bounding-box overlap ratios are geometric approximations, not true "
            "3D occlusion percentages. Objects containing a sign box may lie "
            "behind the sign and are flagged for manual verification."
        ),
        "total_assessments": len(assessments),
        "tracked_sign_count": len(temporal_summaries),
        "temporal_summaries": [t.to_dict() for t in temporal_summaries],
        "assessments": [a.to_dict() for a in assessments],
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def export_obstruction_report_csv(
    assessments: List[SignObstructionAssessment],
    output_path: Path,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([a.to_flat_row() for a in assessments])
    df.to_csv(output_path, index=False)
    return output_path
