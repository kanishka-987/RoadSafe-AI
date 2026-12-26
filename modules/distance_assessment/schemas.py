"""Structured schemas and exceptions for Module 7 warning-distance assessment."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


class DistanceAssessmentError(Exception):
    """Base exception for Module 7 distance-assessment errors."""


class CalibrationError(DistanceAssessmentError):
    """Raised when camera/stereo calibration parameters are invalid or missing."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True)
class Point3D:
    """3D metric position in metres (e.g., local ENU or simulation frame)."""

    x_m: float
    y_m: float
    z_m: float = 0.0

    def to_dict(self) -> Dict[str, float]:
        return {"x_m": round(self.x_m, 3), "y_m": round(self.y_m, 3), "z_m": round(self.z_m, 3)}


@dataclass(frozen=True)
class GeoPoint:
    """WGS-84 geographical coordinate with optional timestamp and accuracy."""

    lat: float
    lon: float
    alt_m: float = 0.0
    timestamp_sec: Optional[float] = None
    accuracy_m: Optional[float] = None

    def __post_init__(self) -> None:
        if not (-90.0 <= self.lat <= 90.0):
            raise ValueError(f"Latitude {self.lat} outside [-90, 90].")
        if not (-180.0 <= self.lon <= 180.0):
            raise ValueError(f"Longitude {self.lon} outside [-180, 180].")
        if self.accuracy_m is not None and self.accuracy_m < 0.0:
            raise ValueError("GPS accuracy_m must be non-negative.")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "lat": self.lat,
            "lon": self.lon,
            "alt_m": self.alt_m,
            "timestamp_sec": self.timestamp_sec,
            "accuracy_m": self.accuracy_m,
        }


@dataclass(frozen=True)
class CameraIntrinsics:
    """Monocular pinhole camera calibration parameters."""

    fx: float
    fy: float
    cx: float
    cy: float
    image_width: int
    image_height: int
    dist_coeffs: Tuple[float, ...] = ()
    camera_height_m: Optional[float] = None
    pitch_deg: float = 0.0  # Positive = angled downward below horizon
    is_validated: bool = True

    def validate(self) -> List[str]:
        issues: List[str] = []
        if self.fx <= 0 or self.fy <= 0:
            issues.append("Focal lengths fx and fy must be positive.")
        if self.image_width <= 0 or self.image_height <= 0:
            issues.append("Image dimensions must be positive.")
        if not (0.0 <= self.cx <= self.image_width and 0.0 <= self.cy <= self.image_height):
            issues.append("Principal point (cx, cy) lies outside image bounds.")
        if self.camera_height_m is not None and self.camera_height_m <= 0:
            issues.append("camera_height_m must be positive when supplied.")
        if not self.is_validated:
            issues.append("Camera calibration is marked unvalidated.")
        return issues


@dataclass(frozen=True)
class StereoCalibration:
    """Rectified stereo camera calibration parameters."""

    left_intrinsics: CameraIntrinsics
    baseline_m: float
    disparity_error_px: float = 0.5
    is_validated: bool = True

    def validate(self) -> List[str]:
        issues = self.left_intrinsics.validate()
        if self.baseline_m <= 0:
            issues.append("Stereo baseline_m must be positive.")
        if self.disparity_error_px < 0:
            issues.append("disparity_error_px must be non-negative.")
        if not self.is_validated:
            issues.append("Stereo calibration is marked unvalidated.")
        return issues


@dataclass(frozen=True)
class HazardRecord:
    """Documented road hazard with optional metric or GPS location."""

    hazard_id: str
    hazard_type: str
    segment_id: str
    position_3d: Optional[Point3D] = None
    geo_point: Optional[GeoPoint] = None
    description: str = ""


@dataclass(frozen=True)
class SignObservationInput:
    """Observed sign input passed to distance & sign-hazard association."""

    sign_id: str
    sign_code: str
    sign_name: str
    segment_id: str
    bbox_xyxy: Optional[Tuple[int, int, int, int]] = None
    frame_number: Optional[int] = None
    timestamp_sec: Optional[float] = None
    position_3d: Optional[Point3D] = None
    geo_point: Optional[GeoPoint] = None


@dataclass(frozen=True)
class DistanceMeasurement:
    """Single typed distance calculation preserving method, units & uncertainty."""

    method: str  # "calibrated_monocular", "stereo_camera", "gps_imu", "simulation_ground_truth", "pixel_only", "unavailable"
    measurement_type: str  # "estimated_metric", "gps_derived", "simulated_ground_truth", "pixel_distance", "unavailable"
    distance_value: Optional[float]
    units: str  # "m", "km", "ft", "px", or "none"
    uncertainty_value: Optional[float]
    calibration_status: str  # "validated", "missing_calibration", "unvalidated", "simulation_exact", "gps_estimated", "missing_gps", "uncalibrated_pixel"
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "method": self.method,
            "measurement_type": self.measurement_type,
            "distance_value": (
                round(self.distance_value, 3) if self.distance_value is not None else None
            ),
            "units": self.units,
            "uncertainty_value": (
                round(self.uncertainty_value, 3) if self.uncertainty_value is not None else None
            ),
            "calibration_status": self.calibration_status,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class SignHazardAssociation:
    """Link between a warning sign observation and a documented hazard."""

    sign_id: str
    hazard_id: Optional[str]
    association_method: str  # "inspector_override", "segment_and_type_proximity", "segment_and_type", "unmatched"
    confidence: float
    is_inspector_corrected: bool = False
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sign_id": self.sign_id,
            "hazard_id": self.hazard_id,
            "association_method": self.association_method,
            "confidence": round(self.confidence, 3),
            "is_inspector_corrected": self.is_inspector_corrected,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class ReferenceRequirement:
    """Jurisdiction-specific warning advance-distance reference entry."""

    hazard_type: str
    road_type: str
    speed_kmh: Optional[float]
    min_advance_distance_m: float
    source_reference: str
    is_verified_standard: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "hazard_type": self.hazard_type,
            "road_type": self.road_type,
            "speed_kmh": self.speed_kmh,
            "min_advance_distance_m": self.min_advance_distance_m,
            "source_reference": self.source_reference,
            "is_verified_standard": self.is_verified_standard,
        }


@dataclass
class DistanceAssessmentResult:
    """Final structured assessment output for a sign-to-hazard pair."""

    inspection_id: str
    sign_id: str
    hazard_id: Optional[str]
    measurement: DistanceMeasurement
    association: SignHazardAssociation
    reference_requirement: str  # "Reference requirement unavailable" or descriptive string
    reference_entry: Optional[ReferenceRequirement]
    adequacy_assessment: str  # "Adequate under configured reference", "Potentially inadequate", "Insufficient measurement data", "Requires manual verification"
    explanation: str
    evidence_refs: List[str] = field(default_factory=list)
    evidence_image_path: Optional[str] = None
    timestamp: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "inspection_id": self.inspection_id,
            "sign_id": self.sign_id,
            "hazard_id": self.hazard_id,
            "measurement_method": self.measurement.method,
            "measurement_type": self.measurement.measurement_type,
            "calculated_distance": (
                round(self.measurement.distance_value, 3)
                if self.measurement.distance_value is not None
                else None
            ),
            "units": self.measurement.units,
            "measurement_uncertainty": (
                round(self.measurement.uncertainty_value, 3)
                if self.measurement.uncertainty_value is not None
                else None
            ),
            "calibration_status": self.measurement.calibration_status,
            "reference_requirement": self.reference_requirement,
            "reference_entry": (
                self.reference_entry.to_dict() if self.reference_entry else None
            ),
            "association": self.association.to_dict(),
            "adequacy_assessment": self.adequacy_assessment,
            "explanation": self.explanation,
            "evidence_refs": self.evidence_refs,
            "evidence_image_path": self.evidence_image_path,
            "timestamp": self.timestamp,
        }

    def export_json(self, output_path: Path) -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return output_path
