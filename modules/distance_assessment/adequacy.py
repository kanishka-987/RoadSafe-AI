"""Configurable warning-distance adequacy evaluation engine (Module 7)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

from config.settings import AppSettings, settings
from modules.detection.config_loader import read_yaml_file
from modules.distance_assessment.association import associate_sign_with_hazard
from modules.distance_assessment.estimators import (
    estimate_gps_distance,
    measure_simulation_ground_truth_distance,
)
from modules.distance_assessment.schemas import (
    DistanceAssessmentResult,
    DistanceMeasurement,
    HazardRecord,
    ReferenceRequirement,
    SignObservationInput,
)
from modules.missing_sign.schemas import normalize_sign_code


def load_distance_references(
    config_path: Optional[Path] = None,
    app_settings: AppSettings = settings,
) -> List[ReferenceRequirement]:
    """Load warning-distance reference entries from YAML."""
    resolved = (
        Path(config_path)
        if config_path is not None
        else app_settings.default_distance_rules_path
    )
    if not resolved.is_file():
        return []

    raw = read_yaml_file(resolved)
    refs: List[ReferenceRequirement] = []
    for entry in raw.get("references", []) or []:
        if not isinstance(entry, dict):
            continue
        refs.append(
            ReferenceRequirement(
                hazard_type=normalize_sign_code(str(entry.get("hazard_type", ""))),
                road_type=normalize_sign_code(str(entry.get("road_type", ""))),
                speed_kmh=float(entry["speed_kmh"]) if entry.get("speed_kmh") is not None else None,
                min_advance_distance_m=float(entry["min_advance_distance_m"]),
                source_reference=str(entry.get("source_reference", "UNSPECIFIED")),
                is_verified_standard=bool(entry.get("is_verified_standard", False)),
            )
        )
    return refs


def lookup_reference_requirement(
    hazard_type: str,
    road_type: str,
    references: List[ReferenceRequirement],
    speed_kmh: Optional[float] = None,
) -> Optional[ReferenceRequirement]:
    """Find the closest matching configured reference rule (or `None`)."""
    h_key = normalize_sign_code(hazard_type)
    r_key = normalize_sign_code(road_type)
    matches = [
        ref for ref in references if ref.hazard_type == h_key and ref.road_type == r_key
    ]
    if not matches:
        return None
    if speed_kmh is None:
        return matches[0]
    exact = [m for m in matches if m.speed_kmh == speed_kmh]
    if exact:
        return exact[0]
    # Pick closest configured speed only when within 15 km/h to avoid wild extrapolation
    with_speed = [m for m in matches if m.speed_kmh is not None]
    if not with_speed:
        return matches[0]
    nearest = min(with_speed, key=lambda m: abs(float(m.speed_kmh) - speed_kmh))
    if abs(float(nearest.speed_kmh) - speed_kmh) <= 15.0:
        return nearest
    return None


def evaluate_warning_adequacy(
    sign: SignObservationInput,
    hazards: List[HazardRecord],
    road_type: str,
    inspection_id: str = "dist_audit",
    speed_kmh: Optional[float] = None,
    measurement_override: Optional[DistanceMeasurement] = None,
    inspector_override_hazard_id: Optional[str] = None,
    references: Optional[List[ReferenceRequirement]] = None,
    allow_unverified_demo_reference: bool = False,
    evidence_refs: Optional[List[str]] = None,
    app_settings: AppSettings = settings,
) -> DistanceAssessmentResult:
    """Associate sign to hazard, compute/validate distance, and judge adequacy."""
    ref_list = (
        references
        if references is not None
        else load_distance_references(app_settings=app_settings)
    )
    assoc = associate_sign_with_hazard(
        sign=sign,
        hazards=hazards,
        inspector_override_hazard_id=inspector_override_hazard_id,
    )
    matched_hazard = (
        next((h for h in hazards if h.hazard_id == assoc.hazard_id), None)
        if assoc.hazard_id
        else None
    )

    # Determine distance measurement (never fabricate metres from pixels).
    if measurement_override is not None:
        measurement = measurement_override
    elif matched_hazard is not None and sign.position_3d and matched_hazard.position_3d:
        measurement = measure_simulation_ground_truth_distance(
            sign.position_3d, matched_hazard.position_3d
        )
    elif matched_hazard is not None and sign.geo_point and matched_hazard.geo_point:
        measurement = estimate_gps_distance(sign.geo_point, matched_hazard.geo_point)
    else:
        measurement = DistanceMeasurement(
            method="unavailable",
            measurement_type="unavailable",
            distance_value=None,
            units="none",
            uncertainty_value=None,
            calibration_status="missing_calibration",
            notes="No calibrated camera, stereo depth, GPS, or simulation coordinates available.",
        )

    # Look up reference requirement
    ref_entry = (
        lookup_reference_requirement(
            matched_hazard.hazard_type, road_type, ref_list, speed_kmh
        )
        if matched_hazard is not None
        else None
    )

    if ref_entry is None:
        ref_label = "Reference requirement unavailable"
    elif ref_entry.is_verified_standard:
        ref_label = (
            f"{ref_entry.min_advance_distance_m:.1f} m "
            f"(source: {ref_entry.source_reference})"
        )
    else:
        ref_label = (
            f"{ref_entry.min_advance_distance_m:.1f} m "
            f"[UNVERIFIED DEMO ASSUMPTION — {ref_entry.source_reference}]"
        )

    # Decide adequacy transparently
    if matched_hazard is None:
        adequacy = "Insufficient measurement data"
        explanation = f"Could not associate sign '{sign.sign_id}' with a hazard: {assoc.notes}"
    elif measurement.distance_value is None or measurement.measurement_type == "pixel_distance":
        adequacy = "Insufficient measurement data"
        explanation = (
            f"Sign '{sign.sign_id}' matched hazard '{matched_hazard.hazard_id}', "
            f"but no metric distance is available ({measurement.notes})."
        )
    elif ref_entry is None:
        adequacy = "Insufficient measurement data"
        explanation = (
            f"Measured distance = {measurement.distance_value:.2f} {measurement.units} "
            f"({measurement.method}), but Reference requirement unavailable for "
            f"hazard='{matched_hazard.hazard_type}', road_type='{road_type}', speed={speed_kmh}."
        )
    elif not ref_entry.is_verified_standard and not allow_unverified_demo_reference:
        adequacy = "Requires manual verification"
        explanation = (
            f"Measured distance = {measurement.distance_value:.2f} {measurement.units} "
            f"(±{(measurement.uncertainty_value or 0.0):.2f} {measurement.units}). "
            f"Matching rule ({ref_entry.min_advance_distance_m:.1f} m) is marked "
            "unverified/demo only — replace with verified authority standard before operational judgment."
        )
    else:
        unc = measurement.uncertainty_value or 0.0
        low = measurement.distance_value - unc
        high = measurement.distance_value + unc
        req = ref_entry.min_advance_distance_m
        if low >= req:
            adequacy = "Adequate under configured reference"
            explanation = (
                f"Measured distance {measurement.distance_value:.2f} ± {unc:.2f} m "
                f"(lower bound {low:.2f} m) meets configured reference {req:.1f} m "
                f"({ref_entry.source_reference})."
            )
        elif high < req:
            adequacy = "Potentially inadequate"
            explanation = (
                f"Measured distance {measurement.distance_value:.2f} ± {unc:.2f} m "
                f"(upper bound {high:.2f} m) falls below configured reference {req:.1f} m "
                f"({ref_entry.source_reference})."
            )
        else:
            adequacy = "Requires manual verification"
            explanation = (
                f"Measurement interval [{low:.2f}, {high:.2f}] m straddles configured "
                f"reference {req:.1f} m ({ref_entry.source_reference}); manual survey recommended."
            )

    return DistanceAssessmentResult(
        inspection_id=inspection_id,
        sign_id=sign.sign_id,
        hazard_id=matched_hazard.hazard_id if matched_hazard else None,
        measurement=measurement,
        association=assoc,
        reference_requirement=ref_label,
        reference_entry=ref_entry,
        adequacy_assessment=adequacy,
        explanation=explanation,
        evidence_refs=list(evidence_refs or []),
    )
