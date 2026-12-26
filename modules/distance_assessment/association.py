"""Sign-to-hazard association logic with inspector-correction support.

Never associates a sign with a hazard merely because both share a video frame.
Requires compatible hazard type AND matching road segment (plus proximity when
metric or GPS coordinates are available), unless explicitly overridden by an
inspector.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Set

from modules.distance_assessment.estimators import (
    estimate_gps_distance,
    measure_simulation_ground_truth_distance,
)
from modules.distance_assessment.schemas import (
    HazardRecord,
    SignHazardAssociation,
    SignObservationInput,
)
from modules.missing_sign.schemas import normalize_sign_code


# Default compatible sign-code -> hazard-type associations
DEFAULT_SIGN_TO_HAZARD_MAP: Dict[str, Set[str]] = {
    "sharp_curve": {"sharp_curve", "curve"},
    "sharp_curve_left": {"sharp_curve", "left_curve"},
    "sharp_curve_right": {"sharp_curve", "right_curve"},
    "steep_descent": {"steep_descent", "steep_slope"},
    "narrow_bridge": {"narrow_bridge"},
    "road_narrows": {"road_narrows", "road_narrowing"},
    "pedestrian_crossing": {"pedestrian_crossing"},
    "school_ahead": {"school_zone", "school_ahead"},
    "crossroad": {"crossroad", "intersection"},
    "slippery_road": {"slippery_road"},
    "uneven_road": {"uneven_road", "speed_breaker"},
    "speed_breaker": {"uneven_road", "speed_breaker"},
}


def associate_sign_with_hazard(
    sign: SignObservationInput,
    hazards: Sequence[HazardRecord],
    inspector_override_hazard_id: Optional[str] = None,
    max_association_distance_m: float = 500.0,
) -> SignHazardAssociation:
    """Associate a warning sign with the most appropriate documented hazard."""
    if inspector_override_hazard_id is not None:
        target = next(
            (h for h in hazards if h.hazard_id == inspector_override_hazard_id), None
        )
        if target is None:
            return SignHazardAssociation(
                sign_id=sign.sign_id,
                hazard_id=None,
                association_method="unmatched",
                confidence=0.0,
                is_inspector_corrected=True,
                notes=f"Inspector override hazard '{inspector_override_hazard_id}' was not found.",
            )
        return SignHazardAssociation(
            sign_id=sign.sign_id,
            hazard_id=target.hazard_id,
            association_method="inspector_override",
            confidence=1.0,
            is_inspector_corrected=True,
            notes="Association explicitly confirmed/corrected by inspector.",
        )

    sign_key = normalize_sign_code(sign.sign_code)
    compatible_types = DEFAULT_SIGN_TO_HAZARD_MAP.get(sign_key, {sign_key})

    candidates: List[HazardRecord] = [
        h
        for h in hazards
        if h.segment_id == sign.segment_id
        and normalize_sign_code(h.hazard_type) in compatible_types
    ]
    if not candidates:
        return SignHazardAssociation(
            sign_id=sign.sign_id,
            hazard_id=None,
            association_method="unmatched",
            confidence=0.0,
            notes=(
                f"No hazard on segment '{sign.segment_id}' matches sign type '{sign.sign_code}'."
            ),
        )

    # Prefer spatial proximity when metric 3D or GPS coordinates exist on both.
    best_hazard: Optional[HazardRecord] = None
    best_dist: Optional[float] = None
    for haz in candidates:
        dist_m: Optional[float] = None
        if sign.position_3d is not None and haz.position_3d is not None:
            dist_m = measure_simulation_ground_truth_distance(
                sign.position_3d, haz.position_3d
            ).distance_value
        elif sign.geo_point is not None and haz.geo_point is not None:
            dist_m = estimate_gps_distance(sign.geo_point, haz.geo_point).distance_value

        if dist_m is not None:
            if dist_m <= max_association_distance_m and (best_dist is None or dist_m < best_dist):
                best_dist = dist_m
                best_hazard = haz

    if best_hazard is not None:
        return SignHazardAssociation(
            sign_id=sign.sign_id,
            hazard_id=best_hazard.hazard_id,
            association_method="segment_and_type_proximity",
            confidence=0.90,
            notes=(
                f"Matched on segment '{sign.segment_id}', compatible hazard type, "
                f"and proximity ({best_dist:.1f} m <= {max_association_distance_m:.1f} m)."
            ),
        )

    if len(candidates) == 1:
        # Only one compatible hazard exists on this segment, but without coordinates to double-check distance
        return SignHazardAssociation(
            sign_id=sign.sign_id,
            hazard_id=candidates[0].hazard_id,
            association_method="segment_and_type",
            confidence=0.60,
            notes=(
                "Matched by road segment and hazard type only (coordinates unavailable "
                "to confirm proximity). Inspector verification recommended."
            ),
        )

    return SignHazardAssociation(
        sign_id=sign.sign_id,
        hazard_id=None,
        association_method="unmatched",
        confidence=0.0,
        notes=(
            f"Multiple ({len(candidates)}) matching hazards found on segment '{sign.segment_id}' "
            "without coordinates to disambiguate; inspector selection required."
        ),
    )
