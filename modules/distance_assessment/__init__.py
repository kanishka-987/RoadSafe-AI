"""Warning-distance and sign-placement assessment engine (Module 7).

Supports:
    - Calibrated monocular camera (ground-plane & known-height pinhole)
    - Stereo camera triangulation (baseline + disparity)
    - GPS/IMU geodesic distance & timestamp alignment
    - Known simulation ground-truth coordinates
    - Uncalibrated pixel distances (strictly labelled `px`, never metres)
"""

from modules.distance_assessment.adequacy import (
    evaluate_warning_adequacy,
    load_distance_references,
    lookup_reference_requirement,
)
from modules.distance_assessment.association import (
    DEFAULT_SIGN_TO_HAZARD_MAP,
    associate_sign_with_hazard,
)
from modules.distance_assessment.estimators import (
    align_gps_by_timestamp,
    convert_distance,
    estimate_gps_distance,
    estimate_monocular_ground_plane_distance,
    estimate_monocular_known_height_distance,
    estimate_stereo_depth,
    measure_pixel_distance,
    measure_simulation_ground_truth_distance,
)
from modules.distance_assessment.schemas import (
    CalibrationError,
    CameraIntrinsics,
    DistanceAssessmentError,
    DistanceAssessmentResult,
    DistanceMeasurement,
    GeoPoint,
    HazardRecord,
    Point3D,
    ReferenceRequirement,
    SignHazardAssociation,
    SignObservationInput,
    StereoCalibration,
)
from modules.distance_assessment.visualizer import (
    render_distance_schematic,
    save_distance_schematic,
)


MODULE_METADATA = {
    "key": "distance_assessment",
    "name": "Warning Distance Adequacy",
    "phase": "Module 7",
    "status": "Implemented",
    "description": (
        "Multi-method distance engine (simulation GT, calibrated monocular, stereo, "
        "GPS/IMU), sign-hazard association with overrides, uncertainty propagation, "
        "and configurable adequacy rules (no unverified values presented as official)."
    ),
    "package_path": "modules/distance_assessment/",
}


__all__ = [
    "CalibrationError",
    "CameraIntrinsics",
    "DEFAULT_SIGN_TO_HAZARD_MAP",
    "DistanceAssessmentError",
    "DistanceAssessmentResult",
    "DistanceMeasurement",
    "GeoPoint",
    "HazardRecord",
    "MODULE_METADATA",
    "Point3D",
    "ReferenceRequirement",
    "SignHazardAssociation",
    "SignObservationInput",
    "StereoCalibration",
    "align_gps_by_timestamp",
    "associate_sign_with_hazard",
    "convert_distance",
    "estimate_gps_distance",
    "estimate_monocular_ground_plane_distance",
    "estimate_monocular_known_height_distance",
    "estimate_stereo_depth",
    "evaluate_warning_adequacy",
    "load_distance_references",
    "lookup_reference_requirement",
    "measure_pixel_distance",
    "measure_simulation_ground_truth_distance",
    "render_distance_schematic",
    "save_distance_schematic",
]
