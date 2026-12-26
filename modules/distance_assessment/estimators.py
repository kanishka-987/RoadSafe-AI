"""Multi-method geometric, stereo, GPS/IMU, and simulation distance estimators.

Strict unit discipline:
- Pixel distances are ALWAYS labelled `units="px"` and NEVER converted to metres.
- Metric distances are computed ONLY when valid calibration, stereo baseline,
  GPS coordinates, or simulation ground-truth coordinates are provided.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from modules.distance_assessment.schemas import (
    CalibrationError,
    CameraIntrinsics,
    DistanceMeasurement,
    GeoPoint,
    Point3D,
    StereoCalibration,
)


_UNIT_TO_METRES = {
    "m": 1.0,
    "km": 1000.0,
    "cm": 0.01,
    "ft": 0.3048,
}

_EARTH_RADIUS_M = 6371008.8


def convert_distance(value: float, from_unit: str, to_unit: str) -> float:
    """Convert real-world distance units (`m`, `km`, `cm`, `ft`).

    Refuses to convert arbitrary pixels (`px`) into metric units.
    """
    src = from_unit.strip().lower()
    dst = to_unit.strip().lower()
    if src == "px" or dst == "px":
        raise ValueError(
            "Cannot convert between pixel units ('px') and real-world metric units "
            "without calibrated camera geometry."
        )
    if src not in _UNIT_TO_METRES or dst not in _UNIT_TO_METRES:
        raise ValueError(f"Unsupported unit conversion: '{src}' -> '{dst}'.")
    metres = float(value) * _UNIT_TO_METRES[src]
    return metres / _UNIT_TO_METRES[dst]


def measure_pixel_distance(
    pt_a: Tuple[float, float],
    pt_b: Tuple[float, float],
) -> DistanceMeasurement:
    """Return uncalibrated image-space distance strictly labelled in pixels."""
    dist_px = math.hypot(pt_b[0] - pt_a[0], pt_b[1] - pt_a[1])
    return DistanceMeasurement(
        method="pixel_only",
        measurement_type="pixel_distance",
        distance_value=dist_px,
        units="px",
        uncertainty_value=None,
        calibration_status="uncalibrated_pixel",
        notes=(
            "Image-space pixel distance only. Cannot be converted to metres or used "
            "to judge real-world warning-distance adequacy."
        ),
    )


def measure_simulation_ground_truth_distance(
    point_a: Point3D,
    point_b: Point3D,
    use_3d: bool = True,
) -> DistanceMeasurement:
    """Compute exact Euclidean distance between known simulation coordinates."""
    if use_3d:
        dist_m = math.sqrt(
            (point_b.x_m - point_a.x_m) ** 2
            + (point_b.y_m - point_a.y_m) ** 2
            + (point_b.z_m - point_a.z_m) ** 2
        )
    else:
        dist_m = math.hypot(point_b.x_m - point_a.x_m, point_b.y_m - point_a.y_m)
    return DistanceMeasurement(
        method="simulation_ground_truth",
        measurement_type="simulated_ground_truth",
        distance_value=dist_m,
        units="m",
        uncertainty_value=0.0,
        calibration_status="simulation_exact",
        notes="Exact Euclidean distance from known simulation ground-truth coordinates.",
    )


def _undistort_pixel(
    u: float,
    v: float,
    intrinsics: CameraIntrinsics,
) -> Tuple[float, float]:
    """Apply OpenCV lens distortion correction when coefficients are provided."""
    if not intrinsics.dist_coeffs:
        return u, v
    k = np.array(
        [
            [intrinsics.fx, 0.0, intrinsics.cx],
            [0.0, intrinsics.fy, intrinsics.cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    d = np.array(intrinsics.dist_coeffs, dtype=np.float64).reshape(-1, 1)
    pts = np.array([[[u, v]]], dtype=np.float64)
    undist = cv2.undistortPoints(pts, k, d, P=k)
    return float(undist[0, 0, 0]), float(undist[0, 0, 1])


def estimate_monocular_ground_plane_distance(
    ground_contact_pixel: Tuple[float, float],
    intrinsics: Optional[CameraIntrinsics],
    pixel_error_px: float = 2.0,
    pitch_error_deg: float = 0.5,
) -> DistanceMeasurement:
    """Estimate horizontal camera-to-object distance via calibrated ground-plane ray."""
    if intrinsics is None:
        return DistanceMeasurement(
            method="calibrated_monocular",
            measurement_type="unavailable",
            distance_value=None,
            units="none",
            uncertainty_value=None,
            calibration_status="missing_calibration",
            notes="Monocular camera calibration intrinsics were not supplied.",
        )

    issues = intrinsics.validate()
    if intrinsics.camera_height_m is None:
        issues.append("camera_height_m is required for ground-plane projection.")
    if issues:
        return DistanceMeasurement(
            method="calibrated_monocular",
            measurement_type="unavailable",
            distance_value=None,
            units="none",
            uncertainty_value=None,
            calibration_status="unvalidated",
            notes="Calibration invalid: " + "; ".join(issues),
        )

    u_raw, v_raw = ground_contact_pixel
    _, v_undist = _undistort_pixel(u_raw, v_raw, intrinsics)
    ray_angle = math.atan2(v_undist - intrinsics.cy, intrinsics.fy)
    depression = math.radians(intrinsics.pitch_deg) + ray_angle

    if depression <= math.radians(0.5):
        return DistanceMeasurement(
            method="calibrated_monocular",
            measurement_type="unavailable",
            distance_value=None,
            units="none",
            uncertainty_value=None,
            calibration_status="validated",
            notes=(
                "Target ground contact pixel lies at or above the camera horizon; "
                "ground-plane distance cannot be estimated reliably."
            ),
        )

    h = float(intrinsics.camera_height_m)
    dist_m = h / math.tan(depression)

    # First-order uncertainty from pitch + vertical pixel error
    angle_err = math.radians(pitch_error_deg) + (pixel_error_px / intrinsics.fy)
    sens = h / max(1e-6, math.sin(depression) ** 2)
    uncertainty_m = abs(sens * angle_err)

    return DistanceMeasurement(
        method="calibrated_monocular",
        measurement_type="estimated_metric",
        distance_value=dist_m,
        units="m",
        uncertainty_value=uncertainty_m,
        calibration_status="validated",
        notes=(
            "Ground-plane monocular estimate assuming flat road surface and known "
            f"camera height ({h:.2f} m) & pitch ({intrinsics.pitch_deg:.1f}°)."
        ),
    )


def estimate_monocular_known_height_distance(
    real_object_height_m: float,
    observed_pixel_height: float,
    intrinsics: Optional[CameraIntrinsics],
    pixel_height_error_px: float = 2.0,
) -> DistanceMeasurement:
    """Estimate camera-to-sign distance from a known physical sign height."""
    if intrinsics is None:
        return DistanceMeasurement(
            method="calibrated_monocular",
            measurement_type="unavailable",
            distance_value=None,
            units="none",
            uncertainty_value=None,
            calibration_status="missing_calibration",
            notes="Camera intrinsics missing.",
        )
    issues = intrinsics.validate()
    if issues:
        return DistanceMeasurement(
            method="calibrated_monocular",
            measurement_type="unavailable",
            distance_value=None,
            units="none",
            uncertainty_value=None,
            calibration_status="unvalidated",
            notes="Calibration invalid: " + "; ".join(issues),
        )
    if real_object_height_m <= 0 or observed_pixel_height <= 0:
        raise CalibrationError("Real object height and observed pixel height must be positive.")

    dist_m = (intrinsics.fy * real_object_height_m) / float(observed_pixel_height)
    uncertainty_m = dist_m * (float(pixel_height_error_px) / float(observed_pixel_height))
    return DistanceMeasurement(
        method="calibrated_monocular",
        measurement_type="estimated_metric",
        distance_value=dist_m,
        units="m",
        uncertainty_value=uncertainty_m,
        calibration_status="validated",
        notes=f"Pinhole projection using known object height {real_object_height_m:.2f} m.",
    )


def estimate_stereo_depth(
    disparity_px: float,
    calibration: Optional[StereoCalibration],
) -> DistanceMeasurement:
    """Calculate metric depth from rectified stereo disparity: Z = (f * B) / d."""
    if calibration is None:
        return DistanceMeasurement(
            method="stereo_camera",
            measurement_type="unavailable",
            distance_value=None,
            units="none",
            uncertainty_value=None,
            calibration_status="missing_calibration",
            notes="Stereo calibration parameters were not supplied.",
        )
    issues = calibration.validate()
    if issues:
        return DistanceMeasurement(
            method="stereo_camera",
            measurement_type="unavailable",
            distance_value=None,
            units="none",
            uncertainty_value=None,
            calibration_status="unvalidated",
            notes="Stereo calibration invalid: " + "; ".join(issues),
        )
    if disparity_px <= 0:
        return DistanceMeasurement(
            method="stereo_camera",
            measurement_type="unavailable",
            distance_value=None,
            units="none",
            uncertainty_value=None,
            calibration_status="validated",
            notes=f"Non-positive disparity ({disparity_px:.2f} px); depth undefined.",
        )

    fx = calibration.left_intrinsics.fx
    dist_m = (fx * calibration.baseline_m) / float(disparity_px)
    uncertainty_m = dist_m * (calibration.disparity_error_px / float(disparity_px))
    return DistanceMeasurement(
        method="stereo_camera",
        measurement_type="estimated_metric",
        distance_value=dist_m,
        units="m",
        uncertainty_value=uncertainty_m,
        calibration_status="validated",
        notes=(
            f"Stereo triangulation using baseline={calibration.baseline_m:.3f} m "
            f"and fx={fx:.1f} px."
        ),
    )


def estimate_gps_distance(
    point_a: Optional[GeoPoint],
    point_b: Optional[GeoPoint],
    max_timestamp_drift_sec: Optional[float] = None,
) -> DistanceMeasurement:
    """Compute WGS-84 Haversine distance in metres between two GPS coordinates."""
    if point_a is None or point_b is None:
        return DistanceMeasurement(
            method="gps_imu",
            measurement_type="unavailable",
            distance_value=None,
            units="none",
            uncertainty_value=None,
            calibration_status="missing_gps",
            notes="One or both GPS coordinates are unavailable.",
        )

    lat1, lon1 = math.radians(point_a.lat), math.radians(point_a.lon)
    lat2, lon2 = math.radians(point_b.lat), math.radians(point_b.lon)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = (
        math.sin(dlat / 2.0) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2.0) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    dist_m = _EARTH_RADIUS_M * c

    acc_a = point_a.accuracy_m if point_a.accuracy_m is not None else 5.0
    acc_b = point_b.accuracy_m if point_b.accuracy_m is not None else 5.0
    uncertainty_m = math.hypot(acc_a, acc_b)

    notes = "Haversine geodesic distance from GPS coordinates."
    if (
        max_timestamp_drift_sec is not None
        and point_a.timestamp_sec is not None
        and point_b.timestamp_sec is not None
    ):
        drift = abs(point_b.timestamp_sec - point_a.timestamp_sec)
        if drift > max_timestamp_drift_sec:
            notes += f" Warning: timestamp drift {drift:.2f}s exceeds {max_timestamp_drift_sec:.2f}s."

    return DistanceMeasurement(
        method="gps_imu",
        measurement_type="gps_derived",
        distance_value=dist_m,
        units="m",
        uncertainty_value=uncertainty_m,
        calibration_status="gps_estimated",
        notes=notes,
    )


def align_gps_by_timestamp(
    target_timestamp_sec: float,
    gps_track: Sequence[GeoPoint],
    max_delta_sec: float = 1.0,
) -> Optional[GeoPoint]:
    """Select the nearest timestamp-aligned GPS fix within `max_delta_sec`."""
    candidates = [p for p in gps_track if p.timestamp_sec is not None]
    if not candidates:
        return None
    nearest = min(candidates, key=lambda p: abs(float(p.timestamp_sec) - target_timestamp_sec))
    if abs(float(nearest.timestamp_sec) - target_timestamp_sec) > max_delta_sec:
        return None
    return nearest
