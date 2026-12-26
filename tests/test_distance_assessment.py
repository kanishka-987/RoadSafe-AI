"""Tests for Module 7 warning-distance estimators, association & adequacy rules."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from modules.distance_assessment import (
    CalibrationError,
    CameraIntrinsics,
    GeoPoint,
    HazardRecord,
    Point3D,
    ReferenceRequirement,
    SignObservationInput,
    StereoCalibration,
    align_gps_by_timestamp,
    associate_sign_with_hazard,
    convert_distance,
    estimate_gps_distance,
    estimate_monocular_ground_plane_distance,
    estimate_monocular_known_height_distance,
    estimate_stereo_depth,
    evaluate_warning_adequacy,
    load_distance_references,
    measure_pixel_distance,
    measure_simulation_ground_truth_distance,
    save_distance_schematic,
)


def _valid_intrinsics() -> CameraIntrinsics:
    return CameraIntrinsics(
        fx=800.0,
        fy=800.0,
        cx=640.0,
        cy=360.0,
        image_width=1280,
        image_height=720,
        camera_height_m=1.5,
        pitch_deg=0.0,
        is_validated=True,
    )


def test_simulation_ground_truth_and_unit_conversion() -> None:
    m = measure_simulation_ground_truth_distance(
        Point3D(0.0, 0.0, 0.0), Point3D(120.0, 0.0, 0.0)
    )
    assert m.distance_value == pytest.approx(120.0)
    assert m.units == "m"
    assert m.uncertainty_value == pytest.approx(0.0)
    assert m.calibration_status == "simulation_exact"
    assert m.measurement_type == "simulated_ground_truth"

    # Unit conversions
    assert convert_distance(1000.0, "m", "km") == pytest.approx(1.0)
    assert convert_distance(100.0, "m", "ft") == pytest.approx(328.084, rel=1e-4)
    # Refuse converting pixels to metres!
    with pytest.raises(ValueError, match="pixel"):
        convert_distance(120.0, "px", "m")

    px = measure_pixel_distance((10, 20), (130, 20))
    assert px.distance_value == pytest.approx(120.0)
    assert px.units == "px"
    assert px.measurement_type == "pixel_distance"


def test_monocular_ground_plane_known_height_and_perspective_errors() -> None:
    cam = _valid_intrinsics()
    # Ground point at v = cy + 60 px -> angle = atan(60/800) -> Z = 1.5 / (60/800) = 20.0 m EXACT!
    est = estimate_monocular_ground_plane_distance((640.0, 420.0), cam)
    assert est.distance_value == pytest.approx(20.0, abs=1e-2)
    assert est.uncertainty_value is not None and est.uncertainty_value > 0.0
    assert est.calibration_status == "validated"

    # Different camera height (perspective shift: 3.0 m doubles distance to 40.0 m)
    cam_high = CameraIntrinsics(
        fx=800.0, fy=800.0, cx=640.0, cy=360.0, image_width=1280, image_height=720,
        camera_height_m=3.0, pitch_deg=0.0, is_validated=True,
    )
    est_high = estimate_monocular_ground_plane_distance((640.0, 420.0), cam_high)
    assert est_high.distance_value == pytest.approx(40.0, abs=1e-2)

    # Point above horizon rejected cleanly
    horizon = estimate_monocular_ground_plane_distance((640.0, 300.0), cam)
    assert horizon.distance_value is None

    # Known-height pinhole projection: fy=800, H=0.9m, h_px=36 -> Z = 20.0m
    est_h = estimate_monocular_known_height_distance(0.9, 36.0, cam)
    assert est_h.distance_value == pytest.approx(20.0, rel=1e-4)

    # Missing & unvalidated calibration handled gracefully
    missing = estimate_monocular_ground_plane_distance((640.0, 420.0), None)
    assert missing.calibration_status == "missing_calibration"
    assert missing.distance_value is None

    bad_cam = CameraIntrinsics(
        fx=-10.0, fy=800.0, cx=640.0, cy=360.0, image_width=1280, image_height=720,
        camera_height_m=1.5, is_validated=False,
    )
    invalid = estimate_monocular_ground_plane_distance((640.0, 420.0), bad_cam)
    assert invalid.calibration_status == "unvalidated"
    assert invalid.distance_value is None


def test_stereo_depth_and_gps_alignment() -> None:
    stereo = StereoCalibration(left_intrinsics=_valid_intrinsics(), baseline_m=0.25, disparity_error_px=0.5)
    # Z = (800 * 0.25) / 10 = 20.0 m; uncertainty = 20 * (0.5/10) = 1.0 m
    s_est = estimate_stereo_depth(10.0, stereo)
    assert s_est.distance_value == pytest.approx(20.0)
    assert s_est.uncertainty_value == pytest.approx(1.0)
    assert estimate_stereo_depth(0.0, stereo).distance_value is None

    # GPS: ~0.001 deg latitude ≈ 111.19 m
    p1 = GeoPoint(19.0760, 72.8777, timestamp_sec=10.0, accuracy_m=3.0)
    p2 = GeoPoint(19.0770, 72.8777, timestamp_sec=15.0, accuracy_m=4.0)
    gps_est = estimate_gps_distance(p1, p2)
    assert gps_est.distance_value == pytest.approx(111.19, abs=1.0)
    assert gps_est.uncertainty_value == pytest.approx(5.0)
    assert gps_est.measurement_type == "gps_derived"
    assert estimate_gps_distance(p1, None).calibration_status == "missing_gps"

    aligned = align_gps_by_timestamp(10.4, [p1, p2], max_delta_sec=1.0)
    assert aligned == p1
    assert align_gps_by_timestamp(12.5, [p1, p2], max_delta_sec=1.0) is None


def test_sign_hazard_association_and_inspector_override() -> None:
    sign = SignObservationInput("s1", "sharp_curve", "Sharp Curve", "SEG-1", position_3d=Point3D(0, 0))
    wrong_type = HazardRecord("h_wrong", "narrow_bridge", "SEG-1", position_3d=Point3D(10, 0))
    wrong_seg = HazardRecord("h_seg", "sharp_curve", "SEG-2", position_3d=Point3D(50, 0))
    correct = HazardRecord("h_ok", "sharp_curve", "SEG-1", position_3d=Point3D(120, 0))

    assoc = associate_sign_with_hazard(sign, [wrong_type, wrong_seg, correct])
    assert assoc.hazard_id == "h_ok"
    assert assoc.association_method == "segment_and_type_proximity"

    # Inspector override corrects association cleanly
    override = associate_sign_with_hazard(sign, [wrong_type, correct], inspector_override_hazard_id="h_wrong")
    assert override.hazard_id == "h_wrong"
    assert override.is_inspector_corrected is True


def test_adequacy_uncertainty_unverified_and_unavailable_references(tmp_path: Path) -> None:
    sign = SignObservationInput("s1", "sharp_curve", "Sharp Curve", "SEG-1", position_3d=Point3D(0, 0))
    haz_ok = HazardRecord("h1", "sharp_curve", "SEG-1", position_3d=Point3D(130, 0))
    haz_short = HazardRecord("h2", "sharp_curve", "SEG-1", position_3d=Point3D(80, 0))

    verified_ref = [
        ReferenceRequirement("sharp_curve", "national_highway", 80.0, 120.0, "TEST_VERIFIED_REF", is_verified_standard=True)
    ]

    # Adequate under verified reference
    r_ok = evaluate_warning_adequacy(sign, [haz_ok], "national_highway", speed_kmh=80.0, references=verified_ref)
    assert r_ok.adequacy_assessment == "Adequate under configured reference"

    # Potentially inadequate under verified reference
    r_short = evaluate_warning_adequacy(sign, [haz_short], "national_highway", speed_kmh=80.0, references=verified_ref)
    assert r_short.adequacy_assessment == "Potentially inadequate"

    # Pixel-only measurement NEVER evaluated as adequate/inadequate metres
    px_meas = measure_pixel_distance((0, 0), (500, 0))
    r_px = evaluate_warning_adequacy(sign, [haz_ok], "national_highway", speed_kmh=80.0, measurement_override=px_meas, references=verified_ref)
    assert r_px.adequacy_assessment == "Insufficient measurement data"

    # Unavailable reference returns explicit text
    r_unavail = evaluate_warning_adequacy(sign, [haz_ok], "rural_road", speed_kmh=40.0, references=verified_ref)
    assert r_unavail.reference_requirement == "Reference requirement unavailable"
    assert r_unavail.adequacy_assessment == "Insufficient measurement data"

    # Default YAML demo entries are marked unverified -> require manual verification
    default_refs = load_distance_references()
    r_demo = evaluate_warning_adequacy(sign, [haz_ok], "national_highway", speed_kmh=80.0, references=default_refs)
    assert r_demo.adequacy_assessment == "Requires manual verification"
    assert "UNVERIFIED DEMO" in r_demo.reference_requirement

    # Export schematic PNG & JSON
    img_path = save_distance_schematic(r_ok, tmp_path / "schematic.png")
    json_path = r_ok.export_json(tmp_path / "distance.json")
    assert img_path.is_file() and json_path.is_file()
