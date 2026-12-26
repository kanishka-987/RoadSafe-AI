# RoadSafe AI – Warning-Distance Measurement & Calibration Methodology (Module 7)

Module 7 (`modules/distance_assessment/`) enforces strict unit and calibration
discipline: **arbitrary pixel distances are never converted or labelled as metres.**

---

## 1. Supported Measurement Methods & Formulas

| Method | Formula / Source | Uncertainty Model | Required Inputs |
|---|---|---|---|
| **Simulation Ground Truth** | Euclidean `‖P_hazard − P_sign‖` | `0.0 m` (`simulation_exact`) | Exact 3D/2D metric coordinates |
| **Calibrated Monocular (Ground Plane)** | `Z = h / tan(θ + atan((v_u − c_y) / f_y))` after `cv2.undistortPoints` | First-order pitch (`Δθ`) + pixel (`Δv`) propagation | Validated `fx, fy, cx, cy`, distortion coeffs, height `h`, pitch `θ`, flat-road assumption |
| **Calibrated Monocular (Known Height)** | `Z = (f_y · H_real) / h_px` | `Z · (Δh_px / h_px)` | Validated `fy`, known physical sign height `H_real` |
| **Stereo Camera** | `Z = (f_x · B) / d` | `Z · (σ_d / d)` | Validated stereo `fx`, baseline `B`, positive disparity `d` |
| **GPS / IMU** | WGS-84 Haversine geodesic distance | `hypot(acc_A, acc_B)` | Valid lat/lon fixes (+ optional timestamp alignment) |
| **Uncalibrated Pixels** | `hypot(Δx, Δy)` | `None` | Always `units: "px"`, `measurement_type: "pixel_distance"` |

---

## 2. Camera Calibration Procedure

1. Capture 15–25 images of a flat checkerboard target across angles/distances at the
   camera's exact inspection resolution.
2. Estimate intrinsics (`fx, fy, cx, cy`) and distortion coefficients (`k1, k2, p1, p2, k3`)
   via `cv2.calibrateCamera`.
3. Measure mounting height `camera_height_m` and downward pitch `pitch_deg` accurately
   (e.g., laser inclinometer on parked vehicle on level ground).
4. Record `is_validated: true` only after verifying reprojection error (`< 1 px`) and
   checking known ground-truth cone distances.

---

## 3. Reference Requirements & Uncertainty Rule

- Configured in `models/model_config/warning_distance_rules.yaml`.
- Entries marked `is_verified_standard: false` are **illustrative demo placeholders,
  NOT official Indian road standards**.
- Missing rules return `"Reference requirement unavailable"` and
  `"Insufficient measurement data"`.
- For verified references:
  - `distance − uncertainty >= req` → `Adequate under configured reference`
  - `distance + uncertainty < req` → `Potentially inadequate`
  - Interval straddles `req` → `Requires manual verification`

---

## 4. Limitations

- Ground-plane monocular projection breaks down on **hills, vertical curves, or
  horizon-level points** (rejected cleanly when depression angle `<= 0.5°`).
- Default GPS consumer accuracy (`±3–10 m`) can dominate short urban warning distances.
- Sign-to-hazard association refuses to link objects merely because they appear in
  the same frame; road-segment and hazard-type agreement are required.
