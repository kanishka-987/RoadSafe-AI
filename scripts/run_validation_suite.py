r"""RoadSafe AI – Module 11 Controlled Validation & CPU Benchmark Runner.

Executes four reproducible controlled demonstration scenarios (explicitly
labelled SYNTHETIC) plus CPU-only performance benchmarks. All outputs are
saved under `outputs/validation/` without modifying existing inspection history,
datasets, model weights, or `outputs/reports/roadsafe_inspections.db`.

Usage:
    .\.venv\Scripts\python.exe scripts/run_validation_suite.py
"""

from __future__ import annotations

import json
import math
import platform
import shutil
import sys
import tempfile
import time
import tracemalloc
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from config.settings import settings
from modules.distance_assessment import (
    CameraIntrinsics,
    HazardRecord,
    Point3D,
    SignObservationInput,
    estimate_monocular_ground_plane_distance,
    evaluate_warning_adequacy,
    load_distance_references,
    measure_simulation_ground_truth_distance,
    save_distance_schematic,
)
from modules.missing_sign import (
    CoverageSummary,
    ObservedSignEvidence,
    RoadSegment,
    assess_missing_signs,
    load_verification_history,
    record_verification_decision,
)
from modules.obstruction import assess_sign_obstruction
from modules.reporting import (
    InspectionDatabase,
    StoredInspectionRecord,
    generate_inspection_pdf,
)
from modules.risk_assessment import (
    assess_inspection_risks,
    from_distance_assessment,
    from_missing_sign_finding,
    from_obstruction_assessment,
    from_visibility_assessment,
)
from modules.video_processing import FrameSamplingConfig, process_road_video
from modules.visibility import assess_sign_crop
from utils.validators import validate_image_bytes


VALIDATION_DIR = settings.outputs_dir / "validation"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _draw_synthetic_warning_sign(
    width: int = 640,
    height: int = 480,
    center: tuple[int, int] = (320, 240),
    side: int = 180,
    add_foliage: bool = False,
    bg_color: tuple[int, int, int] = (175, 195, 210),
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Create a clearly labelled SYNTHETIC warning-sign scene (BGR)."""
    canvas = np.full((height, width, 3), bg_color, dtype=np.uint8)
    # Road band near bottom for realism
    canvas[int(height * 0.72) :, :] = (85, 85, 90)
    cx, cy = center
    half = side // 2
    tri_h = int(side * 0.866)
    top = (cx, cy - tri_h // 2)
    left = (cx - half, cy + tri_h // 2)
    right = (cx + half, cy + tri_h // 2)
    pts = np.array([top, left, right], dtype=np.int32)

    # White triangular plate with red border + dark curve symbol
    cv2.fillPoly(canvas, [pts], (245, 245, 245))
    cv2.polylines(canvas, [pts], isClosed=True, color=(30, 30, 215), thickness=max(6, side // 14))
    # Simple curved arrow pictogram
    cv2.ellipse(
        canvas,
        (cx + side // 10, cy + tri_h // 6),
        (side // 5, side // 4),
        0,
        180,
        290,
        (25, 25, 25),
        max(4, side // 22),
    )

    # Sign pole
    pole_top = (cx, cy + tri_h // 2)
    cv2.rectangle(canvas, (pole_top[0] - 6, pole_top[1]), (pole_top[0] + 6, height), (95, 95, 100), -1)

    bbox = (
        max(0, left[0] - 6),
        max(0, top[1] - 6),
        min(width, right[0] + 6),
        min(height, left[1] + 6),
    )

    if add_foliage:
        # Paint encroaching green leaves/branch crossing from right edge across sign face
        rng = np.random.default_rng(42)
        for ox in range(cx - 10, right[0] + 85, 14):
            for oy in range(top[1] - 10, left[1] + 20, 14):
                rx = int(rng.integers(14, 24))
                ry = int(rng.integers(10, 18))
                shade_g = int(rng.integers(105, 165))
                shade_r = int(rng.integers(20, 55))
                shade_b = int(rng.integers(15, 45))
                cv2.ellipse(canvas, (ox, oy), (rx, ry), int(rng.integers(0, 180)), 0, 360, (shade_b, shade_g, shade_r), -1)

    # Explicit synthetic watermark
    cv2.putText(
        canvas,
        "SYNTHETIC TEST FIXTURE",
        (12, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (40, 40, 40),
        2,
    )
    return canvas, bbox


def run_scenario_1_missing_sign(base_dir: Path) -> Dict[str, Any]:
    """Scenario 1: Missing warning sign with verified inventory and complete coverage."""
    out_dir = base_dir / "scenario_1_missing_sign"
    out_dir.mkdir(parents=True, exist_ok=True)

    today = date.today().isoformat()
    segment = RoadSegment(
        segment_id="SYNTH_SEG_01",
        road_name="Synthetic Highway Test Corridor",
        description="Controlled missing sharp-curve warning sign fixture.",
        road_category="State Highway (Synthetic)",
        known_hazards=("sharp_curve",),
        expected_warning_signs=("sharp_curve",),
        expected_regulatory_signs=("speed_limit",),
        inventory_source="SYNTHETIC_GROUND_TRUTH_INVENTORY",
        last_verification_date=today,
        is_sample_data=False,
    )

    # Ground truth: speed_limit IS present; sharp_curve IS ABSENT across 10 good frames.
    observations = [
        ObservedSignEvidence(
            sign_code="speed_limit",
            class_name="Speed Limit",
            confidence=0.91,
            frame_number=idx * 5,
            timestamp_sec=idx * 0.5,
            detection_id=f"det_sl_{idx}",
            track_id="trk_sl_1",
        )
        for idx in range(5)
    ]
    coverage = CoverageSummary(
        total_frames_sampled=10,
        good_quality_frames=10,
        poor_visibility_frames=0,
        video_coverage_complete=True,
        detector_available=True,
        video_duration_sec=10.0,
    )

    report = assess_missing_signs(
        segment=segment,
        observations=observations,
        coverage=coverage,
        inspection_id="SYNTH_SCENARIO_1",
        output_dir=out_dir,
    )

    # Verify findings against ground truth
    status_by_sign = {f.expected_sign: f.observed_status for f in report.findings}
    missing_finding = next(
        (f for f in report.findings if f.expected_sign == "sharp_curve"), None
    )

    # Inspector verification step
    history_path = out_dir / "verification_history.jsonl"
    if history_path.exists():
        history_path.unlink()
    audit_entry = None
    if missing_finding is not None:
        audit_entry = record_verification_decision(
            report=report,
            finding_id=missing_finding.finding_id,
            new_status="confirmed_deficiency",
            inspector_name="QA Validation Reviewer",
            comment="Confirmed absence in controlled synthetic fixture.",
            history_path=history_path,
        )

    risk_candidates = [
        c for f in report.findings if (c := from_missing_sign_finding(f)) is not None
    ]
    risk_report = assess_inspection_risks(
        risk_candidates, inspection_id="SYNTH_SCENARIO_1", output_dir=out_dir
    )

    passed = (
        status_by_sign.get("sharp_curve") == "potentially_missing"
        and status_by_sign.get("speed_limit") == "observed"
        and audit_entry is not None
        and len(load_verification_history(history_path)) == 1
        and len(risk_report.findings) >= 1
    )

    payload = {
        "scenario": "Scenario 1: Missing warning sign",
        "is_synthetic": True,
        "ground_truth": {
            "expected_signs": ["sharp_curve", "speed_limit"],
            "sharp_curve_present": False,
            "speed_limit_present": True,
            "expected_outcome": {"sharp_curve": "potentially_missing", "speed_limit": "observed"},
        },
        "actual_output": {
            "status_by_sign": status_by_sign,
            "inspector_verified_status": missing_finding.verification_status if missing_finding else None,
            "verification_audit_entries": len(load_verification_history(history_path)),
            "risk_finding_count": len(risk_report.findings),
            "risk_priorities": risk_report.priority_counts(),
        },
        "passed": passed,
    }
    (out_dir / "result.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_scenario_2_obstructed_sign(base_dir: Path) -> Dict[str, Any]:
    """Scenario 2: Obstructed warning sign with encroaching green vegetation."""
    out_dir = base_dir / "scenario_2_obstructed_sign"
    out_dir.mkdir(parents=True, exist_ok=True)

    clear_bgr, clear_bbox = _draw_synthetic_warning_sign(add_foliage=False)
    obs_bgr, obs_bbox = _draw_synthetic_warning_sign(add_foliage=True)
    cv2.imwrite(str(out_dir / "input_clear_synthetic.png"), clear_bgr)
    cv2.imwrite(str(out_dir / "input_obstructed_synthetic.png"), obs_bgr)

    clear_res = assess_sign_obstruction(
        image=clear_bgr,
        sign_bbox=clear_bbox,
        class_name="Sharp Curve",
        inspection_id="SYNTH_SCENARIO_2",
        detection_id="det_clear",
        evidence_output_dir=out_dir,
    )
    obs_res = assess_sign_obstruction(
        image=obs_bgr,
        sign_bbox=obs_bbox,
        class_name="Sharp Curve",
        inspection_id="SYNTH_SCENARIO_2",
        detection_id="det_obstructed",
        evidence_output_dir=out_dir,
    )

    risk_candidates = [
        c for o in (clear_res, obs_res) if (c := from_obstruction_assessment(o, segment_id="SYNTH_SEG_02")) is not None
    ]
    risk_report = assess_inspection_risks(
        risk_candidates, inspection_id="SYNTH_SCENARIO_2", output_dir=out_dir
    )

    passed = (
        clear_res.status == "no_obstruction_detected"
        and obs_res.status in {"partial_obstruction", "substantial_obstruction"}
        and obs_res.obstruction_category == "vegetation"
        and obs_res.estimated_overlap_ratio > 0.15
        and obs_res.evidence_image_path is not None
        and Path(obs_res.evidence_image_path).is_file()
        and len(risk_report.findings) >= 1
    )

    payload = {
        "scenario": "Scenario 2: Obstructed warning sign",
        "is_synthetic": True,
        "ground_truth": {
            "clear_sign_obstructed": False,
            "foliage_sign_obstructed": True,
            "obstruction_category": "vegetation",
        },
        "actual_output": {
            "clear_status": clear_res.status,
            "clear_overlap_ratio": round(clear_res.estimated_overlap_ratio, 4),
            "obstructed_status": obs_res.status,
            "obstructed_category": obs_res.obstruction_category,
            "obstructed_overlap_ratio": round(obs_res.estimated_overlap_ratio, 4),
            "evidence_image_path": obs_res.evidence_image_path,
            "risk_finding_count": len(risk_report.findings),
            "risk_priorities": risk_report.priority_counts(),
        },
        "passed": passed,
    }
    (out_dir / "result.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_scenario_3_insufficient_distance(base_dir: Path) -> Dict[str, Any]:
    """Scenario 3: Insufficient warning distance with exact simulation ground truth."""
    out_dir = base_dir / "scenario_3_insufficient_distance"
    out_dir.mkdir(parents=True, exist_ok=True)

    sign_pos = Point3D(x_m=0.0, y_m=0.0, z_m=0.0)
    hazard_pos = Point3D(x_m=0.0, y_m=80.0, z_m=0.0)  # Exact 80.0 m

    gt_meas = measure_simulation_ground_truth_distance(sign_pos, hazard_pos)

    # Also cross-check calibrated monocular ground-plane formula against exact geometry
    # Camera height 1.5 m, horizontal pitch 0 deg, focal length fy=800, cy=360.
    # Ground point at distance Z=30 m projects to v = cy + fy * (H / Z) = 360 + 800 * (1.5 / 30) = 400 px
    intrinsics = CameraIntrinsics(
        fx=800.0, fy=800.0, cx=640.0, cy=360.0,
        image_width=1280, image_height=720,
        camera_height_m=1.5, pitch_deg=0.0, is_validated=True,
    )
    mono_meas = estimate_monocular_ground_plane_distance(
        ground_contact_pixel=(640.0, 400.0), intrinsics=intrinsics
    )
    mono_abs_err = abs(float(mono_meas.distance_value) - 30.0) if mono_meas.distance_value is not None else None

    sign = SignObservationInput(
        sign_id="SIGN_SC_01",
        sign_code="sharp_curve",
        sign_name="Sharp Curve",
        segment_id="SYNTH_SEG_03",
        position_3d=sign_pos,
    )
    hazards = [
        HazardRecord(
            hazard_id="HAZ_SC_01",
            hazard_type="sharp_curve",
            segment_id="SYNTH_SEG_03",
            position_3d=hazard_pos,
            description="Synthetic sharp curve hazard 80 m past warning sign.",
        )
    ]
    refs = load_distance_references()
    assessment = evaluate_warning_adequacy(
        sign=sign,
        hazards=hazards,
        road_type="national_highway",
        speed_kmh=80.0,
        inspection_id="SYNTH_SCENARIO_3",
        references=refs,
        allow_unverified_demo_reference=True,  # Explicitly flagged as non-official prototype ref
    )

    schematic_path = save_distance_schematic(assessment, out_dir / "distance_schematic.png")

    risk_candidates = [
        c for c in [from_distance_assessment(assessment, segment_id="SYNTH_SEG_03")] if c is not None
    ]
    risk_report = assess_inspection_risks(
        risk_candidates, inspection_id="SYNTH_SCENARIO_3", output_dir=out_dir
    )

    passed = (
        gt_meas.distance_value is not None
        and abs(gt_meas.distance_value - 80.0) < 1e-6
        and mono_abs_err is not None
        and mono_abs_err < 0.05
        and assessment.adequacy_assessment == "Potentially inadequate"
        and schematic_path.is_file()
        and len(risk_report.findings) == 1
    )

    payload = {
        "scenario": "Scenario 3: Insufficient warning distance",
        "is_synthetic": True,
        "ground_truth": {
            "sign_to_hazard_m": 80.0,
            "monocular_check_distance_m": 30.0,
            "expected_adequacy": "Potentially inadequate (vs unverified prototype demo reference)",
        },
        "actual_output": {
            "calculated_distance_m": assessment.measurement.distance_value,
            "units": assessment.measurement.units,
            "measurement_method": assessment.measurement.method,
            "measurement_uncertainty_m": assessment.measurement.uncertainty_value,
            "reference_requirement": assessment.reference_requirement,
            "adequacy_assessment": assessment.adequacy_assessment,
            "monocular_estimated_m": round(float(mono_meas.distance_value), 3) if mono_meas.distance_value else None,
            "monocular_abs_error_m": round(float(mono_abs_err), 4) if mono_abs_err is not None else None,
            "schematic_path": str(schematic_path),
            "risk_priorities": risk_report.priority_counts(),
        },
        "passed": passed,
    }
    (out_dir / "result.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_scenario_4_poor_visibility(base_dir: Path) -> Dict[str, Any]:
    """Scenario 4: Controlled poor environmental visibility comparison."""
    out_dir = base_dir / "scenario_4_poor_visibility"
    out_dir.mkdir(parents=True, exist_ok=True)

    base_bgr, bbox = _draw_synthetic_warning_sign(add_foliage=False)

    # Create controlled degradations
    dark_bgr = np.clip(base_bgr.astype(np.float32) * 0.22, 0, 255).astype(np.uint8)
    blur_bgr = cv2.GaussianBlur(base_bgr, (21, 21), 7.5)
    low_contrast_bgr = np.clip((base_bgr.astype(np.float32) - 128.0) * 0.18 + 135.0, 0, 255).astype(np.uint8)
    glare_bgr = np.clip(base_bgr.astype(np.float32) * 0.35 + 195.0, 0, 255).astype(np.uint8)

    variants = [
        ("clear", base_bgr, False),
        ("dark_low_light", dark_bgr, True),
        ("blurred", blur_bgr, True),
        ("low_contrast_hazy", low_contrast_bgr, True),
        ("overexposed_glare", glare_bgr, True),
    ]

    comparison_rows: List[Dict[str, Any]] = []
    risk_candidates = []
    tiles: List[Image.Image] = []

    for label, img_bgr, expect_concern in variants:
        cv2.imwrite(str(out_dir / f"{label}.png"), img_bgr)
        res = assess_sign_crop(
            image=img_bgr,
            bbox=bbox,
            class_name="Sharp Curve",
            inspection_id="SYNTH_SCENARIO_4",
            detection_id=f"det_{label}",
            save_crops_dir=out_dir / "crops",
        )
        has_concern = len(res.visibility_concerns) > 0
        comparison_rows.append({
            "condition": label,
            "mean_brightness": round(res.measured_quality.mean_brightness, 2),
            "rms_contrast": round(res.measured_quality.rms_contrast, 2),
            "laplacian_blur": round(res.measured_quality.laplacian_variance, 2),
            "mean_saturation": round(res.measured_quality.mean_saturation, 2),
            "condition_label": res.condition_observation.condition_label,
            "concerns": "; ".join(res.visibility_concerns),
            "expected_concern": expect_concern,
            "concern_detected": has_concern,
            "matched_expectation": has_concern == expect_concern,
            "model_prediction_used": res.condition_observation.model_prediction_used,
        })
        c = from_visibility_assessment(res, segment_id="SYNTH_SEG_04")
        if c is not None:
            risk_candidates.append(c)

        x1, y1, x2, y2 = bbox
        crop_rgb = cv2.cvtColor(img_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
        tile = Image.fromarray(crop_rgb).resize((180, 180))
        d = ImageDraw.Draw(tile)
        d.rectangle([0, 0, 180, 22], fill=(15, 23, 42))
        d.text((6, 5), label, fill=(255, 255, 255))
        tiles.append(tile)

    # Save visual comparison strip
    strip = Image.new("RGB", (180 * len(tiles), 180), (255, 255, 255))
    for i, t in enumerate(tiles):
        strip.paste(t, (i * 180, 0))
    strip_path = out_dir / "visibility_comparison_strip.png"
    strip.save(strip_path)

    pd.DataFrame(comparison_rows).to_csv(out_dir / "visibility_comparison.csv", index=False)
    risk_report = assess_inspection_risks(
        risk_candidates, inspection_id="SYNTH_SCENARIO_4", output_dir=out_dir
    )

    passed = all(row["matched_expectation"] for row in comparison_rows) and all(
        not row["model_prediction_used"] for row in comparison_rows
    )

    payload = {
        "scenario": "Scenario 4: Poor environmental visibility",
        "is_synthetic": True,
        "ground_truth": {r["condition"]: r["expected_concern"] for r in comparison_rows},
        "actual_output": {
            "rows": comparison_rows,
            "comparison_strip_path": str(strip_path),
            "risk_finding_count": len(risk_report.findings),
        },
        "passed": passed,
    }
    (out_dir / "result.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_cpu_benchmarks(base_dir: Path) -> Dict[str, Any]:
    """Run CPU-only performance benchmarks using synthetic fixtures."""
    temp_dir = Path(tempfile.mkdtemp(prefix="roadsafe_bench_"))
    try:
        # 1. Single-image synthetic assessment pipeline (validation + visibility + obstruction + risk)
        img_bgr, bbox = _draw_synthetic_warning_sign(add_foliage=True)
        ok_enc, enc_buf = cv2.imencode(".png", img_bgr)
        assert ok_enc
        img_bytes = enc_buf.tobytes()

        t0 = time.perf_counter()
        v_check = validate_image_bytes(img_bytes, "bench_sign.png", settings)
        assert v_check.is_valid
        vis_res = assess_sign_crop(img_bgr, bbox, class_name="Sharp Curve", inspection_id="BENCH_IMG")
        obs_res = assess_sign_obstruction(img_bgr, bbox, class_name="Sharp Curve", inspection_id="BENCH_IMG")
        cands = [
            c
            for c in (
                from_visibility_assessment(vis_res, segment_id="BENCH_SEG"),
                from_obstruction_assessment(obs_res, segment_id="BENCH_SEG"),
            )
            if c is not None
        ]
        risk_rep = assess_inspection_risks(cands, inspection_id="BENCH_IMG")
        single_img_ms = (time.perf_counter() - t0) * 1000.0

        # 2. Streaming 720p@30fps 90-frame synthetic video extraction + peak heap
        vid_path = temp_dir / "bench_720p_90f.avi"
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        writer = cv2.VideoWriter(str(vid_path), fourcc, 30.0, (1280, 720))
        base_720 = cv2.resize(img_bgr, (1280, 720))
        for i in range(90):
            frame = base_720.copy()
            cv2.putText(frame, f"FRAME {i}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            writer.write(frame)
        writer.release()

        tracemalloc.start()
        t_vid = time.perf_counter()
        vid_res = process_road_video(
            video_path=vid_path,
            sampling_config=FrameSamplingConfig(
                sampling_mode="interval",
                frame_interval=10,
                max_frames=10,
                resize_max_width=960,
                save_raw_frames=False,
                save_annotated_frames=False,
            ),
            weights_path=temp_dir / "no_weights.pt",
            inspection_id="BENCH_VID_M11",
            app_settings=settings,
        )
        vid_elapsed_s = time.perf_counter() - t_vid
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        # 3. Clean up any empty folder created under evidence/frames/BENCH_VID_M11
        ev_bench_dir = settings.evidence_frames_dir / "BENCH_VID_M11"
        if ev_bench_dir.exists():
            shutil.rmtree(ev_bench_dir, ignore_errors=True)

        # 4. ReportLab 6-section PDF generation
        rec = StoredInspectionRecord(
            inspection_id="BENCH_PDF_01",
            road_name="Benchmark Corridor",
            segment_id="BENCH_SEG",
            location="Synthetic Test Site",
            inspection_date=date.today().isoformat(),
            inspector_name="Benchmark Suite",
            input_type="image",
            unique_signs_observed=1,
            total_detections=1,
            potential_deficiencies=len(risk_rep.findings),
            pending_verifications=len(risk_rep.findings),
            high_priority_findings=sum(
                v for k, v in risk_rep.priority_counts().items() if "High" in k or "Critical" in k
            ),
            sign_class_counts={"Sharp Curve": 1},
            deficiency_category_counts=risk_rep.category_counts(),
            priority_counts=risk_rep.priority_counts(),
            module_outputs={
                "risk": risk_rep.to_dict(),
                "visibility": [vis_res.to_dict()],
                "obstruction": [obs_res.to_dict()],
                "gps": {"lat": 12.9716, "lon": 77.5946},
            },
        )
        pdf_path = temp_dir / "bench_report.pdf"
        t_pdf = time.perf_counter()
        generate_inspection_pdf(rec, pdf_path, app_version=settings.project_version)
        pdf_ms = (time.perf_counter() - t_pdf) * 1000.0
        pdf_bytes = pdf_path.stat().st_size

        # 5. SQLite batch insert (20 records) & query latency on isolated temp DB
        db_path = temp_dir / "bench_tmp.db"
        db = InspectionDatabase(db_path)
        t_ins = time.perf_counter()
        for i in range(20):
            r = StoredInspectionRecord(
                inspection_id=f"BENCH_DB_{i:03d}",
                road_name=f"Road {i}",
                segment_id=f"SEG_{i % 4}",
                location="Synthetic",
                inspection_date=date.today().isoformat(),
                inspector_name="Bench",
                potential_deficiencies=len(risk_rep.findings),
                module_outputs={"risk": risk_rep.to_dict()},
            )
            db.insert_inspection(r)
        db_insert_ms = (time.perf_counter() - t_ins) * 1000.0

        t_qry = time.perf_counter()
        rows = db.list_inspections()
        db_query_ms = (time.perf_counter() - t_qry) * 1000.0
        assert len(rows) == 20

        bench = {
            "timestamp": _utc_now(),
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "device": "cpu",
            "model_loading_time_ms": "N/A — no trained Indian traffic-sign weights staged",
            "yolo_single_image_inference_ms": "N/A — no trained Indian traffic-sign weights staged",
            "synthetic_cv_pipeline_ms": round(single_img_ms, 2),
            "video_720p_90f_extraction": {
                "frames_total": 90,
                "frames_extracted": vid_res.frames_extracted,
                "elapsed_sec": round(vid_elapsed_s, 3),
                "extracted_fps": round(vid_res.frames_extracted / max(vid_elapsed_s, 1e-6), 2),
                "peak_python_heap_mb": round(peak_bytes / (1024 * 1024), 2),
            },
            "pdf_generation": {
                "elapsed_ms": round(pdf_ms, 2),
                "size_bytes": pdf_bytes,
            },
            "sqlite_20_records": {
                "batch_insert_ms": round(db_insert_ms, 2),
                "avg_insert_ms": round(db_insert_ms / 20.0, 2),
                "list_query_ms": round(db_query_ms, 2),
            },
        }
        (base_dir / "performance_benchmarks.json").write_text(
            json.dumps(bench, indent=2), encoding="utf-8"
        )
        return bench
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def main() -> int:
    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)
    scenarios = [
        run_scenario_1_missing_sign(VALIDATION_DIR),
        run_scenario_2_obstructed_sign(VALIDATION_DIR),
        run_scenario_3_insufficient_distance(VALIDATION_DIR),
        run_scenario_4_poor_visibility(VALIDATION_DIR),
    ]
    benchmarks = run_cpu_benchmarks(VALIDATION_DIR)

    all_passed = all(s["passed"] for s in scenarios)
    summary = {
        "generated_at": _utc_now(),
        "project": f"{settings.project_name} v{settings.project_version}",
        "disclaimer": (
            "All four controlled demonstrations use SYNTHETIC fixtures to verify "
            "deterministic software logic, explainability, and integration contracts. "
            "Successful synthetic tests do NOT establish real-world model accuracy."
        ),
        "all_scenarios_passed": all_passed,
        "scenarios": scenarios,
        "benchmarks": benchmarks,
    }
    out_file = VALIDATION_DIR / "validation_summary.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    for s in scenarios:
        status = "PASS" if s["passed"] else "FAIL"
        print(f"[{status}] {s['scenario']}")
    print(f"Benchmarks saved to: {VALIDATION_DIR / 'performance_benchmarks.json'}")
    print(f"Summary saved to:    {out_file}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
