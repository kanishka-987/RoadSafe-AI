"""Main obstruction-assessment orchestrator combining spatial, vegetation & optional detector signals."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image

from config.settings import AppSettings, settings
from modules.detection.schemas import BoundingBox, DetectionResult
from modules.obstruction.config_loader import load_obstruction_config
from modules.obstruction.detector_adapter import AuxiliaryObstructionDetector
from modules.obstruction.schemas import (
    CandidateObject,
    ObstructionConfig,
    ObstructionError,
    SignObstructionAssessment,
)
from modules.obstruction.spatial import analyze_candidate_objects
from modules.obstruction.vegetation import analyze_vegetation_occlusion
from modules.obstruction.visualizer import save_obstruction_evidence
from modules.video_processing.schemas import format_timestamp
from modules.visibility.roi import coerce_to_bgr


def assess_sign_obstruction(
    image: Union[np.ndarray, Image.Image, str, Path],
    sign_bbox: Union[BoundingBox, Tuple[int, int, int, int]],
    class_name: str = "Traffic Sign",
    class_id: int = -1,
    candidate_objects: Sequence[CandidateObject] = (),
    inspection_id: str = "manual",
    detection_id: str = "det_0",
    track_id: Optional[str] = None,
    frame_number: Optional[int] = None,
    timestamp_sec: Optional[float] = None,
    config: Optional[ObstructionConfig] = None,
    evidence_output_dir: Optional[Path] = None,
) -> SignObstructionAssessment:
    """Assess whether a detected sign is obstructed by vegetation or nearby objects."""
    cfg = config or load_obstruction_config()
    bgr = coerce_to_bgr(image)
    img_h, img_w = bgr.shape[:2]

    if isinstance(sign_bbox, BoundingBox):
        raw_x1, raw_y1, raw_x2, raw_y2 = sign_bbox.as_xyxy()
    else:
        raw_x1, raw_y1, raw_x2, raw_y2 = (int(round(v)) for v in sign_bbox)

    sx1 = max(0, min(raw_x1, img_w))
    sy1 = max(0, min(raw_y1, img_h))
    sx2 = max(0, min(raw_x2, img_w))
    sy2 = max(0, min(raw_y2, img_h))
    if sx2 <= sx1 or sy2 <= sy1:
        raise ObstructionError(
            f"Invalid or empty sign bounding box: {(raw_x1, raw_y1, raw_x2, raw_y2)}."
        )

    clipped_box = (sx1, sy1, sx2, sy2)
    sign_area = (sx2 - sx1) * (sy2 - sy1)
    is_small_sign = sign_area < cfg.min_sign_area_for_certainty_px

    # 1. Spatial overlap against candidate objects (vehicles, poles, banners, other signs, etc.)
    spatial_rels = analyze_candidate_objects(clipped_box, candidate_objects, cfg)
    overlapping_rels = [r for r in spatial_rels if r.is_potential_obstruction]

    # 2. Pixel-mask foliage intrusion analysis
    veg_result, veg_mask = analyze_vegetation_occlusion(
        image_bgr=bgr,
        sign_bbox=clipped_box,
        config=cfg,
        class_name=class_name,
    )

    # 3. Synthesize honest assessment status, overlap ratio & explanation
    has_obj_obs = len(overlapping_rels) > 0
    has_veg_obs = veg_result.is_potential_obstruction
    depth_ambiguous = any(r.is_depth_ambiguous for r in overlapping_rels)

    est_overlap = 0.0
    est_visible: Optional[float] = 1.0
    basis = "none"
    category = "none"
    confidence = 0.85
    status = "no_obstruction_detected"
    manual_status = "not_required"
    reasons: List[str] = []

    if has_obj_obs and has_veg_obs:
        top_obj = overlapping_rels[0]
        est_overlap = min(1.0, max(top_obj.sign_overlap_ratio, veg_result.foliage_overlap_ratio))
        basis = "combined"
        if top_obj.sign_overlap_ratio >= veg_result.foliage_overlap_ratio:
            category = top_obj.category
        else:
            category = "vegetation"
        est_visible = (
            max(0.0, 1.0 - est_overlap)
            if top_obj.measurement_basis == "segmentation_mask"
            else None  # Avoid claiming exact 3D visible % from bbox overlap
        )
        reasons.append(
            f"Vegetation mask overlaps {veg_result.foliage_overlap_ratio*100:.1f}% of sign"
        )
        reasons.append(
            f"Candidate '{top_obj.raw_label}' ({top_obj.category}) overlaps "
            f"{top_obj.sign_overlap_ratio*100:.1f}% ({top_obj.measurement_basis})"
        )
        confidence = min(0.78, 0.55 + 0.25 * top_obj.object_confidence)
    elif has_veg_obs:
        est_overlap = veg_result.foliage_overlap_ratio
        est_visible = veg_result.estimated_visible_ratio
        basis = veg_result.measurement_basis
        category = "vegetation"
        reasons.append(veg_result.note)
        confidence = 0.72 if veg_result.crosses_boundary else 0.50
    elif has_obj_obs:
        top_obj = overlapping_rels[0]
        est_overlap = top_obj.sign_overlap_ratio
        basis = top_obj.measurement_basis
        category = top_obj.category
        est_visible = (
            max(0.0, 1.0 - est_overlap)
            if top_obj.measurement_basis == "segmentation_mask"
            else None
        )
        if top_obj.is_depth_ambiguous:
            reasons.append(
                f"Object '{top_obj.raw_label}' encloses {est_overlap*100:.1f}% of the sign box "
                f"and is {top_obj.object_bbox[2]-top_obj.object_bbox[0]}x"
                f"{top_obj.object_bbox[3]-top_obj.object_bbox[1]} px—it may lie BEHIND the sign."
            )
            confidence = 0.40
        else:
            reasons.append(
                f"Object '{top_obj.raw_label}' ({top_obj.category}) overlaps "
                f"{est_overlap*100:.1f}% of sign box ({top_obj.measurement_basis}; "
                f"edges crossed: {', '.join(top_obj.boundary_edges_crossed) or 'interior'})."
            )
            confidence = min(0.80, 0.45 + 0.35 * top_obj.object_confidence)
    else:
        nearby_only = len(spatial_rels)
        if nearby_only > 0:
            reasons.append(
                f"{nearby_only} nearby object(s) detected with insufficient overlap; "
                "not classified as obstructions."
            )
        if veg_result.note:
            reasons.append(veg_result.note)
        if not reasons:
            reasons.append("No overlapping object or encroaching vegetation mask detected.")
        confidence = 0.75 if not is_small_sign else 0.45

    if has_obj_obs or has_veg_obs:
        if depth_ambiguous or is_small_sign:
            status = "uncertain"
            manual_status = "required"
            if is_small_sign:
                reasons.append(
                    f"Sign ROI area ({sign_area} px²) is below certainty threshold "
                    f"({cfg.min_sign_area_for_certainty_px} px²)."
                )
        elif (
            est_overlap >= cfg.substantial_overlap_threshold
            or (has_veg_obs and veg_result.foliage_overlap_ratio >= cfg.veg_substantial_overlap_ratio)
        ):
            status = "substantial_obstruction"
            manual_status = "required"
        else:
            status = "partial_obstruction"
            manual_status = "required"
    elif is_small_sign:
        status = "uncertain"
        category = "uncertain"
        manual_status = "required"
        reasons.append(
            f"Sign ROI area ({sign_area} px²) is too small to reliably rule out obstruction."
        )

    explanation = " ".join(reasons)
    ts_fmt = format_timestamp(timestamp_sec) if timestamp_sec is not None else "N/A"

    assessment = SignObstructionAssessment(
        inspection_id=inspection_id,
        detection_id=detection_id,
        track_id=track_id,
        class_id=class_id,
        class_name=class_name,
        frame_number=frame_number,
        timestamp_sec=timestamp_sec,
        timestamp_formatted=ts_fmt,
        sign_bbox=clipped_box,
        status=status,
        obstruction_category=category,
        estimated_overlap_ratio=est_overlap,
        estimated_visible_ratio=est_visible,
        measurement_basis=basis,
        confidence=confidence,
        manual_verification_status=manual_status,
        explanation=explanation,
        spatial_relations=spatial_rels,
        vegetation_result=veg_result,
    )

    if evidence_output_dir is not None:
        safe_det = detection_id.replace("/", "_").replace("\\", "_")
        ev_path = Path(evidence_output_dir) / f"{safe_det}_obstruction.png"
        saved = save_obstruction_evidence(
            image_bgr=bgr,
            assessment=assessment,
            output_path=ev_path,
            vegetation_mask=veg_mask if has_veg_obs else None,
        )
        assessment.evidence_image_path = str(saved)

    return assessment


def assess_detection_result_obstructions(
    image: Union[np.ndarray, Image.Image, str, Path],
    detection_result: DetectionResult,
    inspection_id: str = "image_obstruction",
    frame_number: Optional[int] = None,
    timestamp_sec: Optional[float] = None,
    extra_candidates: Sequence[CandidateObject] = (),
    auxiliary_detector: Optional[AuxiliaryObstructionDetector] = None,
    config: Optional[ObstructionConfig] = None,
    evidence_output_dir: Optional[Path] = None,
    app_settings: AppSettings = settings,
) -> List[SignObstructionAssessment]:
    """Assess obstructions for every sign in a Module 2 `DetectionResult`.

    Also checks sign-to-sign overlap between sibling detections automatically.
    """
    cfg = config or load_obstruction_config(app_settings=app_settings)
    bgr = coerce_to_bgr(image)

    aux_candidates = list(extra_candidates)
    if auxiliary_detector is not None and auxiliary_detector.is_loaded:
        aux_candidates.extend(auxiliary_detector.detect_candidates(bgr))

    results: List[SignObstructionAssessment] = []
    for idx, det in enumerate(detection_result.detections):
        sibling_signs = [
            CandidateObject(
                object_id=other.detection_id,
                raw_label=other.class_name,
                category="other_traffic_sign",
                confidence=other.confidence,
                bbox=other.bbox.as_xyxy(),
            )
            for j, other in enumerate(detection_result.detections)
            if j != idx
        ]
        results.append(
            assess_sign_obstruction(
                image=bgr,
                sign_bbox=det.bbox,
                class_name=det.class_name,
                class_id=det.class_id,
                candidate_objects=aux_candidates + sibling_signs,
                inspection_id=inspection_id,
                detection_id=det.detection_id,
                frame_number=frame_number,
                timestamp_sec=timestamp_sec,
                config=cfg,
                evidence_output_dir=evidence_output_dir,
            )
        )
    return results
