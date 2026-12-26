"""Temporal obstruction validation across Module 3 tracked sign frames."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

from config.settings import AppSettings, settings
from modules.obstruction.analyzer import assess_sign_obstruction
from modules.obstruction.config_loader import load_obstruction_config
from modules.obstruction.detector_adapter import AuxiliaryObstructionDetector
from modules.obstruction.schemas import (
    CandidateObject,
    ObstructionConfig,
    ObstructionError,
    SignObstructionAssessment,
    TemporalObstructionSummary,
    export_obstruction_report_csv,
    export_obstruction_report_json,
)
from modules.video_processing.schemas import VideoInspectionResult
from modules.visibility.roi import coerce_to_bgr


_OBSTRUCTED_STATUSES = ("partial_obstruction", "substantial_obstruction")


def validate_temporal_obstructions(
    assessments: List[SignObstructionAssessment],
    config: Optional[ObstructionConfig] = None,
) -> List[TemporalObstructionSummary]:
    """Deduplicate per-frame obstruction results into one summary per `track_id`."""
    cfg = config or load_obstruction_config()
    grouped: Dict[str, List[SignObstructionAssessment]] = {}
    for item in assessments:
        if item.track_id:
            grouped.setdefault(item.track_id, []).append(item)

    summaries: List[TemporalObstructionSummary] = []
    for track_id, obs_list in sorted(grouped.items()):
        total = len(obs_list)
        obstructed = [o for o in obs_list if o.status in _OBSTRUCTED_STATUSES]
        uncertain = [o for o in obs_list if o.status == "uncertain"]
        obs_count = len(obstructed)
        unc_count = len(uncertain)

        cat_counter: Counter = Counter(
            o.obstruction_category for o in obstructed if o.obstruction_category != "none"
        )
        dominant_cat = cat_counter.most_common(1)[0][0] if cat_counter else "none"
        max_overlap = max((o.estimated_overlap_ratio for o in obs_list), default=0.0)
        avg_overlap = sum(o.estimated_overlap_ratio for o in obs_list) / float(max(1, total))

        # Representative evidence frame: highest-overlap observation (or highest confidence).
        rep = max(obs_list, key=lambda o: (o.estimated_overlap_ratio, o.confidence))

        if obs_count == 0 and unc_count > 0:
            t_status = "uncertain_obstruction"
            manual = "required"
            explanation = (
                f"Track '{track_id}' ({rep.class_name}) produced {unc_count} uncertain "
                f"observation(s) across {total} frame(s); manual review required."
            )
        elif obs_count == 0:
            t_status = "no_obstruction_detected"
            manual = "not_required"
            explanation = (
                f"No obstruction detected across {total} frame(s) of track '{track_id}'."
            )
        elif total == 1:
            t_status = "uncertain_obstruction"
            manual = "required"
            explanation = (
                f"Obstruction ({dominant_cat}) observed in a single frame of track '{track_id}'; "
                "cannot confirm persistence without additional frames."
            )
        elif obs_count == 1 and total >= 2:
            t_status = "one_frame_anomaly"
            manual = "required"
            explanation = (
                f"Obstruction ({dominant_cat}) appeared in only 1 of {total} frames "
                f"for track '{track_id}' (likely transient object or detection anomaly)."
            )
        elif (
            obs_count >= cfg.min_observations_for_persistence
            and (obs_count / float(total)) >= cfg.persistence_ratio
        ):
            t_status = "persistent_obstruction"
            manual = "required"
            explanation = (
                f"Persistent obstruction ({dominant_cat}) observed in {obs_count}/{total} "
                f"frames (max overlap {max_overlap*100:.1f}%) for track '{track_id}'."
            )
        else:
            t_status = "temporary_obstruction"
            manual = "required"
            explanation = (
                f"Temporary obstruction ({dominant_cat}) observed in {obs_count}/{total} "
                f"frames for track '{track_id}' (below persistence threshold)."
            )

        summaries.append(
            TemporalObstructionSummary(
                inspection_id=rep.inspection_id,
                track_id=track_id,
                class_name=rep.class_name,
                observation_count=total,
                obstructed_frame_count=obs_count,
                uncertain_frame_count=unc_count,
                temporal_status=t_status,
                dominant_category=dominant_cat,
                max_overlap_ratio=max_overlap,
                avg_overlap_ratio=avg_overlap,
                representative_frame_number=rep.frame_number,
                representative_evidence_path=rep.evidence_image_path,
                manual_verification_status=manual,
                explanation=explanation,
            )
        )

    return summaries


def assess_video_obstructions(
    video_result: VideoInspectionResult,
    auxiliary_detector: Optional[AuxiliaryObstructionDetector] = None,
    config: Optional[ObstructionConfig] = None,
    output_dir: Optional[Path] = None,
    save_evidence: bool = True,
    app_settings: AppSettings = settings,
) -> Dict[str, object]:
    """Run Module 5 obstruction detection across a Module 3 video inspection."""
    cfg = config or load_obstruction_config(app_settings=app_settings)
    base_out = Path(
        output_dir or (app_settings.obstruction_outputs_dir / video_result.inspection_id)
    )
    ev_dir = (base_out / "evidence") if save_evidence else None

    assessments: List[SignObstructionAssessment] = []
    skipped = 0

    for record in video_result.frames:
        raw_path = record.frame_info.saved_raw_path
        if not raw_path or not Path(raw_path).is_file() or not record.detections:
            continue

        frame_bgr = coerce_to_bgr(Path(raw_path))
        aux_cands: List[CandidateObject] = []
        if auxiliary_detector is not None and auxiliary_detector.is_loaded:
            aux_cands = auxiliary_detector.detect_candidates(frame_bgr)

        for idx, det in enumerate(record.detections):
            bbox_d = det.get("bbox", {})
            if not {"x1", "y1", "x2", "y2"}.issubset(bbox_d.keys()):
                skipped += 1
                continue
            sign_box = (int(bbox_d["x1"]), int(bbox_d["y1"]), int(bbox_d["x2"]), int(bbox_d["y2"]))

            sibling_signs: List[CandidateObject] = []
            for j, other in enumerate(record.detections):
                if j == idx:
                    continue
                ob = other.get("bbox", {})
                if {"x1", "y1", "x2", "y2"}.issubset(ob.keys()):
                    sibling_signs.append(
                        CandidateObject(
                            object_id=str(other.get("detection_id", f"sib_{j}")),
                            raw_label=str(other.get("class_name", "sign")),
                            category="other_traffic_sign",
                            confidence=float(other.get("confidence", 0.5)),
                            bbox=(int(ob["x1"]), int(ob["y1"]), int(ob["x2"]), int(ob["y2"])),
                        )
                    )

            try:
                assessments.append(
                    assess_sign_obstruction(
                        image=frame_bgr,
                        sign_bbox=sign_box,
                        class_name=str(det.get("class_name", "Traffic Sign")),
                        class_id=int(det.get("class_id", -1)),
                        candidate_objects=aux_cands + sibling_signs,
                        inspection_id=video_result.inspection_id,
                        detection_id=str(det.get("detection_id", f"f{record.frame_info.frame_index}_{idx}")),
                        track_id=det.get("track_id"),
                        frame_number=record.frame_info.frame_index,
                        timestamp_sec=record.frame_info.timestamp_sec,
                        config=cfg,
                        evidence_output_dir=ev_dir,
                    )
                )
            except ObstructionError:
                skipped += 1

    temporal = validate_temporal_obstructions(assessments, config=cfg)
    json_path = export_obstruction_report_json(
        assessments=assessments,
        temporal_summaries=temporal,
        output_path=base_out / "obstruction_assessment.json",
        inspection_id=video_result.inspection_id,
    )
    csv_path = export_obstruction_report_csv(
        assessments=assessments,
        output_path=base_out / "obstruction_assessments.csv",
    )

    return {
        "inspection_id": video_result.inspection_id,
        "output_dir": str(base_out),
        "json_report_path": str(json_path),
        "csv_report_path": str(csv_path),
        "assessments": assessments,
        "temporal_summaries": temporal,
        "skipped_invalid": skipped,
    }
