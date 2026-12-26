"""Multi-frame temporal visibility aggregation for Module 3 video inspections.

Compares repeated observations of the same tracked sign to separate transient
frame artifacts (e.g., single-frame motion blur) from persistent visual-quality
concerns, and selects the best-quality observation for inspector review.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from config.settings import AppSettings, settings
from modules.video_processing.schemas import VideoInspectionResult
from modules.visibility.analyzer import assess_sign_crop
from modules.visibility.config_loader import load_visibility_thresholds
from modules.visibility.schemas import (
    InvalidROIError,
    SignVisibilityAssessment,
    TemporalTrackAssessment,
    VisibilityThresholds,
    export_visibility_report_csv,
    export_visibility_report_json,
)


def _observation_quality_rank(obs: SignVisibilityAssessment) -> Tuple[int, float, float, float]:
    """Rank observations so the sharpest, cleanest, largest ROI comes first."""
    q = obs.measured_quality
    e = obs.environmental_visibility
    exposure_penalty = 0 if (e.low_light_detected or e.glare_or_overexposure) else 1
    return (
        exposure_penalty,
        float(min(q.pixel_area, 16000)),
        float(q.laplacian_variance),
        float(q.rms_contrast),
    )


def assess_temporal_visibility(
    assessments: List[SignVisibilityAssessment],
    thresholds: Optional[VisibilityThresholds] = None,
) -> List[TemporalTrackAssessment]:
    """Aggregate per-frame sign assessments by `track_id`."""
    cfg = thresholds or load_visibility_thresholds()
    grouped: Dict[str, List[SignVisibilityAssessment]] = {}
    for item in assessments:
        if item.track_id:
            grouped.setdefault(item.track_id, []).append(item)

    summaries: List[TemporalTrackAssessment] = []
    for track_id, obs_list in sorted(grouped.items()):
        obs_count = len(obs_list)
        best = max(obs_list, key=_observation_quality_rank)

        concern_counts: Counter = Counter()
        for obs in obs_list:
            for concern in set(obs.visibility_concerns):
                concern_counts[concern] += 1

        persistent: List[str] = []
        transient: List[str] = []
        for concern, freq in sorted(concern_counts.items()):
            ratio = freq / float(obs_count)
            if (
                obs_count >= cfg.min_observations_for_persistence
                and ratio >= cfg.persistence_ratio
            ):
                persistent.append(concern)
            else:
                transient.append(concern)

        if persistent:
            summary_label = f"Persistent concern: {persistent[0]}"
            explanation = (
                f"Across {obs_count} observation(s) of track '{track_id}' ({best.class_name}), "
                f"the following issue(s) persisted: {', '.join(persistent)}. "
                f"Best-quality frame: {best.frame_number} ({best.timestamp_formatted})."
            )
        elif transient:
            summary_label = "Transient concern only (verify best frame)"
            explanation = (
                f"Across {obs_count} observation(s) of track '{track_id}' ({best.class_name}), "
                f"issue(s) appeared transiently ({', '.join(transient)}) and did not persist. "
                f"Best-quality observation (frame {best.frame_number}, {best.timestamp_formatted}) "
                f"shows '{best.condition_observation.condition_label}'."
            )
        else:
            summary_label = "No basic quality concern detected"
            explanation = (
                f"Across {obs_count} observation(s) of track '{track_id}' ({best.class_name}), "
                "no basic visibility or condition concern was triggered. "
                f"Best-quality frame: {best.frame_number} ({best.timestamp_formatted})."
            )

        summaries.append(
            TemporalTrackAssessment(
                inspection_id=best.inspection_id,
                track_id=track_id,
                class_name=best.class_name,
                observation_count=obs_count,
                best_frame_number=best.frame_number,
                best_detection_id=best.detection_id,
                best_observation=best,
                persistent_concerns=persistent,
                transient_concerns=transient,
                summary_label=summary_label,
                explanation=explanation,
            )
        )

    return summaries


def assess_video_inspection(
    video_result: VideoInspectionResult,
    thresholds: Optional[VisibilityThresholds] = None,
    output_dir: Optional[Path] = None,
    save_crops: bool = True,
    app_settings: AppSettings = settings,
) -> Dict[str, object]:
    """Run Module 4 visibility & condition analysis over a Module 3 video result."""
    cfg = thresholds or load_visibility_thresholds(app_settings=app_settings)
    base_out = Path(output_dir or (app_settings.visibility_outputs_dir / video_result.inspection_id))
    crops_dir = (base_out / "crops") if save_crops else None

    assessments: List[SignVisibilityAssessment] = []
    skipped_invalid = 0

    for record in video_result.frames:
        frame_info = record.frame_info
        raw_path = frame_info.saved_raw_path
        if not raw_path or not Path(raw_path).is_file():
            continue

        for det in record.detections:
            bbox_dict = det.get("bbox", {})
            if not {"x1", "y1", "x2", "y2"}.issubset(bbox_dict.keys()):
                skipped_invalid += 1
                continue
            bbox_tuple = (
                int(bbox_dict["x1"]),
                int(bbox_dict["y1"]),
                int(bbox_dict["x2"]),
                int(bbox_dict["y2"]),
            )
            try:
                assessment = assess_sign_crop(
                    image=Path(raw_path),
                    bbox=bbox_tuple,
                    class_name=str(det.get("class_name", "Traffic Sign")),
                    class_id=int(det.get("class_id", -1)),
                    inspection_id=video_result.inspection_id,
                    detection_id=str(det.get("detection_id", f"f{frame_info.frame_index}")),
                    track_id=det.get("track_id"),
                    frame_number=frame_info.frame_index,
                    timestamp_sec=frame_info.timestamp_sec,
                    thresholds=cfg,
                    save_crops_dir=crops_dir,
                    source_image_path=raw_path,
                )
                assessments.append(assessment)
            except InvalidROIError:
                skipped_invalid += 1

    temporal = assess_temporal_visibility(assessments, thresholds=cfg)
    json_path = export_visibility_report_json(
        assessments=assessments,
        temporal_summaries=temporal,
        output_path=base_out / "visibility_assessment.json",
        inspection_id=video_result.inspection_id,
    )
    csv_path = export_visibility_report_csv(
        assessments=assessments,
        output_path=base_out / "visibility_assessments.csv",
    )

    return {
        "inspection_id": video_result.inspection_id,
        "output_dir": str(base_out),
        "json_report_path": str(json_path),
        "csv_report_path": str(csv_path),
        "assessments": assessments,
        "temporal_summaries": temporal,
        "skipped_invalid_rois": skipped_invalid,
    }
