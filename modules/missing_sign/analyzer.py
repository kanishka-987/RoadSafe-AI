"""Multi-frame missing-sign comparison engine with false-alert safeguards."""

from __future__ import annotations

import uuid
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from config.settings import AppSettings, settings
from modules.missing_sign.inventory import check_inventory_freshness
from modules.missing_sign.rule_engine import (
    build_expected_sign_requirements,
    load_missing_sign_rules,
)
from modules.missing_sign.schemas import (
    CoverageSummary,
    InspectorContext,
    MissingSignFinding,
    MissingSignReport,
    MissingSignRulesConfig,
    ObservedSignEvidence,
    RoadSegment,
    normalize_sign_code,
)
from modules.video_processing.schemas import VideoInspectionResult


def extract_observations_from_video_result(
    video_result: VideoInspectionResult,
    obstructed_track_ids: Optional[Set[str]] = None,
    poor_visibility_track_ids: Optional[Set[str]] = None,
) -> Tuple[List[ObservedSignEvidence], CoverageSummary]:
    """Convert a Module 3 `VideoInspectionResult` into normalized sign evidence."""
    obs_tracks = obstructed_track_ids or set()
    vis_tracks = poor_visibility_track_ids or set()

    observations: List[ObservedSignEvidence] = []
    poor_frames = 0
    good_frames = 0

    for record in video_result.frames:
        f_info = record.frame_info
        if f_info.quality.quality_status == "good":
            good_frames += 1
        else:
            poor_frames += 1

        for det in record.detections:
            raw_name = str(det.get("raw_model_class") or det.get("class_name") or "")
            trk = det.get("track_id")
            observations.append(
                ObservedSignEvidence(
                    sign_code=normalize_sign_code(raw_name),
                    class_name=str(det.get("class_name", raw_name)),
                    confidence=float(det.get("confidence", 0.0)),
                    frame_number=f_info.frame_index,
                    timestamp_sec=f_info.timestamp_sec,
                    detection_id=str(det.get("detection_id", "")),
                    track_id=trk,
                    is_obstructed=(trk in obs_tracks) if trk else False,
                    has_poor_visibility=(trk in vis_tracks) if trk else False,
                )
            )

    coverage = CoverageSummary(
        total_frames_sampled=video_result.frames_extracted,
        good_quality_frames=good_frames,
        poor_visibility_frames=poor_frames,
        video_coverage_complete=video_result.status != "failed",
        detector_available=video_result.model_available,
        video_duration_sec=video_result.video_metadata.duration_seconds,
    )
    return observations, coverage


def assess_missing_signs(
    segment: RoadSegment,
    observations: Sequence[ObservedSignEvidence],
    coverage: CoverageSummary,
    inspection_id: str = "missing_sign_audit",
    inspector_context: Optional[InspectorContext] = None,
    rules: Optional[MissingSignRulesConfig] = None,
    reference_date: Optional[date] = None,
    output_dir: Optional[Path] = None,
    app_settings: AppSettings = settings,
) -> MissingSignReport:
    """Compare expected segment signage against deduplicated multi-frame observations."""
    cfg = rules or load_missing_sign_rules(app_settings=app_settings)
    freshness_status, freshness_msg = check_inventory_freshness(
        segment, max_age_days=cfg.max_inventory_age_days, reference_date=reference_date
    )

    requirements = build_expected_sign_requirements(
        segment=segment, rules=cfg, inspector_context=inspector_context
    )

    # Group normalized observations by sign code (checking both code & class_name)
    obs_by_code: Dict[str, List[ObservedSignEvidence]] = {}
    for obs in observations:
        keys = {normalize_sign_code(obs.sign_code), normalize_sign_code(obs.class_name)}
        for k in keys:
            if k:
                obs_by_code.setdefault(k, []).append(obs)

    expected_codes = {req.sign_code for req in requirements}
    unlisted_codes = sorted(
        {
            normalize_sign_code(o.sign_code)
            for o in observations
            if normalize_sign_code(o.sign_code) not in expected_codes
            and normalize_sign_code(o.class_name) not in expected_codes
            and o.confidence >= cfg.min_confidence_for_observed
        }
    )

    # Evaluate coverage adequacy upfront
    poor_ratio = (
        coverage.poor_visibility_frames / float(coverage.total_frames_sampled)
        if coverage.total_frames_sampled > 0
        else 1.0
    )
    single_frame_only = (
        coverage.total_frames_sampled <= 1 and not cfg.allow_single_frame_missing_claim
    )
    insufficient_frames = coverage.total_frames_sampled < cfg.min_frames_for_coverage
    high_poor_visibility = poor_ratio > cfg.max_poor_visibility_ratio

    warnings: List[str] = []
    if freshness_status != "fresh":
        warnings.append(freshness_msg)
    if not coverage.detector_available:
        warnings.append("Traffic-sign detector was unavailable during this inspection.")
    if not coverage.video_coverage_complete:
        warnings.append("Video coverage is marked incomplete for this road segment.")
    if high_poor_visibility and coverage.total_frames_sampled > 0:
        warnings.append(
            f"Poor frame quality affects {poor_ratio*100:.0f}% of sampled frames."
        )

    findings: List[MissingSignFinding] = []
    for req in requirements:
        matched = obs_by_code.get(req.sign_code, [])
        # Deduplicate repeated frames/tracks cleanly
        frame_refs = sorted({m.frame_number for m in matched if m.frame_number is not None})
        det_refs = sorted({m.detection_id for m in matched if m.detection_id})
        track_refs = sorted({m.track_id for m in matched if m.track_id})
        max_conf = max((m.confidence for m in matched), default=None)
        any_obstructed = any(m.is_obstructed for m in matched)
        any_poor_vis = any(m.has_poor_visibility for m in matched)

        strong_matches = [m for m in matched if m.confidence >= cfg.min_confidence_for_observed]
        finding_id = f"msf_{uuid.uuid4().hex[:8]}"

        if strong_matches:
            obs_status = "observed"
            strength = "strong" if len(frame_refs) >= 2 or len(track_refs) >= 1 else "moderate"
            extra = ""
            if any_obstructed:
                extra = " (Note: obstruction was also flagged on this sign.)"
            elif any_poor_vis:
                extra = " (Note: poor visibility was also flagged on this sign.)"
            reason = (
                f"Expected sign '{req.sign_code}' observed in {len(frame_refs) or 1} frame(s) "
                f"(max confidence {max_conf:.2f}).{extra}"
            )
        elif matched and not strong_matches:
            obs_status = "requires_inspector_verification"
            strength = "limited"
            reason = (
                f"Expected sign '{req.sign_code}' appeared only below confidence threshold "
                f"({max_conf:.2f} < {cfg.min_confidence_for_observed:.2f}). "
                "May be a missed/low-confidence detection—inspector verification required."
            )
        elif not coverage.detector_available:
            obs_status = "uncertain_insufficient_footage"
            strength = "limited"
            reason = (
                f"Detector was unavailable; cannot assess whether '{req.sign_code}' is absent."
            )
        elif (
            not coverage.video_coverage_complete
            or single_frame_only
            or insufficient_frames
            or high_poor_visibility
        ):
            obs_status = "uncertain_insufficient_footage"
            strength = "limited"
            parts: List[str] = []
            if not coverage.video_coverage_complete:
                parts.append("incomplete segment coverage")
            if single_frame_only:
                parts.append("single-frame input only")
            elif insufficient_frames:
                parts.append(
                    f"only {coverage.total_frames_sampled}/{cfg.min_frames_for_coverage} sampled frames"
                )
            if high_poor_visibility:
                parts.append(f"{poor_ratio*100:.0f}% poor-quality frames")
            reason = (
                f"Expected sign '{req.sign_code}' was not observed, but cannot be flagged "
                f"as missing due to: {', '.join(parts)}."
            )
        elif freshness_status in ("sample_data", "outdated", "unknown"):
            obs_status = "requires_inspector_verification"
            strength = "limited"
            reason = (
                f"'{req.sign_code}' was not observed across {coverage.total_frames_sampled} "
                f"sampled frames, but inventory status is '{freshness_status}'. "
                f"{freshness_msg} Confirm inventory accuracy before flagging as missing."
            )
        elif req.requirement_basis == "context_advisory":
            obs_status = "requires_inspector_verification"
            strength = "moderate"
            reason = (
                f"'{req.sign_code}' was not observed across {coverage.total_frames_sampled} "
                "sampled frames. Requirement comes from an advisory context rule (not a "
                f"verified inventory item). {req.rationale}"
            )
        else:
            obs_status = "potentially_missing"
            strength = "strong" if coverage.good_quality_frames >= cfg.min_frames_for_coverage else "moderate"
            reason = (
                f"Verified inventory sign '{req.sign_code}' was not observed across "
                f"{coverage.total_frames_sampled} sampled frames "
                f"({coverage.good_quality_frames} good-quality frames). "
                "Flagged as potentially missing—requires field confirmation (detector may miss occluded/damaged signs)."
            )

        findings.append(
            MissingSignFinding(
                finding_id=finding_id,
                inspection_id=inspection_id,
                segment_id=segment.segment_id,
                expected_sign=req.sign_code,
                expected_sign_type=req.sign_type,
                requirement_basis=req.requirement_basis,
                observed_status=obs_status,
                evidence_frame_refs=frame_refs,
                detection_refs=det_refs,
                track_refs=track_refs,
                max_detection_confidence=max_conf,
                inventory_source=segment.inventory_source,
                inventory_freshness_status=freshness_status,
                evidence_strength=strength,
                reason=reason,
            )
        )

    report = MissingSignReport(
        inspection_id=inspection_id,
        segment=segment,
        coverage=coverage,
        findings=findings,
        observed_unlisted_signs=unlisted_codes,
        inventory_freshness_status=freshness_status,
        warnings=warnings,
    )

    if output_dir is not None:
        out_path = Path(output_dir)
        report.export_json(out_path / "missing_sign_report.json")
        report.export_csv(out_path / "missing_sign_report.csv")

    return report
