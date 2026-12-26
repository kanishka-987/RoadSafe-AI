"""Deterministic, explainable risk prioritisation engine & module adapters.

Separates deficiency severity from model confidence and never claims to predict
crash/accident probabilities. Priorities reflect inspection urgency only.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from config.settings import AppSettings, settings
from modules.distance_assessment.schemas import DistanceAssessmentResult
from modules.missing_sign.schemas import MissingSignFinding
from modules.obstruction.schemas import SignObstructionAssessment
from modules.risk_assessment.config_loader import load_risk_framework
from modules.risk_assessment.schemas import (
    PRIORITY_RANK,
    RiskAssessmentReport,
    RiskCandidateInput,
    RiskFinding,
    RiskFrameworkConfig,
)
from modules.visibility.schemas import SignVisibilityAssessment


def _severity_level(score: float) -> str:
    if score >= 80.0:
        return "Critical"
    if score >= 60.0:
        return "High"
    if score >= 38.0:
        return "Moderate"
    return "Low"


def score_risk_candidate(
    candidate: RiskCandidateInput,
    framework: RiskFrameworkConfig,
    inspection_id: str,
    conflict_notes: Optional[List[str]] = None,
) -> RiskFinding:
    """Deterministically compute severity, reliability, priority & explanation."""
    base_sev = framework.category_base_severity.get(
        candidate.deficiency_category,
        framework.category_base_severity.get("uncertain_finding", 30.0),
    )
    vis_bonus = framework.visibility_impact_bonus.get(candidate.visibility_impact, 0.0)
    haz_bonus = framework.hazard_context_bonus.get(candidate.hazard_context, 0.0)
    severity_score = max(0.0, min(100.0, base_sev + vis_bonus + haz_bonus))
    sev_label = _severity_level(severity_score)

    conf = max(0.0, min(1.0, float(candidate.confidence)))
    eq_mult = framework.evidence_quality_multiplier.get(candidate.evidence_quality, 0.7)
    unc = max(0.0, min(1.0, float(candidate.measurement_uncertainty)))
    evidence_reliability = max(0.0, min(1.0, conf * eq_mult * (1.0 - 0.5 * unc)))

    # Priority score keeps severity dominant (75% floor) + reliability adjustment (25%)
    priority_score = max(
        0.0,
        min(100.0, severity_score * (0.75 + 0.25 * evidence_reliability)),
    )

    has_no_evidence = len(candidate.evidence_refs) == 0
    if candidate.deficiency_category == "uncertain_finding" or evidence_reliability < framework.min_evidence_reliability or has_no_evidence:
        ai_priority = "Insufficient evidence"
    elif priority_score >= framework.threshold_critical:
        ai_priority = "Critical inspection priority"
    elif priority_score >= framework.threshold_high:
        ai_priority = "High inspection priority"
    elif priority_score >= framework.threshold_medium:
        ai_priority = "Medium inspection priority"
    else:
        ai_priority = "Low inspection priority"

    recommendation = framework.recommendations.get(
        candidate.deficiency_category,
        framework.recommendations.get(
            "uncertain_finding",
            "Conduct manual field verification before assigning corrective action.",
        ),
    )

    assumptions = list(candidate.assumptions) or [
        "Priority score represents maintenance triage urgency, not crash probability."
    ]
    uncertainties = list(candidate.uncertainties)
    if has_no_evidence:
        uncertainties.append("No supporting evidence reference attached.")
    if evidence_reliability < framework.min_evidence_reliability:
        uncertainties.append(
            f"Evidence reliability ({evidence_reliability:.2f}) is below threshold "
            f"({framework.min_evidence_reliability:.2f})."
        )
    if conflict_notes:
        uncertainties.extend(conflict_notes)

    explanation = (
        f"Deficiency '{candidate.deficiency_category}' identified by {candidate.source_module}: "
        f"{candidate.summary} "
        f"Severity={severity_score:.1f}/100 ({sev_label}; base={base_sev:.1f}, "
        f"visibility_bonus={vis_bonus:.1f}, hazard_bonus={haz_bonus:.1f}). "
        f"Confidence={conf:.2f} (kept separate from severity), "
        f"evidence_quality='{candidate.evidence_quality}', "
        f"uncertainty={unc:.2f} -> reliability={evidence_reliability:.2f}. "
        f"Deterministic priority score={priority_score:.1f}/100 -> '{ai_priority}'."
    )
    if conflict_notes:
        explanation += " Conflicting signals detected: " + "; ".join(conflict_notes) + "."

    return RiskFinding(
        finding_id=f"risk_{candidate.source_finding_id}",
        inspection_id=inspection_id,
        segment_id=candidate.segment_id,
        deficiency_category=candidate.deficiency_category,
        source_module=candidate.source_module,
        severity_score=severity_score,
        severity_level=sev_label,
        confidence=conf,
        evidence_quality=candidate.evidence_quality,
        evidence_reliability=evidence_reliability,
        evidence_refs=list(candidate.evidence_refs),
        priority_score=priority_score,
        ai_priority=ai_priority,
        effective_priority=ai_priority,
        priority_explanation=explanation,
        recommendation=recommendation,
        assumptions=assumptions,
        uncertainties=uncertainties,
        conflict_notes=list(conflict_notes or []),
    )


def _detect_conflicts(candidates: Sequence[RiskCandidateInput]) -> Dict[str, List[str]]:
    """Flag conflicting findings referencing the same sign/track subject."""
    by_subject: Dict[str, List[RiskCandidateInput]] = defaultdict(list)
    for cand in candidates:
        if cand.subject_key:
            by_subject[cand.subject_key].append(cand)

    notes: Dict[str, List[str]] = defaultdict(list)
    for subj, group in by_subject.items():
        if len(group) < 2:
            continue
        modules = {g.source_module for g in group}
        cats = {g.deficiency_category for g in group}
        if len(modules) >= 2 and len(cats) >= 2:
            msg = (
                f"Multiple modules ({', '.join(sorted(modules))}) reported "
                f"different conditions ({', '.join(sorted(cats))}) for '{subj}'."
            )
            for g in group:
                notes[g.source_finding_id].append(msg)
    return notes


def assess_inspection_risks(
    candidates: Sequence[RiskCandidateInput],
    inspection_id: str = "risk_assessment",
    framework: Optional[RiskFrameworkConfig] = None,
    output_dir: Optional[Path] = None,
    app_settings: AppSettings = settings,
) -> RiskAssessmentReport:
    """Score, detect cross-module conflicts, sort deterministically & export report."""
    cfg = framework or load_risk_framework(app_settings=app_settings)
    conflicts = _detect_conflicts(candidates)

    findings = [
        score_risk_candidate(
            candidate=cand,
            framework=cfg,
            inspection_id=inspection_id,
            conflict_notes=conflicts.get(cand.source_finding_id),
        )
        for cand in candidates
    ]

    # Deterministic ordering: priority rank desc, score desc, finding_id asc
    findings.sort(
        key=lambda f: (
            -PRIORITY_RANK.get(f.effective_priority, 0),
            -round(f.priority_score, 4),
            f.finding_id,
        )
    )

    warnings: List[str] = []
    if any(f.effective_priority == "Insufficient evidence" for f in findings):
        warnings.append(
            "One or more findings lack sufficient evidence reliability for automated triage priority."
        )
    if conflicts:
        warnings.append(
            "Conflicting assessments were detected on shared sign/track IDs and annotated for manual review."
        )

    report = RiskAssessmentReport(
        inspection_id=inspection_id,
        framework_version=cfg.framework_version,
        findings=findings,
        warnings=warnings,
    )
    if output_dir is not None:
        out = Path(output_dir)
        report.export_json(out / "risk_assessment_report.json")
        report.export_csv(out / "risk_assessment_report.csv")
    return report


# ---------------------------------------------------------------------------
# Non-destructive adapters from Modules 4, 5, 6, and 7
# ---------------------------------------------------------------------------


def from_visibility_assessment(
    assessment: SignVisibilityAssessment,
    segment_id: str = "UNSPECIFIED",
    hazard_context: str = "high",
) -> Optional[RiskCandidateInput]:
    """Convert a Module 4 assessment with concerns into a `RiskCandidateInput`."""
    if not assessment.visibility_concerns:
        return None
    cond = assessment.condition_observation
    if cond.possible_surface_anomaly:
        cat = "sign_damage_anomaly"
        vis_impact = "moderate"
    elif cond.possible_fading:
        cat = "fading_deterioration"
        vis_impact = "moderate"
    else:
        cat = "poor_visibility"
        vis_impact = "low"

    refs = tuple(r for r in (assessment.crop_path, assessment.source_image_path) if r) or (
        f"detection:{assessment.detection_id}",
    )
    return RiskCandidateInput(
        source_finding_id=f"vis_{assessment.detection_id}",
        segment_id=segment_id,
        deficiency_category=cat,
        source_module="Module 4 (Visibility & Condition)",
        summary=assessment.assessment_explanation,
        confidence=0.65 if not cond.model_prediction_used else 0.80,
        evidence_quality=assessment.evidence_strength,
        visibility_impact=vis_impact,
        hazard_context=hazard_context,
        measurement_uncertainty=0.25 if not cond.model_prediction_used else 0.1,
        evidence_refs=refs,
        assumptions=("Based on explainable CV heuristics (no trained damage classifier).",),
        subject_key=assessment.track_id or assessment.detection_id,
    )


def from_obstruction_assessment(
    assessment: SignObstructionAssessment,
    segment_id: str = "UNSPECIFIED",
    hazard_context: str = "high",
) -> Optional[RiskCandidateInput]:
    """Convert a Module 5 assessment into a `RiskCandidateInput`."""
    if assessment.status == "no_obstruction_detected":
        return None
    if assessment.status == "substantial_obstruction":
        cat = "substantial_obstruction"
        vis_impact = "high"
    elif assessment.status == "partial_obstruction":
        cat = "partial_obstruction"
        vis_impact = "moderate"
    else:
        cat = "uncertain_finding"
        vis_impact = "low"

    refs = (assessment.evidence_image_path,) if assessment.evidence_image_path else (
        f"detection:{assessment.detection_id}",
    )
    return RiskCandidateInput(
        source_finding_id=f"obs_{assessment.detection_id}",
        segment_id=segment_id,
        deficiency_category=cat,
        source_module="Module 5 (Obstruction Detection)",
        summary=assessment.explanation,
        confidence=assessment.confidence,
        evidence_quality="moderate" if assessment.measurement_basis != "none" else "limited",
        visibility_impact=vis_impact,
        hazard_context=hazard_context,
        measurement_uncertainty=0.30 if assessment.measurement_basis == "bounding_box_approximation" else 0.15,
        evidence_refs=refs,
        assumptions=("Bounding-box overlaps are 2D approximations, not true 3D occlusion.",),
        subject_key=assessment.track_id or assessment.detection_id,
    )


def from_missing_sign_finding(
    finding: MissingSignFinding,
) -> Optional[RiskCandidateInput]:
    """Convert a Module 6 finding into a `RiskCandidateInput`."""
    if finding.observed_status == "observed":
        return None
    if finding.observed_status == "potentially_missing":
        cat = "temporary_sign_missing" if finding.expected_sign_type == "temporary" else "missing_sign"
        conf = 0.80 if finding.inventory_freshness_status == "fresh" else 0.45
        vis_impact = "high"
    else:
        cat = "uncertain_finding"
        conf = 0.40
        vis_impact = "low"

    refs = tuple(
        [f"segment:{finding.segment_id}", f"inventory:{finding.inventory_source}"]
        + [f"frame:{fn}" for fn in finding.evidence_frame_refs]
    )
    return RiskCandidateInput(
        source_finding_id=f"ms_{finding.finding_id}",
        segment_id=finding.segment_id,
        deficiency_category=cat,
        source_module="Module 6 (Missing Sign Intelligence)",
        summary=finding.reason,
        confidence=conf,
        evidence_quality=finding.evidence_strength,
        visibility_impact=vis_impact,
        hazard_context="critical" if finding.expected_sign_type == "warning" else "high",
        measurement_uncertainty=0.20 if finding.observed_status == "potentially_missing" else 0.60,
        evidence_refs=refs,
        assumptions=("Subject to detector recall across sampled video frames.",),
        inspector_verified=finding.verification_status,
        subject_key=f"{finding.segment_id}:{finding.expected_sign}",
    )


def from_distance_assessment(
    assessment: DistanceAssessmentResult,
    segment_id: str = "UNSPECIFIED",
    hazard_context: str = "high",
) -> Optional[RiskCandidateInput]:
    """Convert a Module 7 distance assessment into a `RiskCandidateInput`."""
    if assessment.adequacy_assessment == "Adequate under configured reference":
        return None
    if assessment.adequacy_assessment == "Potentially inadequate":
        cat = "inadequate_warning_distance"
        vis_impact = "moderate"
        unc = 0.15
        conf = 0.85 if assessment.measurement.calibration_status in ("validated", "simulation_exact") else 0.60
        eq = "strong" if assessment.measurement.calibration_status in ("validated", "simulation_exact") else "moderate"
    else:
        cat = "uncertain_finding"
        vis_impact = "low"
        unc = 0.55
        conf = 0.45
        eq = "limited"

    refs = tuple(assessment.evidence_refs) or (f"sign:{assessment.sign_id}",)
    return RiskCandidateInput(
        source_finding_id=f"dist_{assessment.sign_id}_{assessment.hazard_id or 'none'}",
        segment_id=segment_id,
        deficiency_category=cat,
        source_module="Module 7 (Warning Distance Assessment)",
        summary=assessment.explanation,
        confidence=conf,
        evidence_quality=eq,
        visibility_impact=vis_impact,
        hazard_context=hazard_context,
        measurement_uncertainty=unc,
        evidence_refs=refs,
        assumptions=(f"Reference: {assessment.reference_requirement}",),
        subject_key=assessment.sign_id,
    )
