"""Deterministic tests for Module 8 risk prioritisation and audit history."""

from __future__ import annotations

from pathlib import Path

import pytest

from modules.risk_assessment import (
    RiskCandidateInput,
    apply_inspector_feedback,
    assess_inspection_risks,
    load_risk_audit_history,
    load_risk_framework,
    score_risk_candidate,
)


def _cand(
    fid: str,
    cat: str,
    module: str = "Module 5",
    conf: float = 0.85,
    eq: str = "strong",
    vis: str = "moderate",
    haz: str = "high",
    unc: float = 0.1,
    refs: tuple[str, ...] = ("frame:0",),
    subject: str | None = None,
) -> RiskCandidateInput:
    return RiskCandidateInput(
        source_finding_id=fid,
        segment_id="SEG-01",
        deficiency_category=cat,
        source_module=module,
        summary=f"Test case {fid}",
        confidence=conf,
        evidence_quality=eq,
        visibility_impact=vis,
        hazard_context=haz,
        measurement_uncertainty=unc,
        evidence_refs=refs,
        subject_key=subject,
    )


def test_deterministic_scoring_and_severity_confidence_separation() -> None:
    fw = load_risk_framework()

    # High-confidence minor visibility issue must NOT become Critical!
    minor_high_conf = _cand("f_minor", "poor_visibility", module="Module 4", conf=0.99, eq="strong", vis="none", haz="standard", unc=0.0)
    res_minor = score_risk_candidate(minor_high_conf, fw, "insp_1")
    assert res_minor.ai_priority in ("Medium inspection priority", "Low inspection priority")
    assert res_minor.severity_score == pytest.approx(42.0)

    # Identical inputs yield identical priority score deterministically
    res_minor_2 = score_risk_candidate(minor_high_conf, fw, "insp_1")
    assert res_minor.priority_score == pytest.approx(res_minor_2.priority_score)
    assert res_minor.ai_priority == res_minor_2.ai_priority


def test_all_core_deficiency_categories_conflicts_and_insufficient_evidence(tmp_path: Path) -> None:
    fw = load_risk_framework()
    candidates = [
        _cand("c_missing", "missing_sign", "Module 6", conf=0.90, vis="high", haz="critical"),
        _cand("c_obs_sub", "substantial_obstruction", "Module 5", conf=0.80, vis="high", haz="high", subject="trk_1"),
        _cand("c_vis", "poor_visibility", "Module 4", conf=0.70, vis="moderate", haz="high", subject="trk_1"),  # conflict!
        _cand("c_dmg", "sign_damage_anomaly", "Module 4", conf=0.75, vis="moderate", haz="high"),
        _cand("c_dist", "inadequate_warning_distance", "Module 7", conf=0.85, vis="moderate", haz="high"),
        _cand("c_dist_std", "inadequate_warning_distance", "Module 7", conf=0.85, vis="none", haz="standard"),
        _cand("c_low_conf", "partial_obstruction", "Module 5", conf=0.20, eq="limited", unc=0.6),
        _cand("c_no_ev", "missing_sign", "Module 6", conf=0.95, refs=()),
        _cand("c_unc", "uncertain_finding", "Module 7", conf=0.50, eq="limited", unc=0.7),
    ]

    report = assess_inspection_risks(
        candidates, inspection_id="insp_all", framework=fw, output_dir=tmp_path / "risk_out"
    )
    by_id = {f.finding_id: f for f in report.findings}

    assert by_id["risk_c_missing"].ai_priority == "Critical inspection priority"
    assert by_id["risk_c_obs_sub"].ai_priority in ("Critical inspection priority", "High inspection priority")
    # Exact deterministic math: 72+10+8 = 90, rel=0.85*1.0*0.95=0.8075 -> score=85.67 (Critical)
    assert by_id["risk_c_dist"].priority_score == pytest.approx(85.67, abs=0.1)
    assert by_id["risk_c_dist"].ai_priority == "Critical inspection priority"
    # Without visibility/hazard bonus: 72 * 0.9519 = 68.54 (High)
    assert by_id["risk_c_dist_std"].ai_priority == "High inspection priority"
    assert by_id["risk_c_dmg"].ai_priority in ("High inspection priority", "Medium inspection priority")

    # Insufficient evidence guards
    assert by_id["risk_c_low_conf"].ai_priority == "Insufficient evidence"
    assert by_id["risk_c_no_ev"].ai_priority == "Insufficient evidence"
    assert by_id["risk_c_unc"].ai_priority == "Insufficient evidence"

    # Cross-module conflict detection on trk_1
    assert by_id["risk_c_obs_sub"].conflict_notes
    assert by_id["risk_c_vis"].conflict_notes
    assert "Conflicting signals" in by_id["risk_c_obs_sub"].priority_explanation

    # Exports written cleanly
    assert (tmp_path / "risk_out" / "risk_assessment_report.json").is_file()
    assert (tmp_path / "risk_out" / "risk_assessment_report.csv").is_file()

    # Deterministic ordering: Critical/High appear before Insufficient evidence
    assert report.findings[0].effective_priority == "Critical inspection priority"
    assert report.findings[-1].effective_priority == "Insufficient evidence"


def test_inspector_feedback_preserves_ai_priority_and_audit_log(tmp_path: Path) -> None:
    fw = load_risk_framework()
    report = assess_inspection_risks(
        [_cand("c1", "missing_sign", "Module 6", conf=0.90, vis="high", haz="critical")],
        inspection_id="insp_fb",
        framework=fw,
    )
    finding = report.findings[0]
    original_ai_prio = finding.ai_priority
    original_score = finding.priority_score
    audit_file = tmp_path / "audit.jsonl"

    # Priority override requires explanation
    with pytest.raises(ValueError, match="explanation"):
        apply_inspector_feedback(
            report, finding.finding_id, "Eng A", "override_priority",
            explanation="", override_priority="Medium inspection priority",
            audit_log_path=audit_file,
        )

    apply_inspector_feedback(
        report, finding.finding_id, "Eng A", "override_priority",
        explanation="Site visit showed temporary sign relocated 10m ahead.",
        override_priority="Medium inspection priority",
        audit_log_path=audit_file,
    )
    apply_inspector_feedback(
        report, finding.finding_id, "Eng B", "action_status",
        explanation="Replacement sign mounted and photographed.",
        new_action_status="completed",
        audit_log_path=audit_file,
    )

    # AI priority & score MUST remain untouched!
    assert finding.ai_priority == original_ai_prio
    assert finding.priority_score == pytest.approx(original_score)
    assert finding.effective_priority == "Medium inspection priority"
    assert finding.action_status == "completed"

    history = load_risk_audit_history(audit_file)
    assert len(history) == 2
    assert history[0].action_type == "override_priority"
    assert history[1].new_action_status == "completed"
