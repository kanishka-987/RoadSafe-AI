"""Regression tests for Task 1: Risk Assessment session-state & feedback persistence."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from config.settings import load_settings
from dashboard.components.views import _restore_latest_risk_report
from modules.risk_assessment import (
    RiskAssessmentReport,
    RiskCandidateInput,
    apply_inspector_feedback,
    assess_inspection_risks,
    load_risk_audit_history,
)


APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_risk_page_opens_without_prior_assessment_or_keyerror() -> None:
    app = AppTest.from_file(str(APP_PATH), default_timeout=25)
    app.run()
    app.sidebar.button(key="nav_btn_risk_assessment").click().run()
    assert not app.exception, f"Risk page raised on empty state: {app.exception}"


def test_risk_page_handles_missing_last_risk_audit_path_without_keyerror(tmp_path: Path) -> None:
    """Direct regression test for KeyError: 'last_risk_audit_path'."""
    app = AppTest.from_file(str(APP_PATH), default_timeout=25)
    app.run()
    # Simulate New Inspection setting last_risk_report WITHOUT last_risk_audit_path
    empty_report = RiskAssessmentReport(
        inspection_id="TEST_NO_AUDIT_KEY",
        framework_version="1.0",
        findings=[],
    )
    app.session_state["last_risk_report"] = empty_report
    if "last_risk_audit_path" in app.session_state:
        del app.session_state["last_risk_audit_path"]
    app.sidebar.button(key="nav_btn_risk_assessment").click().run()
    assert not app.exception, f"KeyError reproduced: {app.exception}"
    info_texts = " ".join(i.value for i in app.info)
    assert "No risk assessment audit is available yet" in info_texts


def test_risk_feedback_confirm_reject_uncertain_action_and_restart_persistence(tmp_path: Path) -> None:
    out_dir = tmp_path / "outputs" / "risk_assessment" / "INSP_PERSIST"
    candidates = [
        RiskCandidateInput(
            source_finding_id="f1",
            segment_id="SEG-01",
            deficiency_category="obstructed_sign",
            source_module="Obstruction Analysis",
            summary="Foliage overlaps sign face.",
            confidence=0.85,
            evidence_quality="strong",
            visibility_impact="moderate",
            hazard_context="high",
            evidence_refs=("frame:10",),
        ),
        RiskCandidateInput(
            source_finding_id="f2",
            segment_id="SEG-02",
            deficiency_category="poor_visibility",
            source_module="Visibility & Condition",
            summary="Low contrast detected.",
            confidence=0.65,
            evidence_quality="moderate",
            visibility_impact="low",
            hazard_context="standard",
            evidence_refs=("frame:20",),
        ),
    ]
    report = assess_inspection_risks(candidates, inspection_id="INSP_PERSIST", output_dir=out_dir)
    audit_path = out_dir / "risk_audit_history.jsonl"

    # Confirm, mark uncertain, reject, comment, update action status
    apply_inspector_feedback(report, report.findings[0].finding_id, "Alice", "confirm", "Verified on site", audit_log_path=audit_path)
    apply_inspector_feedback(report, report.findings[0].finding_id, "Alice", "action_status", "Work order issued", new_action_status="completed", audit_log_path=audit_path)
    apply_inspector_feedback(report, report.findings[1].finding_id, "Bob", "mark_uncertain", "Needs dusk re-check", audit_log_path=audit_path)
    apply_inspector_feedback(report, report.findings[1].finding_id, "Bob", "reject", "Shadow artefact", audit_log_path=audit_path)
    report.export_json(out_dir / "risk_assessment_report.json")

    # Simulate application restart using isolated settings
    fake_settings = load_settings(project_root=tmp_path)
    restored = _restore_latest_risk_report(fake_settings)
    assert restored is not None
    restored_rep, restored_audit_path = restored
    assert restored_rep.inspection_id == "INSP_PERSIST"
    assert restored_rep.findings[0].verification_status == "confirmed"
    assert restored_rep.findings[0].action_status == "completed"
    assert restored_rep.findings[1].action_status == "rejected"
    assert len(load_risk_audit_history(restored_audit_path)) == 4
