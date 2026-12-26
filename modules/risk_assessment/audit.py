"""Append-only inspector feedback, priority override & action-tracking audit store."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import List, Optional

from modules.risk_assessment.schemas import (
    PRIORITY_CATEGORIES,
    RiskAssessmentReport,
    RiskAuditEntry,
    RiskFinding,
    VALID_ACTION_STATUSES,
    utc_now_iso,
)


def apply_inspector_feedback(
    report: RiskAssessmentReport,
    finding_id: str,
    inspector_name: str,
    action_type: str,
    explanation: str = "",
    override_priority: Optional[str] = None,
    new_action_status: Optional[str] = None,
    audit_log_path: Optional[Path] = None,
) -> RiskAuditEntry:
    """Record inspector feedback while preserving original AI-generated priority/score.

    `action_type` may be:
        "confirm", "reject", "mark_uncertain", "override_priority", "action_status", "comment", "reinspection"
    """
    finding: Optional[RiskFinding] = next(
        (f for f in report.findings if f.finding_id == finding_id), None
    )
    if finding is None:
        raise KeyError(f"Finding '{finding_id}' not found in report '{report.inspection_id}'.")

    prev_priority = finding.effective_priority
    prev_action = finding.action_status
    clean_inspector = inspector_name.strip() or "Unspecified Inspector"
    clean_note = explanation.strip()

    if action_type == "override_priority":
        if not override_priority or override_priority not in PRIORITY_CATEGORIES:
            raise ValueError(
                f"override_priority must be one of {PRIORITY_CATEGORIES}."
            )
        if not clean_note:
            raise ValueError(
                "An explanation is required when overriding a finding's inspection priority."
            )
        finding.effective_priority = override_priority
        finding.verification_status = "override_priority"
    elif action_type == "confirm":
        finding.verification_status = "confirmed"
    elif action_type == "mark_uncertain":
        finding.verification_status = "uncertain"
    elif action_type == "reject":
        finding.verification_status = "rejected_false_positive"
        finding.action_status = "rejected"
    elif action_type == "reinspection":
        finding.action_status = "reinspection_requested"
    elif action_type == "action_status":
        if not new_action_status or new_action_status not in VALID_ACTION_STATUSES:
            raise ValueError(f"Invalid action status '{new_action_status}'.")
        finding.action_status = new_action_status
    elif action_type == "comment":
        if not clean_note:
            raise ValueError("Comment text cannot be empty.")
    else:
        raise ValueError(f"Unsupported inspector action_type '{action_type}'.")

    if clean_note:
        finding.inspector_comments.append(
            f"[{utc_now_iso()}] {clean_inspector} ({action_type}): {clean_note}"
        )
    finding.updated_at = utc_now_iso()

    entry = RiskAuditEntry(
        entry_id=f"raud_{uuid.uuid4().hex[:8]}",
        finding_id=finding_id,
        inspection_id=report.inspection_id,
        inspector_name=clean_inspector,
        action_type=action_type,
        previous_priority=prev_priority,
        new_priority=finding.effective_priority,
        previous_action_status=prev_action,
        new_action_status=finding.action_status,
        explanation=clean_note,
    )

    if audit_log_path is not None:
        path = Path(audit_log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry.to_dict()) + "\n")

    return entry


def load_risk_audit_history(audit_log_path: Path) -> List[RiskAuditEntry]:
    """Read chronological append-only risk audit log entries."""
    path = Path(audit_log_path)
    if not path.is_file():
        return []
    entries: List[RiskAuditEntry] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw:
            continue
        data = json.loads(raw)
        entries.append(
            RiskAuditEntry(
                entry_id=data["entry_id"],
                finding_id=data["finding_id"],
                inspection_id=data["inspection_id"],
                inspector_name=data["inspector_name"],
                action_type=data["action_type"],
                previous_priority=data["previous_priority"],
                new_priority=data["new_priority"],
                previous_action_status=data["previous_action_status"],
                new_action_status=data["new_action_status"],
                explanation=data.get("explanation", ""),
                timestamp=data["timestamp"],
            )
        )
    return entries
