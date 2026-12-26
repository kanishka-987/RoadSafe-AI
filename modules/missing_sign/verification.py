"""Append-only inspector verification store preserving full audit history."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import List

from modules.missing_sign.schemas import (
    MissingSignFinding,
    MissingSignReport,
    VALID_VERIFICATION_STATUSES,
    VerificationHistoryEntry,
)


def record_verification_decision(
    report: MissingSignReport,
    finding_id: str,
    new_status: str,
    inspector_name: str,
    comment: str = "",
    history_path: Path | None = None,
) -> VerificationHistoryEntry:
    """Apply an inspector decision to a finding and append to immutable audit log."""
    if new_status not in VALID_VERIFICATION_STATUSES:
        raise ValueError(
            f"Invalid verification status '{new_status}'. "
            f"Allowed: {', '.join(VALID_VERIFICATION_STATUSES)}."
        )

    target: MissingSignFinding | None = next(
        (f for f in report.findings if f.finding_id == finding_id), None
    )
    if target is None:
        raise KeyError(f"Finding '{finding_id}' not found in report '{report.inspection_id}'.")

    previous_status = target.verification_status
    target.verification_status = new_status
    if comment.strip():
        target.inspector_comment = comment.strip()

    entry = VerificationHistoryEntry(
        entry_id=f"ver_{uuid.uuid4().hex[:8]}",
        finding_id=finding_id,
        inspection_id=report.inspection_id,
        previous_status=previous_status,
        new_status=new_status,
        inspector_name=inspector_name.strip() or "Unspecified Inspector",
        comment=comment.strip(),
    )

    if history_path is not None:
        path = Path(history_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry.to_dict()) + "\n")

    return entry


def load_verification_history(history_path: Path) -> List[VerificationHistoryEntry]:
    """Load chronological append-only inspector verification history."""
    path = Path(history_path)
    if not path.is_file():
        return []
    entries: List[VerificationHistoryEntry] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw:
            continue
        data = json.loads(raw)
        entries.append(
            VerificationHistoryEntry(
                entry_id=data["entry_id"],
                finding_id=data["finding_id"],
                inspection_id=data["inspection_id"],
                previous_status=data["previous_status"],
                new_status=data["new_status"],
                inspector_name=data["inspector_name"],
                comment=data.get("comment", ""),
                timestamp=data["timestamp"],
            )
        )
    return entries
