"""Reusable Inspector Verification and Defect Correction workflow logic.

Design guarantees:
- Original AI-generated findings are NEVER overwritten or silently mutated.
- Default status for any inspection is `Pending Inspector Review`.
- Supports explicit YES (confirmation) and NO (corrections / additional defects)
  choices with inspector identity, ISO timestamp, and optional evidence image.
- Fully backward-compatible with older records lacking verification metadata.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
import uuid

from modules.reporting.storage import StoredInspectionRecord, sanitize_inspection_id


VERIFICATION_STATUSES = (
    "Pending Inspector Review",
    "Confirmed by Inspector",
    "Corrected by Inspector",
    "Additional Defect Reported",
    "Requires Further Verification",
)

DEFECT_CATEGORIES = (
    "Damaged traffic sign",
    "Faded or unreadable sign",
    "Obstructed traffic sign",
    "Missing or potentially missing sign",
    "Insufficient warning distance",
    "Poor sign visibility",
    "Other road-sign-related defect",
)

SEVERITY_LEVELS = ("Low", "Medium", "High", "Critical")


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def default_verification_state() -> Dict[str, Any]:
    """Return the clean initial pending verification payload."""
    return {
        "choice": "PENDING",  # "PENDING" | "YES" | "NO"
        "status": "Pending Inspector Review",
        "inspector_name": "",
        "verified_at": "",
        "confirmation_comment": "",
        "corrections": [],
        "additional_defects": [],
        "evidence_paths": [],
        "history": [],
    }


def get_verification_state(record: StoredInspectionRecord) -> Dict[str, Any]:
    """Safely extract verification state from any old or new inspection record."""
    mod_out = record.module_outputs if isinstance(record.module_outputs, dict) else {}
    raw = mod_out.get("inspector_verification")
    state = default_verification_state()
    if isinstance(raw, dict):
        for key in state.keys():
            if key in raw and raw[key] is not None:
                state[key] = raw[key]
    return state


def verification_status_message(state: Dict[str, Any]) -> str:
    """Return the exact user-facing verification summary sentence."""
    choice = str(state.get("choice", "PENDING")).upper()
    if choice == "YES":
        return "Inspector confirmed the reported findings."
    if choice == "NO":
        return "Inspector corrections/additional defects recorded."
    return "Pending Inspector Review."


def save_inspector_evidence_image(
    inspection_id: str,
    filename: str,
    raw_bytes: bytes,
    evidence_root: Path,
) -> Path:
    """Safely persist an inspector-attached evidence image inside the workspace."""
    safe_id = sanitize_inspection_id(inspection_id)
    ext = Path(filename).suffix.lower() or ".png"
    if ext not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
        raise ValueError(f"Unsupported evidence image extension '{ext}'.")
    target_dir = Path(evidence_root) / "inspector_corrections" / safe_id
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / f"insp_ev_{uuid.uuid4().hex[:8]}{ext}"
    out_path.write_bytes(raw_bytes)
    return out_path


def apply_yes_confirmation(
    record: StoredInspectionRecord,
    inspector_name: str,
    comment: str = "",
) -> Dict[str, Any]:
    """Mark findings as confirmed by inspector while preserving original AI outputs."""
    name = inspector_name.strip() or record.inspector_name or "Unspecified Inspector"
    ts = _utc_iso()
    state = get_verification_state(record)
    state["choice"] = "YES"
    state["status"] = "Confirmed by Inspector"
    state["inspector_name"] = name
    state["verified_at"] = ts
    state["confirmation_comment"] = comment.strip()
    state["history"] = list(state.get("history", [])) + [
        {
            "action": "YES_CONFIRMED",
            "status": "Confirmed by Inspector",
            "inspector_name": name,
            "timestamp": ts,
            "comment": comment.strip(),
        }
    ]
    if not isinstance(record.module_outputs, dict):
        record.module_outputs = {}
    record.module_outputs["inspector_verification"] = state
    record.pending_verifications = 0
    record.comments.append(
        f"[{ts[:19].replace('T', ' ')} UTC] Inspector confirmed the reported findings. (By: {name})"
        + (f" — {comment.strip()}" if comment.strip() else "")
    )
    record.updated_at = ts
    return state


def apply_no_correction(
    record: StoredInspectionRecord,
    inspector_name: str,
    correction: Optional[Dict[str, Any]] = None,
    additional_defect: Optional[Dict[str, Any]] = None,
    status_override: Optional[str] = None,
    evidence_path: str = "",
) -> Dict[str, Any]:
    """Record inspector corrections and/or additional defects without altering AI findings."""
    name = inspector_name.strip() or record.inspector_name or "Unspecified Inspector"
    ts = _utc_iso()
    state = get_verification_state(record)

    corrections: List[Dict[str, Any]] = list(state.get("corrections", []))
    additional: List[Dict[str, Any]] = list(state.get("additional_defects", []))
    ev_paths: List[str] = list(state.get("evidence_paths", []))

    if correction:
        entry = {
            "correction_id": f"corr_{uuid.uuid4().hex[:8]}",
            "finding_id": str(correction.get("finding_id", "GENERAL")),
            "original_category": str(correction.get("original_category", "")),
            "corrected_category": str(correction.get("corrected_category", "")),
            "other_description": str(correction.get("other_description", "")).strip(),
            "severity": str(correction.get("severity", "Medium")),
            "location": str(correction.get("location", "")).strip(),
            "explanation": str(correction.get("explanation", "")).strip(),
            "evidence_path": evidence_path or str(correction.get("evidence_path", "")),
            "inspector_name": name,
            "timestamp": ts,
        }
        corrections.append(entry)

    if additional_defect:
        entry = {
            "defect_id": f"def_{uuid.uuid4().hex[:8]}",
            "category": str(additional_defect.get("category", DEFECT_CATEGORIES[0])),
            "other_description": str(additional_defect.get("other_description", "")).strip(),
            "severity": str(additional_defect.get("severity", "Medium")),
            "location": str(additional_defect.get("location", "")).strip(),
            "description": str(additional_defect.get("description", "")).strip(),
            "evidence_path": evidence_path or str(additional_defect.get("evidence_path", "")),
            "inspector_name": name,
            "timestamp": ts,
        }
        additional.append(entry)

    if evidence_path and evidence_path not in ev_paths:
        ev_paths.append(evidence_path)

    if status_override and status_override in VERIFICATION_STATUSES:
        final_status = status_override
    elif corrections:
        final_status = "Corrected by Inspector"
    elif additional:
        final_status = "Additional Defect Reported"
    else:
        final_status = "Requires Further Verification"

    state["choice"] = "NO"
    state["status"] = final_status
    state["inspector_name"] = name
    state["verified_at"] = ts
    state["corrections"] = corrections
    state["additional_defects"] = additional
    state["evidence_paths"] = ev_paths
    state["history"] = list(state.get("history", [])) + [
        {
            "action": "NO_CORRECTION_RECORDED",
            "status": final_status,
            "inspector_name": name,
            "timestamp": ts,
            "corrections_added": 1 if correction else 0,
            "additional_defects_added": 1 if additional_defect else 0,
        }
    ]

    if not isinstance(record.module_outputs, dict):
        record.module_outputs = {}
    record.module_outputs["inspector_verification"] = state
    if evidence_path and evidence_path not in record.evidence_paths:
        record.evidence_paths.append(evidence_path)
    record.comments.append(
        f"[{ts[:19].replace('T', ' ')} UTC] Inspector corrections/additional defects recorded ({final_status}). (By: {name})"
    )
    record.updated_at = ts
    return state
