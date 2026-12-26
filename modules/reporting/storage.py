"""Persistent JSON storage for completed RoadSafe AI inspections.

Ensures:
- Unique inspection IDs prevent accidental duplicate submissions.
- Dashboard KPIs and charts aggregate 100% real stored inspection data.
- Corrupt files are skipped cleanly with warnings rather than crashing the UI.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9_-]+")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sanitize_inspection_id(raw_id: str) -> str:
    cleaned = _SAFE_ID_RE.sub("_", raw_id.strip()).strip("_")
    return cleaned or f"INSP_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


@dataclass
class StoredInspectionRecord:
    """Self-contained persisted inspection summary and module outputs."""

    inspection_id: str
    road_name: str
    segment_id: str
    location: str
    inspection_date: str  # YYYY-MM-DD
    inspector_name: str
    inspector_org: str = ""
    input_type: str = "image"  # "image", "video", or "manual"
    status: str = "saved"  # "saved", "in_review", "completed", "reinspection_requested"
    unique_signs_observed: int = 0
    total_detections: int = 0
    potential_deficiencies: int = 0
    pending_verifications: int = 0
    high_priority_findings: int = 0
    completed_actions: int = 0
    sign_class_counts: Dict[str, int] = field(default_factory=dict)
    deficiency_category_counts: Dict[str, int] = field(default_factory=dict)
    priority_counts: Dict[str, int] = field(default_factory=dict)
    evidence_paths: List[str] = field(default_factory=list)
    notes: str = ""
    comments: List[str] = field(default_factory=list)
    module_outputs: Dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "inspection_id": self.inspection_id,
            "road_name": self.road_name,
            "segment_id": self.segment_id,
            "location": self.location,
            "inspection_date": self.inspection_date,
            "inspector_name": self.inspector_name,
            "inspector_org": self.inspector_org,
            "input_type": self.input_type,
            "status": self.status,
            "unique_signs_observed": self.unique_signs_observed,
            "total_detections": self.total_detections,
            "potential_deficiencies": self.potential_deficiencies,
            "pending_verifications": self.pending_verifications,
            "high_priority_findings": self.high_priority_findings,
            "completed_actions": self.completed_actions,
            "sign_class_counts": self.sign_class_counts,
            "deficiency_category_counts": self.deficiency_category_counts,
            "priority_counts": self.priority_counts,
            "evidence_paths": self.evidence_paths,
            "notes": self.notes,
            "comments": self.comments,
            "module_outputs": self.module_outputs,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StoredInspectionRecord":
        return cls(
            inspection_id=str(data["inspection_id"]),
            road_name=str(data.get("road_name", "Unspecified Road")),
            segment_id=str(data.get("segment_id", "UNSPECIFIED")),
            location=str(data.get("location", "")),
            inspection_date=str(data.get("inspection_date", "")),
            inspector_name=str(data.get("inspector_name", "Unspecified Inspector")),
            inspector_org=str(data.get("inspector_org", "")),
            input_type=str(data.get("input_type", "image")),
            status=str(data.get("status", "saved")),
            unique_signs_observed=int(data.get("unique_signs_observed", 0)),
            total_detections=int(data.get("total_detections", 0)),
            potential_deficiencies=int(data.get("potential_deficiencies", 0)),
            pending_verifications=int(data.get("pending_verifications", 0)),
            high_priority_findings=int(data.get("high_priority_findings", 0)),
            completed_actions=int(data.get("completed_actions", 0)),
            sign_class_counts={str(k): int(v) for k, v in (data.get("sign_class_counts", {}) or {}).items()},
            deficiency_category_counts={str(k): int(v) for k, v in (data.get("deficiency_category_counts", {}) or {}).items()},
            priority_counts={str(k): int(v) for k, v in (data.get("priority_counts", {}) or {}).items()},
            evidence_paths=[str(p) for p in (data.get("evidence_paths", []) or [])],
            notes=str(data.get("notes", "")),
            comments=[str(c) for c in (data.get("comments", []) or [])],
            module_outputs=dict(data.get("module_outputs", {}) or {}),
            created_at=str(data.get("created_at", utc_now_iso())),
            updated_at=str(data.get("updated_at", utc_now_iso())),
        )


def save_inspection_record(
    record: StoredInspectionRecord,
    store_dir: Path,
    allow_overwrite: bool = False,
) -> Path:
    """Persist an inspection record as JSON without silently duplicating IDs."""
    store_dir = Path(store_dir)
    store_dir.mkdir(parents=True, exist_ok=True)
    safe_id = sanitize_inspection_id(record.inspection_id)
    record.inspection_id = safe_id
    path = store_dir / f"{safe_id}.json"
    if path.exists() and not allow_overwrite:
        raise FileExistsError(
            f"Inspection ID '{safe_id}' already exists. Use a unique ID to prevent duplicate submissions."
        )
    record.updated_at = utc_now_iso()
    path.write_text(json.dumps(record.to_dict(), indent=2), encoding="utf-8")
    return path


def update_inspection_record(
    record: StoredInspectionRecord,
    store_dir: Path,
) -> Path:
    """Explicitly update an existing stored inspection record (status/comments)."""
    return save_inspection_record(record, store_dir, allow_overwrite=True)


def load_inspection_record(
    inspection_id: str,
    store_dir: Path,
) -> StoredInspectionRecord:
    safe_id = sanitize_inspection_id(inspection_id)
    path = Path(store_dir) / f"{safe_id}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Stored inspection '{safe_id}' not found.")
    data = json.loads(path.read_text(encoding="utf-8"))
    return StoredInspectionRecord.from_dict(data)


def list_inspection_records(
    store_dir: Path,
) -> Tuple[List[StoredInspectionRecord], List[str]]:
    """Return `(records, warnings)` sorted newest-first; skips corrupt JSON safely."""
    store_dir = Path(store_dir)
    if not store_dir.is_dir():
        return [], []

    records: List[StoredInspectionRecord] = []
    warnings: List[str] = []
    for path in sorted(store_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            records.append(StoredInspectionRecord.from_dict(data))
        except Exception as exc:
            warnings.append(f"Skipped corrupt inspection file '{path.name}': {exc}")

    records.sort(key=lambda r: (r.inspection_date, r.created_at), reverse=True)
    return records, warnings


def compute_portfolio_metrics(
    records: List[StoredInspectionRecord],
) -> Dict[str, Any]:
    """Compute genuine aggregated KPIs and chart series from stored inspections."""
    deficiencies_by_cat: Counter = Counter()
    activity_by_date: Counter = Counter()
    priority_dist: Counter = Counter()
    sign_dist: Counter = Counter()

    for rec in records:
        if rec.inspection_date:
            activity_by_date[rec.inspection_date] += 1
        for k, v in rec.deficiency_category_counts.items():
            deficiencies_by_cat[k] += v
        for k, v in rec.priority_counts.items():
            priority_dist[k] += v
        for k, v in rec.sign_class_counts.items():
            sign_dist[k] += v

    return {
        "total_inspections": len(records),
        "unique_signs_observed": sum(r.unique_signs_observed for r in records),
        "total_detections": sum(r.total_detections for r in records),
        "potential_deficiencies": sum(r.potential_deficiencies for r in records),
        "pending_verifications": sum(r.pending_verifications for r in records),
        "high_priority_findings": sum(r.high_priority_findings for r in records),
        "completed_actions": sum(r.completed_actions for r in records),
        "deficiencies_by_category": dict(deficiencies_by_cat),
        "activity_by_date": dict(sorted(activity_by_date.items())),
        "priority_distribution": dict(priority_dist),
        "sign_class_distribution": dict(sign_dist),
    }
