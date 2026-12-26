"""Structured data schemas and exceptions for Module 6 missing-sign analysis."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd


class MissingSignError(Exception):
    """Base exception for Module 6 missing-sign analysis errors."""


class InventoryValidationError(MissingSignError):
    """Raised when a road-sign inventory file fails schema validation."""


VALID_VERIFICATION_STATUSES: Tuple[str, ...] = (
    "pending",
    "confirmed_deficiency",
    "rejected_false_alert",
    "marked_uncertain",
    "reinspection_requested",
)

VALID_OBSERVED_STATUSES: Tuple[str, ...] = (
    "observed",
    "not_observed",
    "potentially_missing",
    "uncertain_insufficient_footage",
    "requires_inspector_verification",
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


_READABLE_LABELS: Dict[str, str] = {
    "sharp_curve": "Sharp Curve",
    "steep_descent": "Steep Descent",
    "steep_gradient": "Steep Gradient",
    "narrow_bridge": "Narrow Bridge",
    "road_narrows": "Road Narrows",
    "slippery_road": "Slippery Road",
    "uneven_road": "Uneven Road / Hump",
    "pedestrian_crossing": "Pedestrian Crossing",
    "school_ahead": "School Ahead",
    "crossroad": "Road Junction / Crossroad",
    "road_junction": "Road Junction",
    "speed_limit": "Speed Limit",
    "no_entry": "No Entry",
    "no_overtaking": "No Overtaking",
    "diversion_ahead": "Diversion Ahead",
    "lane_closed": "Lane Closed",
    "loose_gravel": "Loose Gravel",
    "falling_rocks": "Falling Rocks",
    "cattle_crossing": "Cattle Crossing",
}


def humanize_label(code: str) -> str:
    """Convert internal snake_case sign/hazard codes into readable English labels."""
    norm = normalize_sign_code(code)
    if norm in _READABLE_LABELS:
        return _READABLE_LABELS[norm]
    return norm.replace("_", " ").title() if norm else "Unspecified"


def humanize_observed_status(
    status: str,
    reason: str = "",
    freshness_status: str = "",
) -> str:
    """Return clear inspector-facing status labels for all 6 assessment categories."""
    r_low = (reason or "").lower()
    if status == "observed":
        if "obstruction" in r_low or "poor visibility" in r_low:
            return "PARTIALLY OBSERVED"
        return "OBSERVED"
    if status == "partially_observed":
        return "PARTIALLY OBSERVED"
    if status == "potentially_missing":
        return "POTENTIALLY MISSING"
    if status == "uncertain_insufficient_footage":
        return "UNCERTAIN – INSUFFICIENT FOOTAGE"
    if status == "inventory_not_verified":
        return "INVENTORY NOT VERIFIED"
    if status == "requires_inspector_verification":
        if freshness_status == "sample_data":
            return "INVENTORY NOT VERIFIED"
        return "NEEDS INSPECTOR VERIFICATION"
    return "NEEDS INSPECTOR VERIFICATION"


def normalize_sign_code(label: str) -> str:
    """Normalize display names or codes into canonical lowercase snake_case."""
    return (
        label.strip()
        .lower()
        .replace("/", "_")
        .replace("-", "_")
        .replace(" ", "_")
        .replace("__", "_")
        .strip("_")
    )


@dataclass(frozen=True)
class RoadSegment:
    """Authoritative or sample inventory record describing one road segment."""

    segment_id: str
    road_name: str
    description: str = ""
    start_lat: Optional[float] = None
    start_lon: Optional[float] = None
    end_lat: Optional[float] = None
    end_lon: Optional[float] = None
    road_category: str = "Unspecified"
    known_hazards: Tuple[str, ...] = field(default_factory=tuple)
    expected_warning_signs: Tuple[str, ...] = field(default_factory=tuple)
    expected_regulatory_signs: Tuple[str, ...] = field(default_factory=tuple)
    expected_temporary_signs: Tuple[str, ...] = field(default_factory=tuple)
    inventory_source: str = "UNKNOWN"
    last_verification_date: Optional[str] = None  # ISO YYYY-MM-DD
    is_sample_data: bool = False
    notes: str = ""

    def all_inventory_signs(self) -> List[Tuple[str, str]]:
        """Return deduplicated `(normalized_code, sign_type)` expected sign pairs."""
        seen: set[str] = set()
        result: List[Tuple[str, str]] = []
        for sign_type, group in (
            ("warning", self.expected_warning_signs),
            ("regulatory", self.expected_regulatory_signs),
            ("temporary", self.expected_temporary_signs),
        ):
            for raw in group:
                code = normalize_sign_code(raw)
                if code and code not in seen:
                    seen.add(code)
                    result.append((code, sign_type))
        return result

    def to_dict(self) -> Dict[str, Any]:
        return {
            "segment_id": self.segment_id,
            "road_name": self.road_name,
            "description": self.description,
            "start_lat": self.start_lat,
            "start_lon": self.start_lon,
            "end_lat": self.end_lat,
            "end_lon": self.end_lon,
            "road_category": self.road_category,
            "known_hazards": list(self.known_hazards),
            "expected_warning_signs": list(self.expected_warning_signs),
            "expected_regulatory_signs": list(self.expected_regulatory_signs),
            "expected_temporary_signs": list(self.expected_temporary_signs),
            "inventory_source": self.inventory_source,
            "last_verification_date": self.last_verification_date,
            "is_sample_data": self.is_sample_data,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class ContextRule:
    """Configurable mapping from a road hazard/context to candidate signs."""

    hazard_key: str
    candidate_signs: Tuple[str, ...]
    sign_type: str  # "warning", "regulatory", or "temporary"
    rationale: str


@dataclass(frozen=True)
class MissingSignRulesConfig:
    """Jurisdiction-aware configurable thresholds and context rules."""

    jurisdiction: str = "Configurable Template"
    min_confidence_for_observed: float = 0.40
    min_frames_for_coverage: int = 5
    max_poor_visibility_ratio: float = 0.50
    max_inventory_age_days: int = 365
    allow_single_frame_missing_claim: bool = False
    context_rules: Dict[str, ContextRule] = field(default_factory=dict)


@dataclass(frozen=True)
class InspectorContext:
    """Optional road-context notes supplied by an inspector during an audit."""

    recorded_hazards: Tuple[str, ...] = field(default_factory=tuple)
    temporary_conditions: Tuple[str, ...] = field(default_factory=tuple)
    inspector_name: str = ""
    notes: str = ""


@dataclass(frozen=True)
class ObservedSignEvidence:
    """Normalized observation record extracted from image/video detections."""

    sign_code: str
    class_name: str
    confidence: float
    frame_number: Optional[int] = None
    timestamp_sec: Optional[float] = None
    detection_id: str = ""
    track_id: Optional[str] = None
    is_obstructed: bool = False
    has_poor_visibility: bool = False


@dataclass(frozen=True)
class CoverageSummary:
    """Evidence describing whether inspection footage adequately covers a segment."""

    total_frames_sampled: int
    good_quality_frames: int
    poor_visibility_frames: int
    video_coverage_complete: bool = True
    detector_available: bool = True
    video_duration_sec: Optional[float] = None
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_frames_sampled": self.total_frames_sampled,
            "good_quality_frames": self.good_quality_frames,
            "poor_visibility_frames": self.poor_visibility_frames,
            "video_coverage_complete": self.video_coverage_complete,
            "detector_available": self.detector_available,
            "video_duration_sec": self.video_duration_sec,
            "notes": self.notes,
        }


@dataclass
class MissingSignFinding:
    """Explainable comparison finding for a single expected sign on a segment."""

    finding_id: str
    inspection_id: str
    segment_id: str
    expected_sign: str
    expected_sign_type: str  # "warning", "regulatory", "temporary"
    requirement_basis: str  # "verified_inventory", "sample_inventory", or "context_advisory"
    observed_status: str  # One of VALID_OBSERVED_STATUSES
    evidence_frame_refs: List[int] = field(default_factory=list)
    detection_refs: List[str] = field(default_factory=list)
    track_refs: List[str] = field(default_factory=list)
    max_detection_confidence: Optional[float] = None
    inventory_source: str = "UNKNOWN"
    inventory_freshness_status: str = "unknown"  # "fresh", "outdated", "unknown", "sample_data"
    evidence_strength: str = "limited"  # "strong", "moderate", "limited"
    reason: str = ""
    verification_status: str = "pending"
    inspector_comment: str = ""
    timestamp: str = field(default_factory=utc_now_iso)

    def display_status(self) -> str:
        """Human-readable status label without modifying the underlying status code."""
        return humanize_observed_status(
            self.observed_status,
            reason=self.reason,
            freshness_status=self.inventory_freshness_status,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "finding_id": self.finding_id,
            "inspection_id": self.inspection_id,
            "segment_id": self.segment_id,
            "expected_sign": self.expected_sign,
            "expected_sign_type": self.expected_sign_type,
            "requirement_basis": self.requirement_basis,
            "observed_status": self.observed_status,
            "evidence_frame_refs": self.evidence_frame_refs,
            "detection_refs": self.detection_refs,
            "track_refs": self.track_refs,
            "max_detection_confidence": (
                round(self.max_detection_confidence, 4)
                if self.max_detection_confidence is not None
                else None
            ),
            "inventory_source": self.inventory_source,
            "inventory_freshness_status": self.inventory_freshness_status,
            "evidence_strength": self.evidence_strength,
            "reason": self.reason,
            "verification_status": self.verification_status,
            "inspector_comment": self.inspector_comment,
            "timestamp": self.timestamp,
        }

    def to_flat_row(self) -> Dict[str, Any]:
        return {
            "finding_id": self.finding_id,
            "segment_id": self.segment_id,
            "expected_sign": self.expected_sign,
            "type": self.expected_sign_type,
            "basis": self.requirement_basis,
            "status": self.observed_status,
            "frames": ",".join(str(f) for f in self.evidence_frame_refs) or "—",
            "tracks": ",".join(self.track_refs) or "—",
            "max_conf": (
                round(self.max_detection_confidence, 3)
                if self.max_detection_confidence is not None
                else None
            ),
            "freshness": self.inventory_freshness_status,
            "evidence": self.evidence_strength,
            "verification": self.verification_status,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class VerificationHistoryEntry:
    """Append-only audit record for an inspector verification action."""

    entry_id: str
    finding_id: str
    inspection_id: str
    previous_status: str
    new_status: str
    inspector_name: str
    comment: str
    timestamp: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "finding_id": self.finding_id,
            "inspection_id": self.inspection_id,
            "previous_status": self.previous_status,
            "new_status": self.new_status,
            "inspector_name": self.inspector_name,
            "comment": self.comment,
            "timestamp": self.timestamp,
        }


@dataclass
class MissingSignReport:
    """Consolidated report for one road segment missing-sign assessment."""

    inspection_id: str
    segment: RoadSegment
    coverage: CoverageSummary
    findings: List[MissingSignFinding]
    observed_unlisted_signs: List[str] = field(default_factory=list)
    inventory_freshness_status: str = "unknown"
    warnings: List[str] = field(default_factory=list)
    created_at: str = field(default_factory=utc_now_iso)

    def status_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {s: 0 for s in VALID_OBSERVED_STATUSES}
        for f in self.findings:
            counts[f.observed_status] = counts.get(f.observed_status, 0) + 1
        return counts

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame([f.to_flat_row() for f in self.findings])

    def to_dict(self) -> Dict[str, Any]:
        return {
            "inspection_id": self.inspection_id,
            "created_at": self.created_at,
            "is_sample_inventory": self.segment.is_sample_data,
            "disclaimer": (
                "Potential missing-sign findings require human verification. "
                "Incomplete footage, outdated inventory, sample data, or "
                "obstruction/visibility limits prevent definitive missing claims."
            ),
            "segment": self.segment.to_dict(),
            "inventory_freshness_status": self.inventory_freshness_status,
            "coverage": self.coverage.to_dict(),
            "status_counts": self.status_counts(),
            "observed_unlisted_signs": self.observed_unlisted_signs,
            "warnings": self.warnings,
            "findings": [f.to_dict() for f in self.findings],
        }

    def export_json(self, output_path: Path) -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return output_path

    def export_csv(self, output_path: Path) -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self.to_dataframe().to_csv(output_path, index=False)
        return output_path
