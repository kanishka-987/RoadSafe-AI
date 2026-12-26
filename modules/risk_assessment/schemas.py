"""Structured schemas and exceptions for Module 8 risk prioritisation."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd


class RiskAssessmentError(Exception):
    """Base exception for Module 8 risk prioritisation errors."""


PRIORITY_CATEGORIES: Tuple[str, ...] = (
    "Critical inspection priority",
    "High inspection priority",
    "Medium inspection priority",
    "Low inspection priority",
    "Insufficient evidence",
)

PRIORITY_RANK: Dict[str, int] = {
    "Critical inspection priority": 4,
    "High inspection priority": 3,
    "Medium inspection priority": 2,
    "Low inspection priority": 1,
    "Insufficient evidence": 0,
}

VALID_ACTION_STATUSES: Tuple[str, ...] = (
    "pending",
    "completed",
    "reinspection_requested",
    "rejected",
)

VALID_VERIFICATION_STATES: Tuple[str, ...] = (
    "pending",
    "confirmed",
    "rejected_false_positive",
    "uncertain",
    "override_priority",
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True)
class RiskFrameworkConfig:
    """Loaded configuration for deterministic, explainable prioritisation."""

    framework_version: str = "1.0"
    category_base_severity: Dict[str, float] = field(default_factory=dict)
    visibility_impact_bonus: Dict[str, float] = field(default_factory=dict)
    hazard_context_bonus: Dict[str, float] = field(default_factory=dict)
    evidence_quality_multiplier: Dict[str, float] = field(default_factory=dict)
    min_evidence_reliability: float = 0.35
    threshold_critical: float = 80.0
    threshold_high: float = 60.0
    threshold_medium: float = 38.0
    recommendations: Dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class RiskCandidateInput:
    """Unified deficiency input passed into the risk prioritisation engine."""

    source_finding_id: str
    segment_id: str
    deficiency_category: str
    source_module: str
    summary: str
    confidence: float  # 0.0 to 1.0 (separate from severity!)
    evidence_quality: str = "moderate"  # "strong", "moderate", "limited"
    visibility_impact: str = "none"  # "none", "low", "moderate", "high"
    hazard_context: str = "standard"  # "standard", "high", "critical"
    measurement_uncertainty: float = 0.0  # 0.0 (exact) to 1.0 (highly uncertain)
    evidence_refs: Tuple[str, ...] = field(default_factory=tuple)
    assumptions: Tuple[str, ...] = field(default_factory=tuple)
    uncertainties: Tuple[str, ...] = field(default_factory=tuple)
    inspector_verified: Optional[str] = None  # e.g., "confirmed_deficiency", "rejected_false_alert"
    subject_key: Optional[str] = None  # sign/track key for cross-module conflict checks


@dataclass
class RiskFinding:
    """Prioritised, explainable inspection finding preserving immutable AI output."""

    finding_id: str
    inspection_id: str
    segment_id: str
    deficiency_category: str
    source_module: str
    severity_score: float
    severity_level: str  # "Critical", "High", "Moderate", "Low"
    confidence: float
    evidence_quality: str
    evidence_reliability: float
    evidence_refs: List[str]
    priority_score: float
    ai_priority: str
    effective_priority: str
    priority_explanation: str
    recommendation: str
    verification_status: str = "pending"
    action_status: str = "pending"
    inspector_comments: List[str] = field(default_factory=list)
    assumptions: List[str] = field(default_factory=list)
    uncertainties: List[str] = field(default_factory=list)
    conflict_notes: List[str] = field(default_factory=list)
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "finding_id": self.finding_id,
            "inspection_id": self.inspection_id,
            "road_segment_id": self.segment_id,
            "deficiency_category": self.deficiency_category,
            "source_module": self.source_module,
            "severity_assessment": {
                "score": round(self.severity_score, 2),
                "level": self.severity_level,
            },
            "confidence": round(self.confidence, 4),
            "evidence_quality": self.evidence_quality,
            "evidence_reliability": round(self.evidence_reliability, 4),
            "evidence_refs": self.evidence_refs,
            "priority_score": round(self.priority_score, 2),
            "ai_priority": self.ai_priority,
            "priority": self.effective_priority,
            "priority_explanation": self.priority_explanation,
            "recommendation": self.recommendation,
            "verification_status": self.verification_status,
            "action_status": self.action_status,
            "inspector_comments": self.inspector_comments,
            "assumptions": self.assumptions,
            "uncertainties": self.uncertainties,
            "conflict_notes": self.conflict_notes,
            "created_at": self.created_at,
            "last_updated_timestamp": self.updated_at,
        }

    def to_flat_row(self) -> Dict[str, Any]:
        return {
            "finding_id": self.finding_id,
            "segment_id": self.segment_id,
            "category": self.deficiency_category,
            "source": self.source_module,
            "severity": f"{self.severity_level} ({self.severity_score:.1f})",
            "confidence": round(self.confidence, 2),
            "priority_score": round(self.priority_score, 1),
            "priority": self.effective_priority,
            "ai_priority": self.ai_priority,
            "verification": self.verification_status,
            "action_status": self.action_status,
            "recommendation": self.recommendation,
        }


@dataclass(frozen=True)
class RiskAuditEntry:
    """Append-only audit record preserving original AI values and inspector overrides."""

    entry_id: str
    finding_id: str
    inspection_id: str
    inspector_name: str
    action_type: str  # "confirm", "reject", "override_priority", "action_status", "comment", "reinspection"
    previous_priority: str
    new_priority: str
    previous_action_status: str
    new_action_status: str
    explanation: str
    timestamp: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "finding_id": self.finding_id,
            "inspection_id": self.inspection_id,
            "inspector_name": self.inspector_name,
            "action_type": self.action_type,
            "previous_priority": self.previous_priority,
            "new_priority": self.new_priority,
            "previous_action_status": self.previous_action_status,
            "new_action_status": self.new_action_status,
            "explanation": self.explanation,
            "timestamp": self.timestamp,
        }


@dataclass
class RiskAssessmentReport:
    """Consolidated prioritised risk & corrective-action report for an inspection."""

    inspection_id: str
    framework_version: str
    findings: List[RiskFinding]
    warnings: List[str] = field(default_factory=list)
    created_at: str = field(default_factory=utc_now_iso)

    def priority_counts(self) -> Dict[str, int]:
        counts = {p: 0 for p in PRIORITY_CATEGORIES}
        for f in self.findings:
            counts[f.effective_priority] = counts.get(f.effective_priority, 0) + 1
        return counts

    def category_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for f in self.findings:
            counts[f.deficiency_category] = counts.get(f.deficiency_category, 0) + 1
        return counts

    def action_counts(self) -> Dict[str, int]:
        counts = {s: 0 for s in VALID_ACTION_STATUSES}
        for f in self.findings:
            counts[f.action_status] = counts.get(f.action_status, 0) + 1
        return counts

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame([f.to_flat_row() for f in self.findings])

    def to_dict(self) -> Dict[str, Any]:
        return {
            "inspection_id": self.inspection_id,
            "framework_version": self.framework_version,
            "created_at": self.created_at,
            "disclaimer": (
                "Priorities represent inspection urgency for maintenance triage, "
                "NOT calibrated accident or crash probabilities. This engine is a "
                "decision-support tool, not a road-safety certification system."
            ),
            "total_findings": len(self.findings),
            "priority_counts": self.priority_counts(),
            "category_counts": self.category_counts(),
            "action_counts": self.action_counts(),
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
