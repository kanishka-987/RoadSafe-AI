"""Transparent, deterministic inspection risk prioritisation (Module 8).

Combines findings from Modules 4–7 into explainable inspection-urgency
priorities and conditional corrective-action recommendations while keeping
severity separate from model confidence and preserving immutable AI records.
"""

from modules.risk_assessment.audit import (
    apply_inspector_feedback,
    load_risk_audit_history,
)
from modules.risk_assessment.config_loader import load_risk_framework
from modules.risk_assessment.engine import (
    assess_inspection_risks,
    from_distance_assessment,
    from_missing_sign_finding,
    from_obstruction_assessment,
    from_visibility_assessment,
    score_risk_candidate,
)
from modules.risk_assessment.schemas import (
    PRIORITY_CATEGORIES,
    PRIORITY_RANK,
    RiskAssessmentError,
    RiskAssessmentReport,
    RiskAuditEntry,
    RiskCandidateInput,
    RiskFinding,
    RiskFrameworkConfig,
    VALID_ACTION_STATUSES,
    VALID_VERIFICATION_STATES,
)


MODULE_METADATA = {
    "key": "risk_assessment",
    "name": "Risk Prioritisation",
    "phase": "Module 8",
    "status": "Implemented",
    "description": (
        "Deterministic, explainable triage prioritisation and conditional "
        "corrective-action engine combining findings from Modules 4–7 with "
        "append-only inspector feedback audit history."
    ),
    "package_path": "modules/risk_assessment/",
}


__all__ = [
    "MODULE_METADATA",
    "PRIORITY_CATEGORIES",
    "PRIORITY_RANK",
    "RiskAssessmentError",
    "RiskAssessmentReport",
    "RiskAuditEntry",
    "RiskCandidateInput",
    "RiskFinding",
    "RiskFrameworkConfig",
    "VALID_ACTION_STATUSES",
    "VALID_VERIFICATION_STATES",
    "apply_inspector_feedback",
    "assess_inspection_risks",
    "from_distance_assessment",
    "from_missing_sign_finding",
    "from_obstruction_assessment",
    "from_visibility_assessment",
    "load_risk_audit_history",
    "load_risk_framework",
    "score_risk_candidate",
]
