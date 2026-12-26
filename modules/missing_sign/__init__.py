"""Road-context-based missing sign intelligence (Module 6).

Compares expected road-segment signage (from authoritative CSV/JSON inventory
and configurable jurisdiction-aware context rules) against deduplicated
multi-frame detection evidence while enforcing coverage, confidence, and
inventory-freshness safeguards. Preserves append-only inspector verification.
"""

from modules.missing_sign.analyzer import (
    assess_missing_signs,
    extract_observations_from_video_result,
)
from modules.missing_sign.inventory import (
    check_inventory_freshness,
    list_inventory_files,
    load_inventory,
    load_inventory_csv,
    load_inventory_json,
    save_inventory_csv,
    save_inventory_json,
)
from modules.missing_sign.rule_engine import (
    ExpectedSignRequirement,
    build_expected_sign_requirements,
    load_missing_sign_rules,
)
from modules.missing_sign.schemas import (
    ContextRule,
    CoverageSummary,
    InspectorContext,
    InventoryValidationError,
    MissingSignError,
    MissingSignFinding,
    MissingSignReport,
    MissingSignRulesConfig,
    ObservedSignEvidence,
    RoadSegment,
    VALID_OBSERVED_STATUSES,
    VALID_VERIFICATION_STATUSES,
    VerificationHistoryEntry,
    normalize_sign_code,
)
from modules.missing_sign.verification import (
    load_verification_history,
    record_verification_decision,
)


MODULE_METADATA = {
    "key": "missing_sign",
    "name": "Missing Sign Inventory Check",
    "phase": "Module 6",
    "status": "Implemented",
    "description": (
        "CSV/JSON road inventory manager, configurable context rule engine, "
        "multi-frame coverage/freshness verifier, and append-only inspector "
        "verification workflow. Sample templates are clearly labelled."
    ),
    "package_path": "modules/missing_sign/",
}


__all__ = [
    "ContextRule",
    "CoverageSummary",
    "ExpectedSignRequirement",
    "InspectorContext",
    "InventoryValidationError",
    "MODULE_METADATA",
    "MissingSignError",
    "MissingSignFinding",
    "MissingSignReport",
    "MissingSignRulesConfig",
    "ObservedSignEvidence",
    "RoadSegment",
    "VALID_OBSERVED_STATUSES",
    "VALID_VERIFICATION_STATUSES",
    "VerificationHistoryEntry",
    "assess_missing_signs",
    "build_expected_sign_requirements",
    "check_inventory_freshness",
    "extract_observations_from_video_result",
    "list_inventory_files",
    "load_inventory",
    "load_inventory_csv",
    "load_inventory_json",
    "load_missing_sign_rules",
    "load_verification_history",
    "normalize_sign_code",
    "record_verification_decision",
    "save_inventory_csv",
    "save_inventory_json",
]
