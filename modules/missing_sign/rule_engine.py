"""Configurable road-context rule engine for expected traffic signage."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from config.settings import AppSettings, settings
from modules.detection.config_loader import read_yaml_file
from modules.missing_sign.schemas import (
    ContextRule,
    InspectorContext,
    MissingSignRulesConfig,
    RoadSegment,
    normalize_sign_code,
)


@dataclass(frozen=True)
class ExpectedSignRequirement:
    """Single expected sign derived from verified inventory or context rules."""

    sign_code: str
    sign_type: str  # "warning", "regulatory", "temporary"
    requirement_basis: str  # "verified_inventory", "sample_inventory", "context_advisory"
    rationale: str


def load_missing_sign_rules(
    rules_path: Optional[Path] = None,
    app_settings: AppSettings = settings,
) -> MissingSignRulesConfig:
    """Load configurable rules & thresholds from YAML."""
    resolved = (
        Path(rules_path)
        if rules_path is not None
        else app_settings.default_missing_sign_rules_path
    )
    if not resolved.is_file():
        return MissingSignRulesConfig()

    raw = read_yaml_file(resolved)
    thresh = raw.get("thresholds", {}) or {}
    rules_raw = raw.get("context_rules", {}) or {}

    parsed_rules: Dict[str, ContextRule] = {}
    for key, body in rules_raw.items():
        if not isinstance(body, dict):
            continue
        candidates = tuple(
            normalize_sign_code(str(s)) for s in body.get("candidate_signs", []) if str(s).strip()
        )
        if candidates:
            parsed_rules[normalize_sign_code(str(key))] = ContextRule(
                hazard_key=normalize_sign_code(str(key)),
                candidate_signs=candidates,
                sign_type=str(body.get("sign_type", "warning")).lower(),
                rationale=str(body.get("rationale", "")),
            )

    return MissingSignRulesConfig(
        jurisdiction=str(raw.get("jurisdiction", "Configurable Template")),
        min_confidence_for_observed=float(thresh.get("min_confidence_for_observed", 0.40)),
        min_frames_for_coverage=int(thresh.get("min_frames_for_coverage", 5)),
        max_poor_visibility_ratio=float(thresh.get("max_poor_visibility_ratio", 0.50)),
        max_inventory_age_days=int(thresh.get("max_inventory_age_days", 365)),
        allow_single_frame_missing_claim=bool(
            thresh.get("allow_single_frame_missing_claim", False)
        ),
        context_rules=parsed_rules,
    )


def build_expected_sign_requirements(
    segment: RoadSegment,
    rules: MissingSignRulesConfig,
    inspector_context: Optional[InspectorContext] = None,
) -> List[ExpectedSignRequirement]:
    """Combine segment inventory and optional context hazards without duplicating signs.

    Inventory records take precedence over context-rule advisories.
    """
    seen: set[str] = set()
    requirements: List[ExpectedSignRequirement] = []

    inv_basis = "sample_inventory" if segment.is_sample_data else "verified_inventory"
    for code, sign_type in segment.all_inventory_signs():
        seen.add(code)
        requirements.append(
            ExpectedSignRequirement(
                sign_code=code,
                sign_type=sign_type,
                requirement_basis=inv_basis,
                rationale=(
                    f"Listed as expected {sign_type} sign in inventory "
                    f"'{segment.inventory_source}' for segment '{segment.segment_id}'."
                ),
            )
        )

    # Expand advisory context rules from segment hazards & inspector-supplied conditions.
    context_hazards: List[str] = list(segment.known_hazards)
    if inspector_context is not None:
        context_hazards.extend(inspector_context.recorded_hazards)
        context_hazards.extend(inspector_context.temporary_conditions)

    for raw_hazard in context_hazards:
        h_key = normalize_sign_code(raw_hazard)
        rule = rules.context_rules.get(h_key)
        if rule is None:
            continue
        for code in rule.candidate_signs:
            if code in seen:
                continue
            seen.add(code)
            requirements.append(
                ExpectedSignRequirement(
                    sign_code=code,
                    sign_type=rule.sign_type,
                    requirement_basis="context_advisory",
                    rationale=(
                        f"Context rule advisory for '{h_key}': {rule.rationale} "
                        "(Confirm jurisdiction-specific requirement before citing deficiency.)"
                    ),
                )
            )

    return requirements
