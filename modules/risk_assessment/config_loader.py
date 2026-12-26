"""Configuration loader for Module 8 risk prioritisation framework."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from config.settings import AppSettings, settings
from modules.detection.config_loader import read_yaml_file
from modules.risk_assessment.schemas import RiskFrameworkConfig


def load_risk_framework(
    config_path: Optional[Path] = None,
    app_settings: AppSettings = settings,
) -> RiskFrameworkConfig:
    """Load deterministic scoring weights & recommendations from YAML."""
    resolved = (
        Path(config_path)
        if config_path is not None
        else app_settings.default_risk_config_path
    )
    if not resolved.is_file():
        return RiskFrameworkConfig()

    raw = read_yaml_file(resolved)
    thresholds = raw.get("priority_thresholds", {}) or {}
    return RiskFrameworkConfig(
        framework_version=str(raw.get("framework_version", "1.0")),
        category_base_severity={
            str(k): float(v) for k, v in (raw.get("category_base_severity", {}) or {}).items()
        },
        visibility_impact_bonus={
            str(k): float(v) for k, v in (raw.get("visibility_impact_bonus", {}) or {}).items()
        },
        hazard_context_bonus={
            str(k): float(v) for k, v in (raw.get("hazard_context_bonus", {}) or {}).items()
        },
        evidence_quality_multiplier={
            str(k): float(v)
            for k, v in (raw.get("evidence_quality_multiplier", {}) or {}).items()
        },
        min_evidence_reliability=float(raw.get("min_evidence_reliability", 0.35)),
        threshold_critical=float(thresholds.get("critical", 80.0)),
        threshold_high=float(thresholds.get("high", 60.0)),
        threshold_medium=float(thresholds.get("medium", 38.0)),
        recommendations={
            str(k): str(v) for k, v in (raw.get("recommendations", {}) or {}).items()
        },
    )
