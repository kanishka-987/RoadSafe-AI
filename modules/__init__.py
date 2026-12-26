"""Registry of RoadSafe AI processing modules and their implementation status."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

from modules import (
    detection,
    distance_assessment,
    missing_sign,
    obstruction,
    reporting,
    risk_assessment,
    video_processing,
    visibility,
)


@dataclass(frozen=True)
class ModuleInfo:
    """Metadata describing a planned or implemented RoadSafe AI module."""

    key: str
    name: str
    phase: str
    status: str  # "Implemented", "In Progress", or "Not Implemented"
    description: str
    package_path: str


def _from_metadata(meta: Dict[str, str]) -> ModuleInfo:
    return ModuleInfo(
        key=meta["key"],
        name=meta["name"],
        phase=meta["phase"],
        status=meta["status"],
        description=meta["description"],
        package_path=meta["package_path"],
    )


MODULE_REGISTRY: Tuple[ModuleInfo, ...] = (
    ModuleInfo(
        key="foundation",
        name="Project Foundation & Environment",
        phase="Module 1",
        status="Implemented",
        description=(
            "Centralised configuration, workspace directory management, "
            "input validation, taxonomy schema, dashboard shell, and tests."
        ),
        package_path="config/, utils/, dashboard/, app.py",
    ),
    _from_metadata(detection.MODULE_METADATA),
    _from_metadata(video_processing.MODULE_METADATA),
    _from_metadata(visibility.MODULE_METADATA),
    _from_metadata(obstruction.MODULE_METADATA),
    _from_metadata(missing_sign.MODULE_METADATA),
    _from_metadata(distance_assessment.MODULE_METADATA),
    _from_metadata(risk_assessment.MODULE_METADATA),
    _from_metadata(reporting.MODULE_METADATA),
)


def get_module_registry() -> Tuple[ModuleInfo, ...]:
    """Return ordered metadata for all RoadSafe AI modules."""
    return MODULE_REGISTRY


def get_module_status_counts() -> Dict[str, int]:
    """Return counts of modules grouped by implementation status."""
    counts: Dict[str, int] = {
        "Implemented": 0,
        "In Progress": 0,
        "Not Implemented": 0,
    }
    for info in MODULE_REGISTRY:
        counts[info.status] = counts.get(info.status, 0) + 1
    return counts


__all__ = [
    "MODULE_REGISTRY",
    "ModuleInfo",
    "get_module_registry",
    "get_module_status_counts",
]
