"""Indian traffic-sign class definitions for RoadSafe AI.

Taxonomy categories follow the Indian Roads Congress (IRC:67) grouping:
- Mandatory / Regulatory signs
- Cautionary / Warning signs
- Informatory signs

Note: These definitions represent the target inspection schema. Actual model
class-index mappings will be bound and evaluated when a trained detection model
is integrated in Module 2.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple


class SignCategory(str, Enum):
    """High-level Indian traffic-sign category based on IRC:67."""

    MANDATORY = "Mandatory / Regulatory"
    CAUTIONARY = "Cautionary / Warning"
    INFORMATORY = "Informatory"


@dataclass(frozen=True)
class SignClassDefinition:
    """Metadata describing a supported Indian road traffic-sign class."""

    class_id: int
    code: str
    name: str
    category: SignCategory
    irc_reference: str
    description: str
    inspection_priority: str  # "Critical", "High", or "Standard"


INDIAN_SIGN_CLASSES: Tuple[SignClassDefinition, ...] = (
    # Mandatory / Regulatory
    SignClassDefinition(
        class_id=0,
        code="STOP",
        name="Stop",
        category=SignCategory.MANDATORY,
        irc_reference="IRC:67 (M-1)",
        description="Requires drivers to come to a complete halt before entering.",
        inspection_priority="Critical",
    ),
    SignClassDefinition(
        class_id=1,
        code="GIVE_WAY",
        name="Give Way",
        category=SignCategory.MANDATORY,
        irc_reference="IRC:67 (M-2)",
        description="Directs drivers to yield right of way to cross traffic.",
        inspection_priority="Critical",
    ),
    SignClassDefinition(
        class_id=2,
        code="NO_ENTRY",
        name="No Entry",
        category=SignCategory.MANDATORY,
        irc_reference="IRC:67 (M-3)",
        description="Prohibits entry of vehicles into the marked carriageway.",
        inspection_priority="Critical",
    ),
    SignClassDefinition(
        class_id=3,
        code="NO_OVERTAKING",
        name="No Overtaking",
        category=SignCategory.MANDATORY,
        irc_reference="IRC:67 (M-16)",
        description="Prohibits vehicles from overtaking on restricted stretches.",
        inspection_priority="High",
    ),
    SignClassDefinition(
        class_id=4,
        code="SPEED_LIMIT",
        name="Speed Limit",
        category=SignCategory.MANDATORY,
        irc_reference="IRC:67 (M-26)",
        description="Indicates maximum permissible vehicular speed on a road segment.",
        inspection_priority="High",
    ),
    SignClassDefinition(
        class_id=5,
        code="NO_PARKING",
        name="No Parking",
        category=SignCategory.MANDATORY,
        irc_reference="IRC:67 (M-22)",
        description="Prohibits parking of vehicles in the designated zone.",
        inspection_priority="Standard",
    ),
    SignClassDefinition(
        class_id=6,
        code="U_TURN_PROHIBITED",
        name="U-Turn Prohibited",
        category=SignCategory.MANDATORY,
        irc_reference="IRC:67 (M-15)",
        description="Prohibits U-turn manoeuvres at the location.",
        inspection_priority="High",
    ),
    # Cautionary / Warning
    SignClassDefinition(
        class_id=7,
        code="PEDESTRIAN_CROSSING",
        name="Pedestrian Crossing",
        category=SignCategory.CAUTIONARY,
        irc_reference="IRC:67 (C-27)",
        description="Warns drivers of a zebra crossing or heavy pedestrian movement.",
        inspection_priority="Critical",
    ),
    SignClassDefinition(
        class_id=8,
        code="SCHOOL_AHEAD",
        name="School Ahead",
        category=SignCategory.CAUTIONARY,
        irc_reference="IRC:67 (C-28)",
        description="Alerts drivers to an approaching school zone requiring lower speed.",
        inspection_priority="Critical",
    ),
    SignClassDefinition(
        class_id=9,
        code="SPEED_BREAKER",
        name="Hump or Rough Road",
        category=SignCategory.CAUTIONARY,
        irc_reference="IRC:67 (C-22)",
        description="Warns drivers of speed breakers, humps, or uneven road surface.",
        inspection_priority="High",
    ),
    SignClassDefinition(
        class_id=10,
        code="SHARP_CURVE_LEFT",
        name="Left Hand Curve",
        category=SignCategory.CAUTIONARY,
        irc_reference="IRC:67 (C-2)",
        description="Warns of a sharp bend turning to the left ahead.",
        inspection_priority="High",
    ),
    SignClassDefinition(
        class_id=11,
        code="SHARP_CURVE_RIGHT",
        name="Right Hand Curve",
        category=SignCategory.CAUTIONARY,
        irc_reference="IRC:67 (C-1)",
        description="Warns of a sharp bend turning to the right ahead.",
        inspection_priority="High",
    ),
    SignClassDefinition(
        class_id=12,
        code="MEN_AT_WORK",
        name="Men at Work",
        category=SignCategory.CAUTIONARY,
        irc_reference="IRC:67 (C-29)",
        description="Warns drivers of active roadwork or maintenance ahead.",
        inspection_priority="High",
    ),
    SignClassDefinition(
        class_id=13,
        code="INTERSECTION_AHEAD",
        name="Cross Road Ahead",
        category=SignCategory.CAUTIONARY,
        irc_reference="IRC:67 (C-13)",
        description="Indicates an approaching road junction or cross intersection.",
        inspection_priority="High",
    ),
    SignClassDefinition(
        class_id=14,
        code="RAILWAY_CROSSING",
        name="Level Crossing Ahead",
        category=SignCategory.CAUTIONARY,
        irc_reference="IRC:67 (C-39/C-40)",
        description="Warns drivers of a guarded or unguarded railway crossing ahead.",
        inspection_priority="Critical",
    ),
    # Informatory
    SignClassDefinition(
        class_id=15,
        code="HOSPITAL",
        name="Hospital",
        category=SignCategory.INFORMATORY,
        irc_reference="IRC:67 (I-10)",
        description="Indicates the presence of a hospital or medical facility nearby.",
        inspection_priority="Standard",
    ),
    SignClassDefinition(
        class_id=16,
        code="PARKING",
        name="Parking",
        category=SignCategory.INFORMATORY,
        irc_reference="IRC:67 (I-15)",
        description="Identifies a designated vehicle parking area.",
        inspection_priority="Standard",
    ),
    SignClassDefinition(
        class_id=17,
        code="DIRECTION_BOARD",
        name="Direction / Destination Sign",
        category=SignCategory.INFORMATORY,
        irc_reference="IRC:67 (I-1/I-2)",
        description="Provides route guidance and destination distances to road users.",
        inspection_priority="Standard",
    ),
)

_BY_ID: Dict[int, SignClassDefinition] = {
    sign.class_id: sign for sign in INDIAN_SIGN_CLASSES
}
_BY_CODE: Dict[str, SignClassDefinition] = {
    sign.code: sign for sign in INDIAN_SIGN_CLASSES
}


def get_all_sign_classes() -> Tuple[SignClassDefinition, ...]:
    """Return all configured Indian traffic-sign class definitions."""
    return INDIAN_SIGN_CLASSES


def get_class_names() -> List[str]:
    """Return human-readable names for all configured traffic-sign classes."""
    return [sign.name for sign in INDIAN_SIGN_CLASSES]


def get_class_by_id(class_id: int) -> Optional[SignClassDefinition]:
    """Look up a traffic-sign class definition by its numeric ID."""
    return _BY_ID.get(class_id)


def get_class_by_code(code: str) -> Optional[SignClassDefinition]:
    """Look up a traffic-sign class definition by its canonical code."""
    return _BY_CODE.get(code.strip().upper())


def get_classes_by_category(category: SignCategory) -> List[SignClassDefinition]:
    """Return all traffic-sign definitions belonging to a given category."""
    return [sign for sign in INDIAN_SIGN_CLASSES if sign.category == category]


def get_category_summary() -> Dict[str, int]:
    """Return a count of configured sign classes per IRC:67 category."""
    summary: Dict[str, int] = {category.value: 0 for category in SignCategory}
    for sign in INDIAN_SIGN_CLASSES:
        summary[sign.category.value] += 1
    return summary
