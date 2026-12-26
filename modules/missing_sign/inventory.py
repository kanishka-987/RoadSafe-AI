"""CSV/JSON road-sign inventory loading, validation, saving & freshness checks."""

from __future__ import annotations

import csv
import json
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from config.settings import AppSettings, settings
from modules.missing_sign.schemas import InventoryValidationError, RoadSegment


def _parse_list_field(raw: Any) -> Tuple[str, ...]:
    if raw is None or raw == "":
        return ()
    if isinstance(raw, (list, tuple)):
        return tuple(str(v).strip() for v in raw if str(v).strip())
    return tuple(item.strip() for item in str(raw).split(";") if item.strip())


def _parse_optional_float(raw: Any, field_name: str, low: float, high: float) -> Optional[float]:
    if raw is None or str(raw).strip() == "":
        return None
    try:
        val = float(raw)
    except ValueError as exc:
        raise InventoryValidationError(
            f"Invalid coordinate value for '{field_name}': '{raw}'."
        ) from exc
    if not (low <= val <= high):
        raise InventoryValidationError(
            f"Coordinate '{field_name}'={val} is outside [{low}, {high}]."
        )
    return val


def _parse_bool(raw: Any) -> bool:
    if isinstance(raw, bool):
        return raw
    return str(raw).strip().lower() in ("true", "1", "yes", "y")


def _validate_segment_dict(data: Dict[str, Any]) -> RoadSegment:
    segment_id = str(data.get("segment_id", "")).strip()
    road_name = str(data.get("road_name", "")).strip()
    if not segment_id:
        raise InventoryValidationError("Inventory record missing required 'segment_id'.")
    if not road_name:
        raise InventoryValidationError(
            f"Segment '{segment_id}' missing required 'road_name'."
        )

    date_raw = data.get("last_verification_date")
    iso_date: Optional[str] = None
    if date_raw is not None and str(date_raw).strip():
        iso_date = str(date_raw).strip()
        try:
            date.fromisoformat(iso_date)
        except ValueError as exc:
            raise InventoryValidationError(
                f"Segment '{segment_id}' has invalid ISO date '{iso_date}' "
                "(expected YYYY-MM-DD)."
            ) from exc

    return RoadSegment(
        segment_id=segment_id,
        road_name=road_name,
        description=str(data.get("description", "")).strip(),
        start_lat=_parse_optional_float(data.get("start_lat"), "start_lat", -90.0, 90.0),
        start_lon=_parse_optional_float(data.get("start_lon"), "start_lon", -180.0, 180.0),
        end_lat=_parse_optional_float(data.get("end_lat"), "end_lat", -90.0, 90.0),
        end_lon=_parse_optional_float(data.get("end_lon"), "end_lon", -180.0, 180.0),
        road_category=str(data.get("road_category", "Unspecified")).strip(),
        known_hazards=_parse_list_field(data.get("known_hazards")),
        expected_warning_signs=_parse_list_field(data.get("expected_warning_signs")),
        expected_regulatory_signs=_parse_list_field(data.get("expected_regulatory_signs")),
        expected_temporary_signs=_parse_list_field(data.get("expected_temporary_signs")),
        inventory_source=str(data.get("inventory_source", "UNKNOWN")).strip() or "UNKNOWN",
        last_verification_date=iso_date,
        is_sample_data=_parse_bool(data.get("is_sample_data", False)),
        notes=str(data.get("notes", "")).strip(),
    )


def _check_unique_ids(segments: Sequence[RoadSegment]) -> None:
    seen: set[str] = set()
    for seg in segments:
        if seg.segment_id in seen:
            raise InventoryValidationError(
                f"Duplicate segment_id '{seg.segment_id}' found in inventory."
            )
        seen.add(seg.segment_id)


def load_inventory_csv(path: Path) -> List[RoadSegment]:
    """Load and validate road segments from a CSV inventory file."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Inventory CSV not found: '{path}'.")
    segments: List[RoadSegment] = []
    with open(path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "segment_id" not in reader.fieldnames:
            raise InventoryValidationError(
                f"Inventory CSV '{path.name}' missing required header column 'segment_id'."
            )
        for row in reader:
            segments.append(_validate_segment_dict(row))
    _check_unique_ids(segments)
    return segments


def load_inventory_json(path: Path) -> List[RoadSegment]:
    """Load and validate road segments from a JSON inventory file."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Inventory JSON not found: '{path}'.")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise InventoryValidationError(
            f"Malformed JSON in inventory '{path.name}': {exc}"
        ) from exc

    if isinstance(payload, dict):
        raw_segments = payload.get("segments", [])
        file_is_sample = _parse_bool(
            (payload.get("metadata", {}) or {}).get("is_sample_data", False)
        )
    elif isinstance(payload, list):
        raw_segments = payload
        file_is_sample = False
    else:
        raise InventoryValidationError(
            f"Inventory JSON '{path.name}' must contain a list or a dict with 'segments'."
        )

    segments: List[RoadSegment] = []
    for entry in raw_segments:
        if not isinstance(entry, dict):
            raise InventoryValidationError("Each inventory segment must be a JSON object.")
        if file_is_sample and "is_sample_data" not in entry:
            entry = {**entry, "is_sample_data": True}
        segments.append(_validate_segment_dict(entry))

    _check_unique_ids(segments)
    return segments


def load_inventory(path: Path) -> List[RoadSegment]:
    """Load a road-sign inventory file (`.csv` or `.json`)."""
    ext = Path(path).suffix.lower()
    if ext == ".csv":
        return load_inventory_csv(path)
    if ext == ".json":
        return load_inventory_json(path)
    raise InventoryValidationError(
        f"Unsupported inventory format '{ext}'. Expected '.csv' or '.json'."
    )


def save_inventory_json(
    segments: Sequence[RoadSegment],
    output_path: Path,
    metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": metadata or {"schema_version": "1.0"},
        "segments": [s.to_dict() for s in segments],
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def save_inventory_csv(segments: Sequence[RoadSegment], output_path: Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "segment_id",
        "road_name",
        "description",
        "start_lat",
        "start_lon",
        "end_lat",
        "end_lon",
        "road_category",
        "known_hazards",
        "expected_warning_signs",
        "expected_regulatory_signs",
        "expected_temporary_signs",
        "inventory_source",
        "last_verification_date",
        "is_sample_data",
        "notes",
    ]
    with open(output_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for seg in segments:
            d = seg.to_dict()
            for list_key in (
                "known_hazards",
                "expected_warning_signs",
                "expected_regulatory_signs",
                "expected_temporary_signs",
            ):
                d[list_key] = ";".join(d[list_key])
            writer.writerow(d)
    return output_path


def list_inventory_files(app_settings: AppSettings = settings) -> List[Path]:
    """Return sorted `.csv` and `.json` inventory files in `data/inventory/`."""
    inv_dir = app_settings.inventory_data_dir
    if not inv_dir.is_dir():
        return []
    return sorted(
        p for p in inv_dir.iterdir() if p.is_file() and p.suffix.lower() in (".csv", ".json")
    )


def check_inventory_freshness(
    segment: RoadSegment,
    max_age_days: int = 365,
    reference_date: Optional[date] = None,
) -> Tuple[str, str]:
    """Return `(freshness_status, message)` for a road segment inventory record."""
    if segment.is_sample_data or "SAMPLE" in segment.inventory_source.upper():
        return (
            "sample_data",
            "Inventory record is marked as SAMPLE DATA and is not authoritative.",
        )
    if not segment.last_verification_date:
        return (
            "unknown",
            "Inventory record has no last verification date.",
        )
    try:
        verified = date.fromisoformat(segment.last_verification_date)
    except ValueError:
        return ("unknown", f"Unparseable verification date '{segment.last_verification_date}'.")

    today = reference_date or date.today()
    age_days = (today - verified).days
    if age_days < 0:
        return ("fresh", f"Verified date {verified.isoformat()} (within active period).")
    if age_days > max_age_days:
        return (
            "outdated",
            f"Inventory last verified {age_days} days ago (exceeds {max_age_days}-day limit).",
        )
    return ("fresh", f"Inventory verified {age_days} days ago (within {max_age_days}-day limit).")
