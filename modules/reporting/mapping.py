"""Geographical mapping data preparation & PyDeck rendering (Module 10).

Strict honesty rule: Uses ONLY real GPS coordinates recorded in inspection data.
NEVER invents or infers geographical coordinates from images. Records without
GPS coordinates are explicitly separated and labelled 'Location not available'.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from modules.reporting.storage import StoredInspectionRecord


_PRIORITY_COLOR_RGBA = {
    "Critical inspection priority": [220, 38, 38, 220],
    "High inspection priority": [234, 88, 12, 220],
    "Medium inspection priority": [202, 138, 4, 210],
    "Low inspection priority": [22, 163, 74, 210],
    "Insufficient evidence": [100, 116, 139, 190],
}


def extract_map_records(
    records: Sequence[StoredInspectionRecord],
    date_from: str = "",
    date_to: str = "",
    segment_filter: str = "",
    category_filter: str = "",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[StoredInspectionRecord]]:
    """Separate records with valid GPS coordinates from those without.

    Returns:
        `(point_features, segment_lines, records_without_gps)`
    """
    points: List[Dict[str, Any]] = []
    lines: List[Dict[str, Any]] = []
    without_gps: List[StoredInspectionRecord] = []

    for rec in records:
        if date_from and rec.inspection_date < date_from:
            continue
        if date_to and rec.inspection_date > date_to:
            continue
        if segment_filter and rec.segment_id != segment_filter:
            continue
        if category_filter and category_filter not in rec.deficiency_category_counts:
            continue

        gps = rec.module_outputs.get("gps", {}) if isinstance(rec.module_outputs, dict) else {}
        lat = gps.get("lat") if isinstance(gps, dict) else None
        lon = gps.get("lon") if isinstance(gps, dict) else None

        if lat is None or lon is None:
            without_gps.append(rec)
            continue

        try:
            f_lat, f_lon = float(lat), float(lon)
            if not (-90.0 <= f_lat <= 90.0 and -180.0 <= f_lon <= 180.0):
                without_gps.append(rec)
                continue
        except (TypeError, ValueError):
            without_gps.append(rec)
            continue

        top_priority = next(
            (
                p
                for p in (
                    "Critical inspection priority",
                    "High inspection priority",
                    "Medium inspection priority",
                    "Low inspection priority",
                    "Insufficient evidence",
                )
                if rec.priority_counts.get(p, 0) > 0
            ),
            "Low inspection priority" if rec.potential_deficiencies == 0 else "Insufficient evidence",
        )
        points.append(
            {
                "inspection_id": rec.inspection_id,
                "road_name": rec.road_name,
                "segment_id": rec.segment_id,
                "inspection_date": rec.inspection_date,
                "lat": f_lat,
                "lon": f_lon,
                "deficiencies": rec.potential_deficiencies,
                "priority": top_priority,
                "color": _PRIORITY_COLOR_RGBA.get(top_priority, [37, 99, 235, 200]),
                "tooltip": (
                    f"{rec.inspection_id} | {rec.road_name} ({rec.segment_id}) | "
                    f"{rec.inspection_date} | Deficiencies: {rec.potential_deficiencies} | "
                    f"Priority: {top_priority}"
                ),
            }
        )

        end_lat = gps.get("end_lat")
        end_lon = gps.get("end_lon")
        if end_lat is not None and end_lon is not None:
            try:
                e_lat, e_lon = float(end_lat), float(end_lon)
                if -90.0 <= e_lat <= 90.0 and -180.0 <= e_lon <= 180.0:
                    lines.append(
                        {
                            "segment_id": rec.segment_id,
                            "road_name": rec.road_name,
                            "start_lon": f_lon,
                            "start_lat": f_lat,
                            "end_lon": e_lon,
                            "end_lat": e_lat,
                            "color": _PRIORITY_COLOR_RGBA.get(top_priority, [37, 99, 235, 200]),
                        }
                    )
            except (TypeError, ValueError):
                pass

    return points, lines, without_gps


def build_pydeck_map(
    points: List[Dict[str, Any]],
    lines: List[Dict[str, Any]],
):
    """Build an interactive PyDeck map centered on actual inspection GPS points."""
    import pydeck as pdk

    avg_lat = sum(p["lat"] for p in points) / float(len(points))
    avg_lon = sum(p["lon"] for p in points) / float(len(points))

    layers = []
    if lines:
        layers.append(
            pdk.Layer(
                "LineLayer",
                data=lines,
                get_source_position="[start_lon, start_lat]",
                get_target_position="[end_lon, end_lat]",
                get_color="color",
                get_width=5,
                pickable=True,
            )
        )
    layers.append(
        pdk.Layer(
            "ScatterplotLayer",
            data=points,
            get_position="[lon, lat]",
            get_fill_color="color",
            get_radius=120,
            radius_min_pixels=6,
            radius_max_pixels=20,
            pickable=True,
        )
    )
    view = pdk.ViewState(latitude=avg_lat, longitude=avg_lon, zoom=12, pitch=0)
    return pdk.Deck(
        layers=layers,
        initial_view_state=view,
        tooltip={"text": "{tooltip}"},
    )
