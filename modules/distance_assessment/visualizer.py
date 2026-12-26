"""Top-down geometric distance diagram renderer for Module 7 evidence."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from PIL import Image, ImageDraw, ImageFont

from modules.distance_assessment.schemas import DistanceAssessmentResult


_STATUS_COLOR = {
    "Adequate under configured reference": (22, 163, 74),
    "Potentially inadequate": (220, 38, 38),
    "Insufficient measurement data": (100, 116, 139),
    "Requires manual verification": (217, 119, 6),
}


def render_distance_schematic(
    result: DistanceAssessmentResult,
    width: int = 760,
    height: int = 240,
) -> Image.Image:
    """Render an annotated linear placement diagram (Sign -> Hazard) with uncertainty."""
    img = Image.new("RGB", (width, height), (248, 250, 252))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    accent = _STATUS_COLOR.get(result.adequacy_assessment, (37, 99, 235))

    # Header bar
    draw.rectangle([0, 0, width, 38], fill=(15, 23, 42))
    draw.text(
        (14, 12),
        f"RoadSafe AI Distance Schematic | Method: {result.measurement.method} | {result.adequacy_assessment}",
        fill=(255, 255, 255),
        font=font,
    )

    # Road centerline band
    road_y = 128
    draw.rectangle([40, road_y - 26, width - 40, road_y + 26], fill=(51, 65, 85))
    for dx in range(55, width - 55, 36):
        draw.rectangle([dx, road_y - 2, dx + 18, road_y + 2], fill=(226, 232, 240))

    sign_x = 130
    haz_x = width - 130

    # Sign marker
    draw.ellipse([sign_x - 16, road_y - 16, sign_x + 16, road_y + 16], fill=(37, 99, 235), outline=(255, 255, 255), width=2)
    draw.text((sign_x - 24, road_y + 34), f"SIGN\n{result.sign_id}", fill=(15, 23, 42), font=font)

    # Hazard marker
    draw.polygon(
        [(haz_x, road_y - 18), (haz_x - 18, road_y + 14), (haz_x + 18, road_y + 14)],
        fill=(234, 88, 12),
        outline=(255, 255, 255),
    )
    draw.text((haz_x - 26, road_y + 34), f"HAZARD\n{result.hazard_id or 'Unmatched'}", fill=(15, 23, 42), font=font)

    # Distance dimension line above road
    line_y = 78
    draw.line([(sign_x, line_y), (haz_x, line_y)], fill=accent, width=3)
    draw.line([(sign_x, line_y - 8), (sign_x, road_y - 18)], fill=accent, width=2)
    draw.line([(haz_x, line_y - 8), (haz_x, road_y - 20)], fill=accent, width=2)

    if result.measurement.distance_value is not None:
        unc_str = (
            f" ± {result.measurement.uncertainty_value:.2f}"
            if result.measurement.uncertainty_value is not None
            else ""
        )
        dim_label = f"{result.measurement.distance_value:.2f}{unc_str} {result.measurement.units} ({result.measurement.measurement_type})"
    else:
        dim_label = "Distance unavailable"

    tb = draw.textbbox((0, 0), dim_label, font=font)
    tw = tb[2] - tb[0]
    mid_x = (sign_x + haz_x) // 2
    draw.rectangle([mid_x - tw // 2 - 8, line_y - 22, mid_x + tw // 2 + 8, line_y - 4], fill=accent)
    draw.text((mid_x - tw // 2, line_y - 18), dim_label, fill=(255, 255, 255), font=font)

    # Footer summary
    draw.text((14, height - 42), f"Reference: {result.reference_requirement}", fill=(30, 41, 59), font=font)
    draw.text((14, height - 24), f"Calibration: {result.measurement.calibration_status}", fill=(71, 85, 105), font=font)
    return img


def save_distance_schematic(
    result: DistanceAssessmentResult,
    output_path: Path,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img = render_distance_schematic(result)
    img.save(output_path)
    return output_path
