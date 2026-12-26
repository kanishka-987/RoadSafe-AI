"""Annotated visual evidence renderer for Module 5 obstruction assessments."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from modules.obstruction.schemas import SignObstructionAssessment


_STATUS_COLORS_RGB = {
    "no_obstruction_detected": (22, 163, 74),   # Green
    "partial_obstruction": (234, 88, 12),       # Orange
    "substantial_obstruction": (220, 38, 38),   # Red
    "uncertain": (202, 138, 4),                 # Amber
}


def render_obstruction_evidence(
    image_bgr: np.ndarray,
    assessment: SignObstructionAssessment,
    vegetation_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Render sign box, candidate objects, overlap/foliage overlay & status HUD.

    Preserves the original `image_bgr` unchanged.
    """
    canvas_bgr = image_bgr.copy()

    # Semi-transparent vegetation mask overlay strictly inside padded region.
    if vegetation_mask is not None and vegetation_mask.shape[:2] == canvas_bgr.shape[:2]:
        active = vegetation_mask > 0
        if np.any(active):
            overlay = canvas_bgr.copy()
            overlay[active] = (40, 210, 40)  # Bright green highlight in BGR
            canvas_bgr = cv2.addWeighted(overlay, 0.35, canvas_bgr, 0.65, 0)

    pil = Image.fromarray(cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    font = ImageFont.load_default()
    img_w, img_h = pil.size

    # Draw candidate object boxes (muted slate if nearby-only, red if overlapping).
    for rel in assessment.spatial_relations:
        ox1, oy1, ox2, oy2 = rel.object_bbox
        if rel.is_potential_obstruction:
            color = (220, 38, 38) if not rel.is_depth_ambiguous else (202, 138, 4)
            tag = f"{rel.category} ({rel.sign_overlap_ratio*100:.0f}%)"
            width = 2
        else:
            color = (100, 116, 139)
            tag = f"{rel.raw_label} [nearby]"
            width = 1
        draw.rectangle([ox1, oy1, ox2, oy2], outline=color, width=width)
        tb = draw.textbbox((0, 0), tag, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        tx = max(0, min(ox1, img_w - tw - 4))
        ty = max(0, min(oy2 + 2, img_h - th - 4))
        draw.rectangle([tx, ty, tx + tw + 4, ty + th + 4], fill=color)
        draw.text((tx + 2, ty + 2), tag, fill=(255, 255, 255), font=font)

    # Draw primary sign box
    sign_color = _STATUS_COLORS_RGB.get(assessment.status, (37, 99, 235))
    sx1, sy1, sx2, sy2 = assessment.sign_bbox
    draw.rectangle([sx1, sy1, sx2, sy2], outline=sign_color, width=3)

    # Status HUD pill at top-left
    hud = (
        f"{assessment.class_name} | {assessment.status} | "
        f"cat: {assessment.obstruction_category} | "
        f"overlap: {assessment.estimated_overlap_ratio*100:.1f}%"
    )
    hb = draw.textbbox((0, 0), hud, font=font)
    hw, hh = hb[2] - hb[0], hb[3] - hb[1]
    draw.rectangle([4, 4, min(img_w - 1, hw + 14), hh + 12], fill=(15, 23, 42))
    draw.text((9, 8), hud, fill=(255, 255, 255), font=font)

    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def save_obstruction_evidence(
    image_bgr: np.ndarray,
    assessment: SignObstructionAssessment,
    output_path: Path,
    vegetation_mask: Optional[np.ndarray] = None,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rendered = render_obstruction_evidence(image_bgr, assessment, vegetation_mask)
    ok = cv2.imwrite(str(output_path), rendered)
    if not ok:
        raise RuntimeError(f"Failed to save obstruction evidence to '{output_path}'.")
    return output_path
