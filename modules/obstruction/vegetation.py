"""Vegetation/foliage pixel-mask intrusion detection for traffic signs.

Combines HSV green hue/saturation/value filtering with Excess Green Index
(ExG = 2G - R - B) agreement, plus optional outer-border connectivity so green
paint on an unobstructed sign is not falsely flagged as encroaching foliage.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np

from modules.obstruction.schemas import ObstructionConfig, VegetationAnalysisResult


def compute_vegetation_mask(
    bgr_image: np.ndarray,
    config: ObstructionConfig,
) -> np.ndarray:
    """Return a uint8 binary mask (0/255) of likely green vegetation pixels."""
    hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
    lower = np.array(
        [config.hsv_hue_min, config.hsv_sat_min, config.hsv_val_min], dtype=np.uint8
    )
    upper = np.array([config.hsv_hue_max, 255, 255], dtype=np.uint8)
    hsv_mask = cv2.inRange(hsv, lower, upper)

    b = bgr_image[:, :, 0].astype(np.float32)
    g = bgr_image[:, :, 1].astype(np.float32)
    r = bgr_image[:, :, 2].astype(np.float32)
    exg = 2.0 * g - r - b
    exg_mask = (exg >= config.exg_min_threshold).astype(np.uint8) * 255

    combined = cv2.bitwise_and(hsv_mask, exg_mask)
    kernel = np.ones((3, 3), dtype=np.uint8)
    cleaned = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)
    return cleaned


def analyze_vegetation_occlusion(
    image_bgr: np.ndarray,
    sign_bbox: Tuple[int, int, int, int],
    config: ObstructionConfig,
    class_name: str = "",
) -> Tuple[VegetationAnalysisResult, Optional[np.ndarray]]:
    """Measure foliage mask intrusion inside `sign_bbox`.

    Returns:
        `(VegetationAnalysisResult, full_image_foliage_mask_or_None)`
    """
    if not config.veg_enabled:
        return (
            VegetationAnalysisResult(
                foliage_overlap_ratio=0.0,
                estimated_visible_ratio=1.0,
                crosses_boundary=False,
                boundary_edges_crossed=(),
                is_potential_obstruction=False,
                note="Vegetation check disabled by configuration.",
            ),
            None,
        )

    lower_cls = class_name.strip().lower()
    if config.skip_informatory_green_signs and any(
        tok in lower_cls for tok in ("direction", "destination", "expressway")
    ):
        return (
            VegetationAnalysisResult(
                foliage_overlap_ratio=0.0,
                estimated_visible_ratio=1.0,
                crosses_boundary=False,
                boundary_edges_crossed=(),
                is_potential_obstruction=False,
                note="Skipped HSV green-foliage heuristic on green-background informatory sign.",
            ),
            None,
        )

    img_h, img_w = image_bgr.shape[:2]
    sx1, sy1, sx2, sy2 = (
        max(0, min(sign_bbox[0], img_w)),
        max(0, min(sign_bbox[1], img_h)),
        max(0, min(sign_bbox[2], img_w)),
        max(0, min(sign_bbox[3], img_h)),
    )
    if sx2 <= sx1 or sy2 <= sy1:
        return (
            VegetationAnalysisResult(
                foliage_overlap_ratio=0.0,
                estimated_visible_ratio=1.0,
                crosses_boundary=False,
                boundary_edges_crossed=(),
                is_potential_obstruction=False,
                note="Invalid or empty sign bounding box.",
            ),
            None,
        )

    roi_w = sx2 - sx1
    roi_h = sy2 - sy1
    pad_x = max(4, int(round(roi_w * config.context_padding_ratio)))
    pad_y = max(4, int(round(roi_h * config.context_padding_ratio)))
    px1, py1 = max(0, sx1 - pad_x), max(0, sy1 - pad_y)
    px2, py2 = min(img_w, sx2 + pad_x), min(img_h, sy2 + pad_y)

    # Compute mask strictly on padded context window for CPU efficiency.
    ctx_bgr = image_bgr[py1:py2, px1:px2]
    ctx_mask = compute_vegetation_mask(ctx_bgr, config)

    # Map sign ROI coordinates into context window coordinates.
    rx1, ry1 = sx1 - px1, sy1 - py1
    rx2, ry2 = sx2 - px1, sy2 - py1
    inner_mask = ctx_mask[ry1:ry2, rx1:rx2]
    sign_pixels = max(1, inner_mask.size)
    inner_veg_pixels = int(np.count_nonzero(inner_mask))
    foliage_ratio = inner_veg_pixels / float(sign_pixels)

    # Check which sign boundary edges contain vegetation pixels AND verify
    # whether exterior foliage borders the sign (branch crossing into sign).
    edges: List[str] = []
    edge_band = max(2, min(4, min(roi_w, roi_h) // 10))
    if np.any(inner_mask[:, :edge_band] > 0) and (rx1 == 0 or np.any(ctx_mask[ry1:ry2, :rx1] > 0)):
        edges.append("left")
    if np.any(inner_mask[:, -edge_band:] > 0) and (rx2 == ctx_mask.shape[1] or np.any(ctx_mask[ry1:ry2, rx2:] > 0)):
        edges.append("right")
    if np.any(inner_mask[:edge_band, :] > 0) and (ry1 == 0 or np.any(ctx_mask[:ry1, rx1:rx2] > 0)):
        edges.append("top")
    if np.any(inner_mask[-edge_band:, :] > 0) and (ry2 == ctx_mask.shape[0] or np.any(ctx_mask[ry2:, rx1:rx2] > 0)):
        edges.append("bottom")

    crosses_boundary = len(edges) > 0
    meets_ratio = foliage_ratio >= config.veg_min_overlap_ratio
    is_potential = meets_ratio and (crosses_boundary or not config.veg_require_boundary_crossing)

    # Project mask back onto full-image frame shape only when relevant (for evidence rendering).
    full_mask: Optional[np.ndarray] = None
    if inner_veg_pixels > 0:
        full_mask = np.zeros((img_h, img_w), dtype=np.uint8)
        full_mask[py1:py2, px1:px2] = ctx_mask

    note = ""
    if meets_ratio and not crosses_boundary and config.veg_require_boundary_crossing:
        note = (
            "Green pixels detected inside sign region without exterior foliage crossing "
            "the boundary; suppressed to avoid flagging green sign content."
        )
    elif is_potential:
        note = (
            f"HSV+ExG vegetation mask overlaps {foliage_ratio * 100:.1f}% of the sign ROI "
            f"(crossing edge(s): {', '.join(edges) or 'interior'})."
        )

    return (
        VegetationAnalysisResult(
            foliage_overlap_ratio=foliage_ratio,
            estimated_visible_ratio=max(0.0, 1.0 - foliage_ratio),
            crosses_boundary=crosses_boundary,
            boundary_edges_crossed=tuple(edges),
            is_potential_obstruction=is_potential,
            note=note,
        ),
        full_mask,
    )
