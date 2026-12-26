"""Spatial and geometric relationship analysis for sign obstruction assessment.

Explicitly distinguishes:
- Nearby objects with zero overlap (NOT classified as obstructions).
- Overlapping bounding boxes (approximate overlap ratio only).
- Segmentation-mask overlap (true 2D visible-area estimate when masks exist).
- Containing background objects (flagged as depth-ambiguous for manual review).
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

from modules.obstruction.schemas import (
    CandidateObject,
    ObstructionConfig,
    SpatialRelation,
)


def _rect_area(box: Tuple[int, int, int, int]) -> int:
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def _rect_intersection(
    box_a: Tuple[int, int, int, int],
    box_b: Tuple[int, int, int, int],
) -> Tuple[int, int, int, int]:
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return (0, 0, 0, 0)
    return (ix1, iy1, ix2, iy2)


def _crossed_edges(
    sign_box: Tuple[int, int, int, int],
    obj_box: Tuple[int, int, int, int],
) -> Tuple[str, ...]:
    sx1, sy1, sx2, sy2 = sign_box
    ox1, oy1, ox2, oy2 = obj_box
    inter = _rect_intersection(sign_box, obj_box)
    if _rect_area(inter) == 0:
        return ()

    edges: List[str] = []
    if ox1 <= sx1 < ox2:
        edges.append("left")
    if ox1 < sx2 <= ox2:
        edges.append("right")
    if oy1 <= sy1 < oy2:
        edges.append("top")
    if oy1 < sy2 <= oy2:
        edges.append("bottom")
    return tuple(edges)


def _relative_position(
    sign_box: Tuple[int, int, int, int],
    obj_box: Tuple[int, int, int, int],
    overlap_ratio: float,
    is_containing: bool,
) -> str:
    if is_containing:
        return "containing"
    if overlap_ratio > 0.0:
        return "overlapping"

    scx = (sign_box[0] + sign_box[2]) / 2.0
    scy = (sign_box[1] + sign_box[3]) / 2.0
    ocx = (obj_box[0] + obj_box[2]) / 2.0
    ocy = (obj_box[1] + obj_box[3]) / 2.0
    dx = ocx - scx
    dy = ocy - scy
    if abs(dx) >= abs(dy):
        return "nearby_right" if dx >= 0 else "nearby_left"
    return "nearby_below" if dy >= 0 else "nearby_above"


def evaluate_spatial_relation(
    sign_bbox: Tuple[int, int, int, int],
    candidate: CandidateObject,
    config: ObstructionConfig,
) -> SpatialRelation:
    """Measure overlap, boundary crossing, relative position & depth ambiguity."""
    sign_area = _rect_area(sign_bbox)
    obj_area = _rect_area(candidate.bbox)

    if sign_area <= 0 or obj_area <= 0:
        return SpatialRelation(
            object_id=candidate.object_id,
            raw_label=candidate.raw_label,
            category=candidate.category,
            object_confidence=candidate.confidence,
            object_bbox=candidate.bbox,
            intersection_area=0,
            sign_overlap_ratio=0.0,
            object_iou=0.0,
            boundary_edges_crossed=(),
            relative_position="nearby_right",
            measurement_basis="bounding_box_approximation",
            is_depth_ambiguous=False,
            is_potential_obstruction=False,
        )

    # Prefer pixel-accurate mask overlap when segmentation mask is provided.
    if candidate.mask is not None and candidate.mask.ndim == 2:
        sx1, sy1, sx2, sy2 = sign_bbox
        mh, mw = candidate.mask.shape[:2]
        cx1, cy1 = max(0, min(sx1, mw)), max(0, min(sy1, mh))
        cx2, cy2 = max(cx1, min(sx2, mw)), max(cy1, min(sy2, mh))
        if cx2 > cx1 and cy2 > cy1:
            submask = candidate.mask[cy1:cy2, cx1:cx2] > 0
            inter_area = int(np.count_nonzero(submask))
            mask_total = int(np.count_nonzero(candidate.mask > 0))
            overlap_ratio = inter_area / float(max(1, sign_area))
            union_area = sign_area + mask_total - inter_area
            iou = inter_area / float(max(1, union_area))
            basis = "segmentation_mask"
        else:
            inter_area, overlap_ratio, iou = 0, 0.0, 0.0
            basis = "segmentation_mask"
    else:
        inter_box = _rect_intersection(sign_bbox, candidate.bbox)
        inter_area = _rect_area(inter_box)
        overlap_ratio = inter_area / float(sign_area)
        union_area = sign_area + obj_area - inter_area
        iou = inter_area / float(max(1, union_area))
        basis = "bounding_box_approximation"

    edges = _crossed_edges(sign_bbox, candidate.bbox) if inter_area > 0 else ()

    # Large box completely enclosing the sign may actually sit BEHIND the sign
    # (e.g., a parked bus or building wall behind a mounted signpost).
    is_containing = (
        overlap_ratio >= config.containing_ratio_uncertain
        and obj_area >= sign_area * config.containing_area_multiplier
    )
    is_depth_ambiguous = is_containing

    threshold = (
        config.sign_overlap_threshold
        if candidate.category == "other_traffic_sign"
        else config.partial_overlap_threshold
    )
    is_potential_obstruction = inter_area > 0 and overlap_ratio >= threshold

    rel_pos = _relative_position(sign_bbox, candidate.bbox, overlap_ratio, is_containing)

    return SpatialRelation(
        object_id=candidate.object_id,
        raw_label=candidate.raw_label,
        category=candidate.category,
        object_confidence=candidate.confidence,
        object_bbox=candidate.bbox,
        intersection_area=inter_area,
        sign_overlap_ratio=overlap_ratio,
        object_iou=iou,
        boundary_edges_crossed=edges,
        relative_position=rel_pos,
        measurement_basis=basis,
        is_depth_ambiguous=is_depth_ambiguous,
        is_potential_obstruction=is_potential_obstruction,
    )


def analyze_candidate_objects(
    sign_bbox: Tuple[int, int, int, int],
    candidates: Sequence[CandidateObject],
    config: ObstructionConfig,
) -> List[SpatialRelation]:
    """Evaluate all nearby/overlapping candidate objects sorted by overlap desc."""
    relations = [
        evaluate_spatial_relation(sign_bbox, cand, config)
        for cand in candidates
    ]
    relations.sort(key=lambda r: r.sign_overlap_ratio, reverse=True)
    return relations
