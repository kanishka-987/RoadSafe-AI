"""Safe traffic-sign ROI extraction from Module 2 bounding boxes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image

from modules.detection.schemas import BoundingBox
from modules.visibility.schemas import InvalidROIError, VisibilityThresholds


@dataclass(frozen=True)
class ExtractedSignROI:
    """Tight sign crop, padded context crop, and geometry metadata."""

    tight_bgr: np.ndarray
    analysis_bgr: np.ndarray
    context_bgr: np.ndarray
    bbox_original: Tuple[int, int, int, int]
    bbox_padded: Tuple[int, int, int, int]
    roi_width: int
    roi_height: int
    touches_boundary: bool
    was_upscaled: bool


def coerce_to_bgr(image: Union[np.ndarray, Image.Image, str, Path]) -> np.ndarray:
    """Load/convert an image input into a BGR NumPy array without mutating source."""
    if isinstance(image, (str, Path)):
        path = Path(image)
        if not path.is_file():
            raise InvalidROIError(f"Image file not found: '{path}'.")
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None or bgr.size == 0:
            raise InvalidROIError(f"Could not decode image file: '{path}'.")
        return bgr

    if isinstance(image, Image.Image):
        if image.width <= 0 or image.height <= 0:
            raise InvalidROIError("PIL image is empty.")
        rgb = np.asarray(image.convert("RGB"))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    if isinstance(image, np.ndarray):
        if image.size == 0 or image.ndim not in (2, 3):
            raise InvalidROIError(f"Invalid image array shape: {image.shape}.")
        if image.ndim == 2:
            return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        if image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        if image.shape[2] != 3:
            raise InvalidROIError(f"Unsupported image channels: {image.shape[2]}.")
        return image.copy()

    raise InvalidROIError(f"Unsupported image type: {type(image).__name__}.")


def normalize_for_analysis(
    crop_bgr: np.ndarray,
    thresholds: VisibilityThresholds,
) -> Tuple[np.ndarray, bool]:
    """Scale very small or oversized sign crops into a stable analysis window.

    Returns `(normalized_crop_bgr, was_upscaled)`.
    """
    h, w = crop_bgr.shape[:2]
    min_side = min(h, w)
    max_side = max(h, w)
    was_upscaled = False

    if min_side < thresholds.analysis_min_size:
        scale = thresholds.analysis_min_size / float(min_side)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        if max(new_w, new_h) > thresholds.analysis_max_size:
            cap_scale = thresholds.analysis_max_size / float(max(new_w, new_h))
            new_w = max(1, int(round(new_w * cap_scale)))
            new_h = max(1, int(round(new_h * cap_scale)))
        return cv2.resize(crop_bgr, (new_w, new_h), interpolation=cv2.INTER_CUBIC), True

    if max_side > thresholds.analysis_max_size:
        scale = thresholds.analysis_max_size / float(max_side)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        return cv2.resize(crop_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA), False

    return crop_bgr.copy(), was_upscaled


def extract_sign_roi(
    image: Union[np.ndarray, Image.Image, str, Path],
    bbox: Union[BoundingBox, Tuple[int, int, int, int]],
    thresholds: Optional[VisibilityThresholds] = None,
) -> ExtractedSignROI:
    """Validate bounding box and extract tight + padded context sign ROIs."""
    cfg = thresholds or VisibilityThresholds()
    full_bgr = coerce_to_bgr(image)
    img_h, img_w = full_bgr.shape[:2]

    if isinstance(bbox, BoundingBox):
        raw_x1, raw_y1, raw_x2, raw_y2 = bbox.as_xyxy()
    else:
        if len(bbox) != 4:
            raise InvalidROIError(f"Expected 4-element bbox (x1, y1, x2, y2); got {bbox}.")
        raw_x1, raw_y1, raw_x2, raw_y2 = (int(round(v)) for v in bbox)

    if raw_x2 <= raw_x1 or raw_y2 <= raw_y1:
        raise InvalidROIError(
            f"Degenerate bounding box ({raw_x1}, {raw_y1}, {raw_x2}, {raw_y2})."
        )

    # Reject completely out-of-image boxes; clamp partially outside boxes safely.
    if raw_x2 <= 0 or raw_y2 <= 0 or raw_x1 >= img_w or raw_y1 >= img_h:
        raise InvalidROIError(
            f"Bounding box ({raw_x1}, {raw_y1}, {raw_x2}, {raw_y2}) lies completely "
            f"outside image bounds {img_w}x{img_h}."
        )

    x1 = max(0, min(raw_x1, img_w))
    y1 = max(0, min(raw_y1, img_h))
    x2 = max(0, min(raw_x2, img_w))
    y2 = max(0, min(raw_y2, img_h))

    roi_w = x2 - x1
    roi_h = y2 - y1
    if roi_w <= 0 or roi_h <= 0:
        raise InvalidROIError(
            f"Clamped ROI ({x1}, {y1}, {x2}, {y2}) has zero area."
        )

    touches_boundary = (
        raw_x1 <= 0 or raw_y1 <= 0 or raw_x2 >= img_w or raw_y2 >= img_h
    )

    pad_x = int(round(roi_w * cfg.padding_ratio))
    pad_y = int(round(roi_h * cfg.padding_ratio))
    px1 = max(0, x1 - pad_x)
    py1 = max(0, y1 - pad_y)
    px2 = min(img_w, x2 + pad_x)
    py2 = min(img_h, y2 + pad_y)

    tight_bgr = full_bgr[y1:y2, x1:x2].copy()
    context_bgr = full_bgr[py1:py2, px1:px2].copy()
    analysis_bgr, was_upscaled = normalize_for_analysis(tight_bgr, cfg)

    return ExtractedSignROI(
        tight_bgr=tight_bgr,
        analysis_bgr=analysis_bgr,
        context_bgr=context_bgr,
        bbox_original=(x1, y1, x2, y2),
        bbox_padded=(px1, py1, px2, py2),
        roi_width=roi_w,
        roi_height=roi_h,
        touches_boundary=touches_boundary,
        was_upscaled=was_upscaled,
    )


def save_roi_crop(crop_bgr: np.ndarray, output_path: Path) -> Path:
    """Save a cropped sign ROI cleanly to disk as PNG or JPEG."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(output_path), crop_bgr)
    if not ok:
        raise RuntimeError(f"Failed to save ROI crop to '{output_path}'.")
    return output_path
