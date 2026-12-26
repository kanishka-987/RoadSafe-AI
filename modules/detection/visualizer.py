"""Bounding-box visualisation and annotated image export for RoadSafe AI."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Dict, Tuple, Union

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from modules.detection.schemas import DetectionResult, SignDetection


# RGB colour palette keyed by sign group for clear inspection readability.
GROUP_COLORS_RGB: Dict[str, Tuple[int, int, int]] = {
    "Road Geometry": (234, 88, 12),               # Deep orange
    "Road Surface & Environment": (202, 138, 4),  # Amber gold
    "Road Users & Intersections": (220, 38, 38),  # Signal red
    "Regulatory & Temporary": (37, 99, 235),      # Highway blue
    "Informatory": (22, 163, 74),                 # Emerald green
    "Unknown": (100, 116, 139),                   # Slate grey
}


def _color_for_detection(detection: SignDetection) -> Tuple[int, int, int]:
    return GROUP_COLORS_RGB.get(detection.group, GROUP_COLORS_RGB["Unknown"])


def _load_pil_image(source: Union[Image.Image, np.ndarray, bytes, str, Path]) -> Image.Image:
    """Normalise supported image sources into an RGB Pillow Image."""
    if isinstance(source, Image.Image):
        return source.convert("RGB")
    if isinstance(source, np.ndarray):
        if source.ndim == 2:
            return Image.fromarray(source).convert("RGB")
        # Assume BGR when coming from OpenCV? Callers pass RGB numpy or PIL; handle explicitly
        return Image.fromarray(source).convert("RGB")
    if isinstance(source, bytes):
        with Image.open(BytesIO(source)) as img:
            return img.convert("RGB")
    with Image.open(Path(source)) as img:
        return img.convert("RGB")


def draw_detections(
    image: Union[Image.Image, np.ndarray, bytes, str, Path],
    result: DetectionResult,
    line_width: int = 3,
    show_confidence: bool = True,
    show_small_tag: bool = True,
) -> Image.Image:
    """Draw bounding boxes and readable labels onto a copy of `image`.

    All drawn labels are clamped inside image boundaries.
    """
    canvas = _load_pil_image(image).copy()
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    img_w, img_h = canvas.size

    for det in result.detections:
        color = _color_for_detection(det)
        x1, y1, x2, y2 = det.bbox.as_xyxy()

        # Clamp defensively before drawing
        x1 = max(0, min(x1, img_w - 1))
        y1 = max(0, min(y1, img_h - 1))
        x2 = max(x1 + 1, min(x2, img_w))
        y2 = max(y1 + 1, min(y2, img_h))

        draw.rectangle([x1, y1, x2, y2], outline=color, width=max(1, line_width))

        label_parts = [det.class_name]
        if show_confidence:
            label_parts.append(f"{det.confidence * 100:.0f}%")
        if show_small_tag and det.bbox.is_small_object:
            label_parts.append("[S]")
        label = " ".join(label_parts)

        text_bbox = draw.textbbox((0, 0), label, font=font)
        text_w = text_bbox[2] - text_bbox[0]
        text_h = text_bbox[3] - text_bbox[1]
        pad_x, pad_y = 4, 3

        pill_w = text_w + pad_x * 2
        pill_h = text_h + pad_y * 2

        # Position label above box when room permits; otherwise inside top edge.
        pill_x1 = max(0, min(x1, img_w - pill_w)) if pill_w <= img_w else 0
        pill_y1 = y1 - pill_h if y1 >= pill_h else min(y1, max(0, img_h - pill_h))
        pill_x2 = min(img_w, pill_x1 + pill_w)
        pill_y2 = min(img_h, pill_y1 + pill_h)

        draw.rectangle([pill_x1, pill_y1, pill_x2, pill_y2], fill=color)
        draw.text(
            (pill_x1 + pad_x, pill_y1 + pad_y),
            label,
            fill=(255, 255, 255),
            font=font,
        )

    return canvas


def image_to_png_bytes(image: Image.Image) -> bytes:
    """Encode a Pillow image into PNG bytes for UI display or download."""
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def export_annotated_image(
    image: Union[Image.Image, np.ndarray, bytes, str, Path],
    result: DetectionResult,
    output_path: Path,
    **draw_kwargs,
) -> Path:
    """Render bounding boxes onto `image` and save to `output_path`."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    annotated = draw_detections(image, result, **draw_kwargs)
    annotated.save(output_path)
    return output_path
