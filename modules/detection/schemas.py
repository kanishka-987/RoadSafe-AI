"""Structured data schemas and exceptions for RoadSafe AI sign detection.

All downstream modules (video processing, visibility, obstruction, missing-sign,
distance, risk prioritisation, and reporting) should consume `SignDetection` and
`DetectionResult` instances so the interface stays stable across versions.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd


class DetectionError(Exception):
    """Base exception for errors raised by the traffic-sign detection module."""


class ModelNotFoundError(DetectionError):
    """Raised when configured model weights do not exist on disk."""


class IncompatibleModelError(DetectionError):
    """Raised when model weights are incompatible (e.g., generic COCO weights)."""


class InvalidImageError(DetectionError):
    """Raised when an image input cannot be decoded or has invalid dimensions."""


def utc_timestamp_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True)
class BoundingBox:
    """Pixel-space bounding box guaranteed to lie within image boundaries."""

    x1: int
    y1: int
    x2: int
    y2: int
    image_width: int
    image_height: int
    small_object_threshold: float = 0.01

    def __post_init__(self) -> None:
        if self.image_width <= 0 or self.image_height <= 0:
            raise ValueError(
                f"Invalid image dimensions: {self.image_width}x{self.image_height}."
            )
        if not (0 <= self.x1 < self.x2 <= self.image_width):
            raise ValueError(
                f"Bounding box x-coordinates ({self.x1}, {self.x2}) are outside "
                f"[0, {self.image_width}] or degenerate."
            )
        if not (0 <= self.y1 < self.y2 <= self.image_height):
            raise ValueError(
                f"Bounding box y-coordinates ({self.y1}, {self.y2}) are outside "
                f"[0, {self.image_height}] or degenerate."
            )

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def area_ratio(self) -> float:
        return self.area / float(self.image_width * self.image_height)

    @property
    def is_small_object(self) -> bool:
        """Flag signs covering less than the configured fraction of image area."""
        return self.area_ratio < self.small_object_threshold

    @property
    def center_x(self) -> int:
        return (self.x1 + self.x2) // 2

    @property
    def center_y(self) -> int:
        return (self.y1 + self.y2) // 2

    @property
    def size_band(self) -> str:
        """Image-space pixel-size category (NOT a real-world metric distance)."""
        if self.area_ratio < 0.0015:
            return "Distant / Small (image-space)"
        if self.area_ratio < 0.0040:
            return "Medium (image-space)"
        return "Nearby / Large (image-space)"

    def as_xyxy(self) -> Tuple[int, int, int, int]:
        return (self.x1, self.y1, self.x2, self.y2)

    def as_yolo_normalized(self) -> Tuple[float, float, float, float]:
        """Return `(x_center, y_center, width, height)` normalized to `[0, 1]`."""
        cx = ((self.x1 + self.x2) / 2.0) / self.image_width
        cy = ((self.y1 + self.y2) / 2.0) / self.image_height
        nw = self.width / float(self.image_width)
        nh = self.height / float(self.image_height)
        return (round(cx, 6), round(cy, 6), round(nw, 6), round(nh, 6))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "x1": self.x1,
            "y1": self.y1,
            "x2": self.x2,
            "y2": self.y2,
            "width": self.width,
            "height": self.height,
            "center_x": self.center_x,
            "center_y": self.center_y,
            "area": self.area,
            "area_ratio": round(self.area_ratio, 6),
            "is_small_object": self.is_small_object,
            "size_band": self.size_band,
        }


def clip_bbox(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    image_width: int,
    image_height: int,
    small_object_threshold: float = 0.01,
) -> Optional[BoundingBox]:
    """Clamp floating-point xyxy coordinates inside image bounds.

    Returns `None` if the resulting box is degenerate (zero/negative area).
    """
    if image_width <= 0 or image_height <= 0:
        return None
    cx1 = max(0, min(int(round(x1)), image_width))
    cy1 = max(0, min(int(round(y1)), image_height))
    cx2 = max(0, min(int(round(x2)), image_width))
    cy2 = max(0, min(int(round(y2)), image_height))
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    return BoundingBox(
        x1=cx1,
        y1=cy1,
        x2=cx2,
        y2=cy2,
        image_width=image_width,
        image_height=image_height,
        small_object_threshold=small_object_threshold,
    )


@dataclass(frozen=True)
class SignClassMeta:
    """Metadata describing a single class in the active detection profile."""

    class_id: int
    code: str
    name: str
    group: str
    irc_reference: str
    priority: str = "High"


@dataclass(frozen=True)
class SignDetection:
    """Single traffic-sign detection returned by `TrafficSignDetector`."""

    detection_id: str
    class_id: int
    class_name: str
    confidence: float
    bbox: BoundingBox
    image_id: str
    timestamp: str
    group: str = "Unknown"
    raw_model_class: str = ""
    priority: str = "High"
    device: str = "cpu"

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serialisable dictionary for module integration/export."""
        return {
            "detection_id": self.detection_id,
            "class_id": self.class_id,
            "class_name": self.class_name,
            "raw_model_class": self.raw_model_class or self.class_name,
            "group": self.group,
            "priority": self.priority,
            "confidence": round(float(self.confidence), 4),
            "bbox": self.bbox.to_dict(),
            "image_id": self.image_id,
            "timestamp": self.timestamp,
            "device": self.device,
        }

    def to_flat_row(self) -> Dict[str, Any]:
        """Return a flat tabular row suitable for CSV / Pandas DataFrame export."""
        return {
            "detection_id": self.detection_id,
            "image_id": self.image_id,
            "class_id": self.class_id,
            "class_name": self.class_name,
            "group": self.group,
            "priority": self.priority,
            "confidence": round(float(self.confidence), 4),
            "x1": self.bbox.x1,
            "y1": self.bbox.y1,
            "x2": self.bbox.x2,
            "y2": self.bbox.y2,
            "width": self.bbox.width,
            "height": self.bbox.height,
            "center_x": self.bbox.center_x,
            "center_y": self.bbox.center_y,
            "area_ratio": round(self.bbox.area_ratio, 6),
            "is_small_object": self.bbox.is_small_object,
            "size_band": self.bbox.size_band,
            "detection_status": (
                "Possible small or distant sign; manual verification recommended."
                if (self.bbox.is_small_object or self.bbox.area_ratio < 0.0040)
                else "Sign detected."
            ),
            "device": self.device,
            "timestamp": self.timestamp,
        }


@dataclass
class DetectionResult:
    """Complete detection output for a single image or video frame."""

    image_id: str
    image_width: int
    image_height: int
    detections: List[SignDetection] = field(default_factory=list)
    timestamp: str = field(default_factory=utc_timestamp_iso)
    model_path: str = ""
    device: str = "cpu"
    confidence_threshold: float = 0.35
    iou_threshold: float = 0.45
    image_size: int = 640
    inference_time_ms: float = 0.0
    warnings: List[str] = field(default_factory=list)

    @property
    def count(self) -> int:
        return len(self.detections)

    def small_object_count(self) -> int:
        return sum(1 for det in self.detections if det.bbox.is_small_object)

    def class_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for det in self.detections:
            counts[det.class_name] = counts.get(det.class_name, 0) + 1
        return counts

    def filter_by_confidence(self, min_confidence: float) -> "DetectionResult":
        """Return a new `DetectionResult` containing only detections >= threshold."""
        if not (0.0 <= min_confidence <= 1.0):
            raise ValueError(
                f"min_confidence must be within [0.0, 1.0], got {min_confidence}."
            )
        filtered = [d for d in self.detections if d.confidence >= min_confidence]
        return DetectionResult(
            image_id=self.image_id,
            image_width=self.image_width,
            image_height=self.image_height,
            detections=filtered,
            timestamp=self.timestamp,
            model_path=self.model_path,
            device=self.device,
            confidence_threshold=min_confidence,
            iou_threshold=self.iou_threshold,
            image_size=self.image_size,
            inference_time_ms=self.inference_time_ms,
            warnings=list(self.warnings),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "image_id": self.image_id,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "timestamp": self.timestamp,
            "model_path": self.model_path,
            "device": self.device,
            "confidence_threshold": self.confidence_threshold,
            "iou_threshold": self.iou_threshold,
            "image_size": self.image_size,
            "inference_time_ms": round(self.inference_time_ms, 2),
            "detection_count": self.count,
            "small_object_count": self.small_object_count(),
            "class_counts": self.class_counts(),
            "warnings": self.warnings,
            "detections": [det.to_dict() for det in self.detections],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def to_dataframe(self) -> pd.DataFrame:
        columns = [
            "detection_id",
            "image_id",
            "class_id",
            "class_name",
            "group",
            "priority",
            "confidence",
            "x1",
            "y1",
            "x2",
            "y2",
            "width",
            "height",
            "area_ratio",
            "is_small_object",
            "device",
            "timestamp",
        ]
        if not self.detections:
            return pd.DataFrame(columns=columns)
        return pd.DataFrame([det.to_flat_row() for det in self.detections])

    def export_json(self, output_path: Path) -> Path:
        """Write detection result as formatted JSON."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(self.to_json(), encoding="utf-8")
        return output_path

    def export_csv(self, output_path: Path) -> Path:
        """Write flat detection rows as CSV (header always written)."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df = self.to_dataframe()
        df.to_csv(output_path, index=False, quoting=csv.QUOTE_MINIMAL)
        return output_path


def export_batch_results_json(
    results: List[DetectionResult],
    output_path: Path,
) -> Path:
    """Export a batch of image detection results to a single JSON report."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": utc_timestamp_iso(),
        "image_count": len(results),
        "total_detections": sum(r.count for r in results),
        "results": [r.to_dict() for r in results],
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def export_batch_results_csv(
    results: List[DetectionResult],
    output_path: Path,
) -> Path:
    """Export a batch of image detection results to a flat CSV file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frames = [r.to_dataframe() for r in results]
    combined = pd.concat(frames, ignore_index=True) if frames else DetectionResult(
        image_id="", image_width=1, image_height=1
    ).to_dataframe()
    combined.to_csv(output_path, index=False)
    return output_path
