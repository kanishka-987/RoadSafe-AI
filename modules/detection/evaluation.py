"""Detection evaluation and small-object / class-wise performance reporting.

Never fabricates metrics: mAP50 and mAP50-95 are populated ONLY from genuine
Ultralytics evaluation runs against labelled data.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from modules.detection.schemas import BoundingBox, DetectionResult, utc_timestamp_iso


def compute_iou(box_a: BoundingBox, box_b: BoundingBox) -> float:
    """Compute Intersection-over-Union (IoU) between two pixel bounding boxes."""
    ix1 = max(box_a.x1, box_b.x1)
    iy1 = max(box_a.y1, box_b.y1)
    ix2 = min(box_a.x2, box_b.x2)
    iy2 = min(box_a.y2, box_b.y2)

    inter_w = max(0, ix2 - ix1)
    inter_h = max(0, iy2 - iy1)
    inter_area = inter_w * inter_h
    if inter_area == 0:
        return 0.0

    union_area = box_a.area + box_b.area - inter_area
    if union_area <= 0:
        return 0.0
    return inter_area / float(union_area)


@dataclass(frozen=True)
class GroundTruthBox:
    """Labelled ground-truth annotation for local precision/recall evaluation."""

    image_id: str
    class_id: int
    class_name: str
    bbox: BoundingBox


@dataclass
class ClassMetrics:
    """Per-class detection counts and computed precision, recall, and F1."""

    class_name: str
    tp: int = 0
    fp: int = 0
    fn: int = 0
    precision: Optional[float] = None
    recall: Optional[float] = None
    f1: Optional[float] = None
    ap50: Optional[float] = None
    ap50_95: Optional[float] = None

    def finalize(self) -> None:
        if (self.tp + self.fp) > 0:
            self.precision = round(self.tp / float(self.tp + self.fp), 4)
        if (self.tp + self.fn) > 0:
            self.recall = round(self.tp / float(self.tp + self.fn), 4)
        if self.precision is not None and self.recall is not None and (self.precision + self.recall) > 0:
            self.f1 = round(
                2.0 * self.precision * self.recall / (self.precision + self.recall), 4
            )

    def to_dict(self) -> Dict[str, object]:
        return {
            "class_name": self.class_name,
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "ap50": self.ap50,
            "ap50_95": self.ap50_95,
        }


@dataclass
class EvaluationReport:
    """Structured evaluation report with overall, per-class, and small-object stats."""

    split: str
    timestamp: str = field(default_factory=utc_timestamp_iso)
    iou_threshold: float = 0.5
    precision: Optional[float] = None
    recall: Optional[float] = None
    f1: Optional[float] = None
    map50: Optional[float] = None
    map50_95: Optional[float] = None
    small_object_gt_count: int = 0
    small_object_tp: int = 0
    small_object_recall: Optional[float] = None
    per_class: Dict[str, ClassMetrics] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {
            "split": self.split,
            "timestamp": self.timestamp,
            "iou_threshold": self.iou_threshold,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "mAP50": self.map50,
            "mAP50_95": self.map50_95,
            "small_object_gt_count": self.small_object_gt_count,
            "small_object_tp": self.small_object_tp,
            "small_object_recall": self.small_object_recall,
            "per_class": {k: v.to_dict() for k, v in sorted(self.per_class.items())},
            "notes": self.notes,
        }

    def export_json(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path


def evaluate_predictions_vs_ground_truth(
    results: Sequence[DetectionResult],
    ground_truth: Sequence[GroundTruthBox],
    iou_threshold: float = 0.5,
    split: str = "test",
) -> EvaluationReport:
    """Compute genuine greedy-matched precision, recall, F1, and small-object recall."""
    report = EvaluationReport(split=split, iou_threshold=iou_threshold)

    if not ground_truth:
        report.notes.append(
            "No ground-truth annotations provided; metrics cannot be computed."
        )
        return report

    gt_by_image: Dict[str, List[GroundTruthBox]] = {}
    for gt in ground_truth:
        gt_by_image.setdefault(gt.image_id, []).append(gt)
        report.per_class.setdefault(gt.class_name, ClassMetrics(class_name=gt.class_name))
        if gt.bbox.is_small_object:
            report.small_object_gt_count += 1

    pred_by_image: Dict[str, DetectionResult] = {r.image_id: r for r in results}
    total_tp = 0
    total_fp = 0
    total_fn = 0

    all_image_ids = sorted(set(gt_by_image.keys()) | set(pred_by_image.keys()))
    for img_id in all_image_ids:
        gts = gt_by_image.get(img_id, [])
        preds = sorted(
            pred_by_image[img_id].detections if img_id in pred_by_image else [],
            key=lambda d: d.confidence,
            reverse=True,
        )
        matched_gt: set[int] = set()

        for pred in preds:
            cls_metric = report.per_class.setdefault(
                pred.class_name, ClassMetrics(class_name=pred.class_name)
            )
            best_iou = 0.0
            best_idx: Optional[int] = None
            for idx, gt in enumerate(gts):
                if idx in matched_gt or gt.class_id != pred.class_id:
                    continue
                iou = compute_iou(pred.bbox, gt.bbox)
                if iou >= iou_threshold and iou > best_iou:
                    best_iou = iou
                    best_idx = idx

            if best_idx is not None:
                matched_gt.add(best_idx)
                cls_metric.tp += 1
                total_tp += 1
                if gts[best_idx].bbox.is_small_object:
                    report.small_object_tp += 1
            else:
                cls_metric.fp += 1
                total_fp += 1

        for idx, gt in enumerate(gts):
            if idx not in matched_gt:
                report.per_class[gt.class_name].fn += 1
                total_fn += 1

    for metric in report.per_class.values():
        metric.finalize()

    if (total_tp + total_fp) > 0:
        report.precision = round(total_tp / float(total_tp + total_fp), 4)
    if (total_tp + total_fn) > 0:
        report.recall = round(total_tp / float(total_tp + total_fn), 4)
    if report.precision is not None and report.recall is not None and (report.precision + report.recall) > 0:
        report.f1 = round(
            2.0 * report.precision * report.recall / (report.precision + report.recall),
            4,
        )
    if report.small_object_gt_count > 0:
        report.small_object_recall = round(
            report.small_object_tp / float(report.small_object_gt_count), 4
        )
    report.notes.append(
        "mAP50 and mAP50-95 require running Ultralytics validation over the labelled split."
    )
    return report


def evaluate_yolo_model_on_split(
    weights_path: Path,
    dataset_yaml: Path,
    split: str = "test",
    imgsz: int = 640,
    device: str = "cpu",
    conf: float = 0.001,
    iou: float = 0.6,
) -> EvaluationReport:
    """Evaluate a YOLO model via Ultralytics `.val()` and return real metrics."""
    from ultralytics import YOLO

    if split not in ("val", "test"):
        raise ValueError(f"split must be 'val' or 'test', got '{split}'.")

    model = YOLO(str(weights_path))
    metrics = model.val(
        data=str(dataset_yaml),
        split=split,
        imgsz=imgsz,
        device=device,
        conf=conf,
        iou=iou,
        verbose=False,
    )

    box = getattr(metrics, "box", None)
    report = EvaluationReport(split=split, iou_threshold=iou)
    if box is not None:
        report.precision = round(float(getattr(box, "mp", 0.0)), 4)
        report.recall = round(float(getattr(box, "mr", 0.0)), 4)
        if (report.precision + report.recall) > 0:
            report.f1 = round(
                2.0 * report.precision * report.recall / (report.precision + report.recall),
                4,
            )
        report.map50 = round(float(getattr(box, "map50", 0.0)), 4)
        report.map50_95 = round(float(getattr(box, "map", 0.0)), 4)

        names = getattr(model, "names", {}) or {}
        ap50_arr = getattr(box, "ap50", [])
        ap_arr = getattr(box, "ap", [])
        ap_class_index = getattr(box, "ap_class_index", [])
        for i, cid in enumerate(ap_class_index):
            cls_name = str(names.get(int(cid), f"class_{int(cid)}"))
            report.per_class[cls_name] = ClassMetrics(
                class_name=cls_name,
                ap50=round(float(ap50_arr[i]), 4) if i < len(ap50_arr) else None,
                ap50_95=round(float(ap_arr[i]), 4) if i < len(ap_arr) else None,
            )

    return report
