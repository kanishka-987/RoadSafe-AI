"""Honest evaluation metrics for obstruction detection against labelled ground truth."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence


@dataclass(frozen=True)
class ObstructionEvaluationMetrics:
    """Precision, recall, and false-positive rate computed from labelled pairs."""

    sample_count: int
    tp: int
    fp: int
    tn: int
    fn: int
    precision: Optional[float]
    recall: Optional[float]
    false_positive_rate: Optional[float]

    def to_dict(self) -> Dict[str, object]:
        return {
            "sample_count": self.sample_count,
            "tp": self.tp,
            "fp": self.fp,
            "tn": self.tn,
            "fn": self.fn,
            "precision": self.precision,
            "recall": self.recall,
            "false_positive_rate": self.false_positive_rate,
        }


def evaluate_obstruction_predictions(
    ground_truth_obstructed: Sequence[bool],
    predicted_obstructed: Sequence[bool],
) -> ObstructionEvaluationMetrics:
    """Compute genuine precision, recall, and FPR (returns `None` when undefined)."""
    if len(ground_truth_obstructed) != len(predicted_obstructed):
        raise ValueError("Ground-truth and prediction sequences must have equal length.")

    n = len(ground_truth_obstructed)
    if n == 0:
        return ObstructionEvaluationMetrics(0, 0, 0, 0, 0, None, None, None)

    tp = fp = tn = fn = 0
    for gt, pred in zip(ground_truth_obstructed, predicted_obstructed):
        if gt and pred:
            tp += 1
        elif not gt and pred:
            fp += 1
        elif not gt and not pred:
            tn += 1
        else:
            fn += 1

    precision = round(tp / float(tp + fp), 4) if (tp + fp) > 0 else None
    recall = round(tp / float(tp + fn), 4) if (tp + fn) > 0 else None
    fpr = round(fp / float(fp + tn), 4) if (fp + tn) > 0 else None

    return ObstructionEvaluationMetrics(
        sample_count=n,
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        precision=precision,
        recall=recall,
        false_positive_rate=fpr,
    )
