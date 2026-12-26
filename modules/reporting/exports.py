"""Validated, path-safe CSV exporters for all RoadSafe AI inspection datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import pandas as pd

from modules.reporting.database import safe_output_path
from modules.reporting.storage import StoredInspectionRecord


def _write_csv(rows: List[Dict], columns: List[str], output_dir: Path, filename: str) -> Path:
    df = pd.DataFrame(rows, columns=columns) if not rows else pd.DataFrame(rows)
    target = safe_output_path(output_dir, filename)
    target.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(target, index=False)
    return target


def detections_to_df(record: StoredInspectionRecord) -> pd.DataFrame:
    rows: List[Dict] = []
    det_out = record.module_outputs.get("detection", {}) or {}
    if isinstance(det_out, dict):
        for d in det_out.get("detections", []) or []:
            bbox = d.get("bbox", {}) or {}
            rows.append({
                "inspection_id": record.inspection_id,
                "image_id": d.get("image_id", ""),
                "detection_id": d.get("detection_id", ""),
                "class_name": d.get("class_name", ""),
                "confidence": d.get("confidence"),
                "x1": bbox.get("x1"), "y1": bbox.get("y1"),
                "x2": bbox.get("x2"), "y2": bbox.get("y2"),
                "timestamp": d.get("timestamp", ""),
            })
    vid_out = record.module_outputs.get("video", {}) or {}
    if isinstance(vid_out, dict):
        for f in vid_out.get("frames", []) or []:
            for d in f.get("detections", []) or []:
                bbox = d.get("bbox", {}) or {}
                rows.append({
                    "inspection_id": record.inspection_id,
                    "image_id": d.get("image_id", ""),
                    "detection_id": d.get("detection_id", ""),
                    "class_name": d.get("class_name", ""),
                    "confidence": d.get("confidence"),
                    "x1": bbox.get("x1"), "y1": bbox.get("y1"),
                    "x2": bbox.get("x2"), "y2": bbox.get("y2"),
                    "timestamp": d.get("timestamp_formatted", d.get("timestamp", "")),
                })
    cols = ["inspection_id", "image_id", "detection_id", "class_name", "confidence", "x1", "y1", "x2", "y2", "timestamp"]
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=cols)


def visibility_to_df(record: StoredInspectionRecord) -> pd.DataFrame:
    items = record.module_outputs.get("visibility", []) or []
    rows = []
    for v in items if isinstance(items, list) else []:
        q = v.get("measured_image_properties", {}) or {}
        c = v.get("condition_observation", {}) or {}
        rows.append({
            "inspection_id": record.inspection_id,
            "detection_id": v.get("detection_id", ""),
            "class_name": v.get("class_name", ""),
            "brightness": q.get("mean_brightness"),
            "rms_contrast": q.get("rms_contrast"),
            "laplacian_blur": q.get("laplacian_variance"),
            "condition_label": c.get("condition_label", ""),
            "concerns": "; ".join(v.get("visibility_concerns", []) or []),
            "evidence_strength": v.get("evidence_strength", ""),
        })
    cols = ["inspection_id", "detection_id", "class_name", "brightness", "rms_contrast", "laplacian_blur", "condition_label", "concerns", "evidence_strength"]
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=cols)


def obstructions_to_df(record: StoredInspectionRecord) -> pd.DataFrame:
    items = record.module_outputs.get("obstruction", []) or []
    rows = []
    for o in items if isinstance(items, list) else []:
        rows.append({
            "inspection_id": record.inspection_id,
            "detection_id": o.get("detection_id", ""),
            "class_name": o.get("class_name", ""),
            "status": o.get("status", ""),
            "obstruction_category": o.get("obstruction_category", ""),
            "estimated_overlap_ratio": o.get("estimated_overlap_ratio"),
            "measurement_basis": o.get("measurement_basis", ""),
            "confidence": o.get("confidence"),
            "manual_verification_status": o.get("manual_verification_status", ""),
        })
    cols = ["inspection_id", "detection_id", "class_name", "status", "obstruction_category", "estimated_overlap_ratio", "measurement_basis", "confidence", "manual_verification_status"]
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=cols)


def missing_signs_to_df(record: StoredInspectionRecord) -> pd.DataFrame:
    ms = record.module_outputs.get("missing_sign", {}) or {}
    findings = ms.get("findings", []) if isinstance(ms, dict) else []
    rows = [
        {
            "inspection_id": record.inspection_id,
            "finding_id": f.get("finding_id", ""),
            "segment_id": f.get("segment_id", ""),
            "expected_sign": f.get("expected_sign", ""),
            "observed_status": f.get("observed_status", ""),
            "inventory_source": f.get("inventory_source", ""),
            "verification_status": f.get("verification_status", ""),
            "reason": f.get("reason", ""),
        }
        for f in findings
    ]
    cols = ["inspection_id", "finding_id", "segment_id", "expected_sign", "observed_status", "inventory_source", "verification_status", "reason"]
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=cols)


def risk_to_df(record: StoredInspectionRecord) -> pd.DataFrame:
    rk = record.module_outputs.get("risk", {}) or {}
    findings = rk.get("findings", []) if isinstance(rk, dict) else []
    rows = [
        {
            "inspection_id": record.inspection_id,
            "finding_id": f.get("finding_id", ""),
            "deficiency_category": f.get("deficiency_category", ""),
            "source_module": f.get("source_module", ""),
            "priority": f.get("priority", ""),
            "ai_priority": f.get("ai_priority", ""),
            "priority_score": f.get("priority_score"),
            "confidence": f.get("confidence"),
            "verification_status": f.get("verification_status", ""),
            "action_status": f.get("action_status", ""),
            "recommendation": f.get("recommendation", ""),
        }
        for f in findings
    ]
    cols = ["inspection_id", "finding_id", "deficiency_category", "source_module", "priority", "ai_priority", "priority_score", "confidence", "verification_status", "action_status", "recommendation"]
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=cols)


def history_to_df(records: Sequence[StoredInspectionRecord]) -> pd.DataFrame:
    rows = [
        {
            "inspection_id": r.inspection_id,
            "inspection_date": r.inspection_date,
            "road_name": r.road_name,
            "segment_id": r.segment_id,
            "location": r.location,
            "inspector_name": r.inspector_name,
            "input_type": r.input_type,
            "status": r.status,
            "unique_signs_observed": r.unique_signs_observed,
            "total_detections": r.total_detections,
            "potential_deficiencies": r.potential_deficiencies,
            "high_priority_findings": r.high_priority_findings,
            "completed_actions": r.completed_actions,
        }
        for r in records
    ]
    cols = [
        "inspection_id", "inspection_date", "road_name", "segment_id", "location",
        "inspector_name", "input_type", "status", "unique_signs_observed",
        "total_detections", "potential_deficiencies", "high_priority_findings", "completed_actions",
    ]
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=cols)


def export_dataset_csv(df: pd.DataFrame, output_dir: Path, filename: str) -> Path:
    target = safe_output_path(output_dir, filename)
    target.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(target, index=False)
    return target
