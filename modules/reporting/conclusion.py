"""Structured AI Inspection Conclusion and honest classification helper.

Implements clear, non-misleading assessment states so zero detections are
NEVER presented as a missing sign without verified inventory & adequate coverage:
    - OBSERVED
    - PARTIALLY OBSERVED – OBSTRUCTED
    - POTENTIALLY OBSTRUCTED – REQUIRES VERIFICATION
    - UNCERTAIN – INSUFFICIENT VISUAL EVIDENCE
    - POTENTIALLY MISSING
"""

from __future__ import annotations

from typing import Any, Dict, List

from modules.reporting.storage import StoredInspectionRecord


ZERO_DETECTION_NOTICE = (
    "No traffic sign was detected in the inspected frames. "
    "This does not prove that the sign is missing."
)

STATE_OBSERVED = "OBSERVED"
STATE_PARTIALLY_OBSTRUCTED = "PARTIALLY OBSERVED – OBSTRUCTED"
STATE_POTENTIALLY_OBSTRUCTED = "POTENTIALLY OBSTRUCTED – REQUIRES VERIFICATION"
STATE_UNCERTAIN_INSUFFICIENT = "UNCERTAIN – INSUFFICIENT VISUAL EVIDENCE"
STATE_POTENTIALLY_MISSING = "POTENTIALLY MISSING"


def _has_obstruction_context(mod_out: Dict[str, Any], record: StoredInspectionRecord) -> bool:
    """Check whether inventory/notes/metadata credibly mention obstruction/foliage."""
    ms = mod_out.get("missing_sign", {}) if isinstance(mod_out.get("missing_sign"), dict) else {}
    seg = ms.get("segment", {}) if isinstance(ms.get("segment"), dict) else {}
    text = " ".join([
        str(seg.get("description", "")),
        str(seg.get("notes", "")),
        str(record.notes or ""),
    ]).lower()
    return any(tok in text for tok in ("obscured", "obstructed", "foliage", "branch", "vegetation", "hidden", "blocked"))


def build_ai_inspection_conclusion(record: StoredInspectionRecord) -> Dict[str, Any]:
    """Derive an honest, explainable AI Inspection Conclusion from a stored record."""
    mod_out = record.module_outputs if isinstance(record.module_outputs, dict) else {}
    ms = mod_out.get("missing_sign", {}) if isinstance(mod_out.get("missing_sign"), dict) else {}
    ms_findings: List[Dict[str, Any]] = ms.get("findings", []) if isinstance(ms.get("findings"), list) else []
    obs_list: List[Dict[str, Any]] = mod_out.get("obstruction", []) if isinstance(mod_out.get("obstruction"), list) else []
    cov = ms.get("coverage", {}) if isinstance(ms.get("coverage"), dict) else {}
    vid = mod_out.get("video", {}) if isinstance(mod_out.get("video"), dict) else {}

    total_dets = int(record.total_detections or 0)
    unique_signs = int(record.unique_signs_observed or 0)
    frames_sampled = int(
        cov.get("total_frames_sampled")
        or vid.get("frames_extracted")
        or (len(record.evidence_paths) if record.input_type == "video" else 1)
    )
    is_sample_inv = bool(ms.get("is_sample_inventory", False)) or ms.get("inventory_freshness_status") == "sample_data"
    cov_complete = bool(cov.get("video_coverage_complete", True))
    has_obs_det = any(
        str(o.get("status", "")) in ("partial_obstruction", "substantial_obstruction", "possible_obstruction")
        for o in obs_list
    )
    has_pot_missing = any(
        str(f.get("observed_status", "")) == "potentially_missing"
        and not is_sample_inv
        and cov_complete
        for f in ms_findings
    )
    has_obs_context = _has_obstruction_context(mod_out, record)

    # Determine assessment state strictly from evidence
    if total_dets > 0 and has_obs_det:
        state = STATE_PARTIALLY_OBSTRUCTED
        reason = (
            "One or more traffic signs were detected and spatial obstruction analysis "
            "flagged partial or substantial overlap with surrounding objects/vegetation."
        )
        action = "Review the annotated evidence frame and inspect the sign for vegetation trimming or clearing."
    elif has_pot_missing:
        state = STATE_POTENTIALLY_MISSING
        reason = (
            "A verified inventory lists an expected sign that was not observed despite "
            "adequate sampled coverage. This finding still requires field verification."
        )
        action = "Conduct targeted field verification along the inspected segment to confirm physical sign presence."
    elif total_dets == 0 and has_obs_context:
        state = STATE_POTENTIALLY_OBSTRUCTED
        reason = (
            "Zero traffic signs were detected, while segment/context notes indicate possible "
            "foliage or object obstruction. Because the sign face cannot be reliably identified, "
            "it must NOT be classified as missing."
        )
        action = "Manually inspect the reported location (clear foliage/check behind obstructions) and verify sign presence."
    elif total_dets == 0 or not cov_complete:
        state = STATE_UNCERTAIN_INSUFFICIENT
        if not cov_complete:
            reason = (
                "Available footage does not provide complete coverage of the inspected road segment. "
                "Unobserved signs cannot be classified as missing."
            )
            action = "Re-inspect the full road segment with continuous, clear footage before drawing conclusions."
        elif is_sample_inv:
            reason = (
                "No traffic signs were detected and the linked inventory is unverified sample data. "
                "Evidence is insufficient to classify any sign as missing."
            )
            action = "Verify authoritative road-sign inventory and inspect the segment manually."
        else:
            reason = (
                "No traffic signs were detected above the confidence threshold in the inspected frames. "
                "Detector misses, occlusion, distance, or lighting may prevent detection."
            )
            action = "Review the extracted frames manually and confirm whether signs are present, occluded, or absent."
    else:
        state = STATE_OBSERVED
        reason = (
            f"Detected {total_dets} sign observation(s) ({unique_signs} unique) across "
            f"{frames_sampled} inspected frame(s) with no confirmed obstruction or verified missing-sign finding."
        )
        action = "Proceed with routine inspector sign-off after reviewing the annotated evidence."

    # What AI detected
    if total_dets > 0:
        cls_summary = ", ".join(f"{k} ({v})" for k, v in sorted(record.sign_class_counts.items()))
        what_detected = (
            f"{total_dets} detection(s) ({unique_signs} unique sign track(s)) across "
            f"{frames_sampled} inspected frame(s)"
            + (f": {cls_summary}." if cls_summary else ".")
        )
    else:
        what_detected = (
            f"0 traffic signs detected across {frames_sampled} inspected frame(s). "
            f"{ZERO_DETECTION_NOTICE}"
        )

    # What AI could not establish
    cannot_list: List[str] = []
    if total_dets == 0:
        cannot_list.append("Physical presence, exact sign type, or condition of any undetected sign.")
    if is_sample_inv:
        cannot_list.append("Official signage requirement (inventory is unverified sample/demo data).")
    if not cov_complete:
        cannot_list.append("Complete visual coverage of the entire road segment.")
    if has_obs_context and total_dets == 0:
        cannot_list.append("Whether a sign is actually located behind the reported obstruction/foliage.")
    if not cannot_list:
        cannot_list.append("Exact real-world metric distances or legal compliance without field survey.")

    # Supporting evidence summary
    evidence_items: List[str] = []
    if frames_sampled > 0:
        evidence_items.append(f"{frames_sampled} extracted inspection frame(s)")
    if ms.get("segment", {}).get("segment_id"):
        evidence_items.append(f"Road segment: {ms['segment']['segment_id']} ({ms['segment'].get('inventory_source', 'unknown source')})")
    if record.evidence_paths:
        evidence_items.append(f"{len(record.evidence_paths)} saved evidence image reference(s)")
    if has_obs_det:
        evidence_items.append(f"{len(obs_list)} obstruction analysis assessment(s)")

    return {
        "assessment_status": state,
        "what_ai_detected": what_detected,
        "what_ai_could_not_establish": cannot_list,
        "evidence_supporting_finding": evidence_items,
        "reason_for_classification": reason,
        "recommended_inspector_action": action,
        "zero_detection_notice": ZERO_DETECTION_NOTICE if total_dets == 0 else "",
        "human_verification_required": state != STATE_OBSERVED,
    }


def extract_expandable_findings(record: StoredInspectionRecord) -> List[Dict[str, Any]]:
    """Return clean structured finding rows from risk and/or missing-sign outputs."""
    mod_out = record.module_outputs if isinstance(record.module_outputs, dict) else {}
    risk_out = mod_out.get("risk", {}) if isinstance(mod_out.get("risk"), dict) else {}
    risk_findings = risk_out.get("findings", []) if isinstance(risk_out.get("findings"), list) else []
    ms_out = mod_out.get("missing_sign", {}) if isinstance(mod_out.get("missing_sign"), dict) else {}
    ms_findings = ms_out.get("findings", []) if isinstance(ms_out.get("findings"), list) else []

    rows: List[Dict[str, Any]] = []
    if risk_findings:
        for f in risk_findings:
            sev = f.get("severity_assessment", {}) if isinstance(f.get("severity_assessment"), dict) else {}
            ev_refs = f.get("evidence_refs", []) or []
            rows.append({
                "finding_id": str(f.get("finding_id", "—")),
                "category": str(f.get("deficiency_category", "uncertain_finding")).replace("_", " ").title(),
                "severity": f"{sev.get('level', 'Unspecified')} ({sev.get('score', '—')}/100)" if sev else "Not available",
                "priority": str(f.get("priority", "Insufficient evidence")),
                "evidence_frames": ", ".join(str(r) for r in ev_refs) if ev_refs else "No frame-level sign detection",
                "confidence": f"{float(f['confidence']):.2f}" if f.get("confidence") is not None else "N/A",
                "reason": str(f.get("priority_explanation", "")),
                "human_verification_required": "Yes" if str(f.get("verification_status", "pending")) == "pending" else "Reviewed",
                "verification_status": str(f.get("verification_status", "pending")),
            })
    elif ms_findings:
        for f in ms_findings:
            frames = f.get("evidence_frame_refs", []) or []
            rows.append({
                "finding_id": str(f.get("finding_id", "—")),
                "category": f"Missing-Sign Check ({str(f.get('expected_sign', '')).replace('_', ' ').title()})",
                "severity": "Not scored",
                "priority": str(f.get("observed_status", "")).replace("_", " ").title(),
                "evidence_frames": ", ".join(f"Frame #{x}" for x in frames) if frames else "No matching frame detections",
                "confidence": f"{float(f['max_detection_confidence']):.2f}" if f.get("max_detection_confidence") is not None else "N/A",
                "reason": str(f.get("reason", "")),
                "human_verification_required": "Yes",
                "verification_status": str(f.get("verification_status", "pending")),
            })
    return rows
