"""Professional 6-section ReportLab PDF inspection report generator (Module 10).

Sections rendered only when actual data is available (never inserts fake values):
    A. Cover page (branding, inspection ID, road/segment, date, inspector, GPS)
    B. Executive summary (unique signs, deficiencies, priority & verification counts)
    C. Detailed findings (category, confidence, explanation, evidence, timestamp, frame)
    D. Distance assessment (only when real distance records exist)
    E. Corrective actions (recommendation, priority, verification, comments)
    F. Technical notes (version, config, data source, limitations)
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Dict, List

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image as RLImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from modules.reporting.conclusion import build_ai_inspection_conclusion
from modules.reporting.storage import StoredInspectionRecord
from modules.reporting.verification import (
    get_verification_state,
    verification_status_message,
)


def _escape(val: object) -> str:
    """Escape XML-sensitive chars for ReportLab Paragraphs."""
    return (
        str(val)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _build_pdf_story(
    record: StoredInspectionRecord,
    app_version: str = "1.1.0",
    model_version: str = "Configured externally (no weights bundled)",
) -> List:
    styles = getSampleStyleSheet()
    cover_tag = ParagraphStyle(
        "RSCoverTag",
        parent=styles["Normal"],
        fontSize=10,
        textColor=colors.HexColor("#d97706"),
        spaceAfter=8,
    )
    cover_title = ParagraphStyle(
        "RSCoverTitle",
        parent=styles["Title"],
        fontSize=24,
        textColor=colors.HexColor("#0f172a"),
        alignment=0,
        spaceAfter=8,
    )
    cover_sub = ParagraphStyle(
        "RSCoverSub",
        parent=styles["Normal"],
        fontSize=12,
        textColor=colors.HexColor("#475569"),
        spaceAfter=20,
    )
    section_style = ParagraphStyle(
        "RSSection",
        parent=styles["Heading2"],
        fontSize=13,
        textColor=colors.HexColor("#0f172a"),
        spaceBefore=12,
        spaceAfter=6,
    )
    body_style = styles["Normal"]
    small_style = ParagraphStyle(
        "RSSmall", parent=styles["Normal"], fontSize=8, textColor=colors.HexColor("#1e293b")
    )

    story: List = []

    # ------------------------------------------------------------------
    # A. Cover Page
    # ------------------------------------------------------------------
    story.append(Spacer(1, 2.2 * cm))
    banner = Table(
        [[Paragraph("ROADSAFE AI  •  INFRASTRUCTURE INSPECTION REPORT", cover_tag)]],
        colWidths=[17 * cm],
    )
    banner.setStyle(TableStyle([
        ("LINEBELOW", (0, 0), (-1, -1), 3, colors.HexColor("#f59e0b")),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(banner)
    story.append(Spacer(1, 0.8 * cm))
    story.append(Paragraph("Road Signage &amp; Driver Safety Inspection Report", cover_title))
    story.append(Paragraph("Intelligent Road Signage and Driver Safety Assessment System", cover_sub))

    gps = record.module_outputs.get("gps", {}) if isinstance(record.module_outputs, dict) else {}
    if isinstance(gps, dict) and gps.get("lat") is not None and gps.get("lon") is not None:
        gps_label = f"{gps['lat']:.6f}, {gps['lon']:.6f}"
        if gps.get("end_lat") is not None and gps.get("end_lon") is not None:
            gps_label += f"  →  {gps['end_lat']:.6f}, {gps['end_lon']:.6f}"
    else:
        gps_label = "Location not available"

    cover_rows = [
        ["Inspection ID", record.inspection_id],
        ["Road Name", record.road_name],
        ["Road Segment", record.segment_id],
        ["Location / Chainage", record.location or "Not specified"],
        ["GPS Coordinates", gps_label],
        ["Inspection Date", record.inspection_date],
        ["Inspector Name", record.inspector_name],
        ["Organisation", record.inspector_org or "Not specified"],
        ["Input Source", record.input_type.upper()],
        ["Record Status", record.status],
    ]
    cover_table = Table(cover_rows, colWidths=[5.0 * cm, 12.0 * cm])
    cover_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f1f5f9")),
        ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#0f172a")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("PADDING", (0, 0), (-1, -1), 7),
    ]))
    story.append(cover_table)
    story.append(Spacer(1, 1.4 * cm))

    disclaimer = Table(
        [[
            Paragraph(
                "<b>Decision-Support Disclaimer:</b> This report presents automated "
                "inspection-triage findings derived strictly from available media, "
                "configured rules, and inspector records. Priorities indicate "
                "<i>inspection urgency</i>—NOT calibrated crash probabilities or legal "
                "safety certification. Field verification is required before engineering action.",
                small_style,
            )
        ]],
        colWidths=[17 * cm],
    )
    disclaimer.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fef3c7")),
        ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#d97706")),
        ("PADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(disclaimer)
    story.append(PageBreak())

    # ------------------------------------------------------------------
    # B. Executive Summary
    # ------------------------------------------------------------------
    story.append(Paragraph("B. Executive Summary", section_style))
    kpi_rows = [
        ["Unique Signs", "Total Detections", "Potential Deficiencies", "High / Critical", "Pending Verif.", "Completed Actions"],
        [
            str(record.unique_signs_observed),
            str(record.total_detections),
            str(record.potential_deficiencies),
            str(record.high_priority_findings),
            str(record.pending_verifications),
            str(record.completed_actions),
        ],
    ]
    kpi_table = Table(kpi_rows, colWidths=[2.83 * cm] * 6)
    kpi_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("FONTSIZE", (0, 0), (-1, 0), 8),
        ("FONTSIZE", (0, 1), (-1, 1), 12),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(kpi_table)

    if record.priority_counts:
        story.append(Spacer(1, 8))
        p_rows = [["Priority Category", "Count"]] + [
            [str(k), str(v)] for k, v in record.priority_counts.items()
        ]
        p_table = Table(p_rows, colWidths=[12.0 * cm, 5.0 * cm])
        p_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#334155")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("PADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(p_table)

    # AI Inspection Conclusion (always honest, never claims 0 detections == missing)
    conclusion = build_ai_inspection_conclusion(record)
    story.append(Paragraph("AI Inspection Conclusion", section_style))
    conc_rows = [
        ["Assessment Status", _escape(conclusion["assessment_status"])],
        ["What the AI Detected", _escape(conclusion["what_ai_detected"])],
        ["What the AI Could Not Establish", _escape("; ".join(conclusion["what_ai_could_not_establish"]))],
        ["Supporting Evidence", _escape("; ".join(conclusion["evidence_supporting_finding"]) or "None")],
        ["Reason for Classification", _escape(conclusion["reason_for_classification"])],
        ["Recommended Inspector Action", _escape(conclusion["recommended_inspector_action"])],
    ]
    conc_table = Table(conc_rows, colWidths=[5.0 * cm, 12.0 * cm])
    conc_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#eff6ff")),
        ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#0f2544")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(conc_table)

    # ------------------------------------------------------------------
    # B2. Module-Level Available Data Tables (rendered strictly when present)
    # ------------------------------------------------------------------
    mod_out = record.module_outputs if isinstance(record.module_outputs, dict) else {}

    if mod_out.get("is_simulated"):
        sim_banner = Table(
            [[Paragraph("<b>SIMULATED DATA NOTICE:</b> This report contains controlled synthetic/simulated test outputs—NOT live road-survey measurements.", small_style)]],
            colWidths=[17 * cm],
        )
        sim_banner.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#e0f2fe")),
            ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#0284c7")),
            ("PADDING", (0, 0), (-1, -1), 6),
        ]))
        story.append(Spacer(1, 6))
        story.append(sim_banner)

    if record.sign_class_counts:
        story.append(Paragraph("Detected Traffic Signs Summary", section_style))
        sc_rows = [["Sign Class", "Observed Count"]] + [
            [_escape(k), str(v)] for k, v in sorted(record.sign_class_counts.items())
        ]
        sc_table = Table(sc_rows, colWidths=[12.0 * cm, 5.0 * cm])
        sc_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("PADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(sc_table)

    vis_items = mod_out.get("visibility", [])
    if isinstance(vis_items, list) and vis_items:
        story.append(Paragraph("Sign Condition &amp; Visibility Measurements", section_style))
        v_rows = [["Sign / ID", "Brightness", "RMS Contrast", "Blur (Lap.)", "Condition Label"]]
        for v in vis_items[:25]:
            q = v.get("measured_image_properties", {}) or {}
            c = v.get("condition_observation", {}) or {}
            v_rows.append([
                Paragraph(f"{_escape(v.get('class_name', ''))}<br/><i>{_escape(v.get('detection_id', ''))}</i>", small_style),
                Paragraph(f"{q.get('mean_brightness', '—')}", small_style),
                Paragraph(f"{q.get('rms_contrast', '—')}", small_style),
                Paragraph(f"{q.get('laplacian_variance', '—')}", small_style),
                Paragraph(_escape(c.get("condition_label", "—")), small_style),
            ])
        v_table = Table(v_rows, colWidths=[4.0 * cm, 2.3 * cm, 2.4 * cm, 2.3 * cm, 6.0 * cm])
        v_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("FONTSIZE", (0, 0), (-1, 0), 8),
            ("PADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(v_table)

    obs_items = mod_out.get("obstruction", [])
    if isinstance(obs_items, list) and obs_items:
        story.append(Paragraph("Obstruction Analysis Summary", section_style))
        o_rows = [["Sign / ID", "Status", "Category", "Overlap (2D est.)", "Verification"]]
        for o in obs_items[:25]:
            ov = o.get("estimated_overlap_ratio")
            ov_str = f"{float(ov)*100:.1f}%" if ov is not None else "—"
            o_rows.append([
                Paragraph(f"{_escape(o.get('class_name', ''))}<br/><i>{_escape(o.get('detection_id', ''))}</i>", small_style),
                Paragraph(_escape(o.get("status", "—")), small_style),
                Paragraph(_escape(o.get("obstruction_category", "—")), small_style),
                Paragraph(ov_str, small_style),
                Paragraph(_escape(o.get("manual_verification_status", "—")), small_style),
            ])
        o_table = Table(o_rows, colWidths=[4.0 * cm, 3.6 * cm, 2.8 * cm, 2.8 * cm, 3.8 * cm])
        o_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("FONTSIZE", (0, 0), (-1, 0), 8),
            ("PADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(o_table)

    ms_out = mod_out.get("missing_sign", {})
    ms_findings = ms_out.get("findings", []) if isinstance(ms_out, dict) else []
    if ms_findings:
        story.append(Paragraph("Missing-Sign Inventory Comparison", section_style))
        m_rows = [["Expected Sign", "Observed Status", "Inventory Source", "Verification"]]
        for mf in ms_findings[:25]:
            m_rows.append([
                Paragraph(_escape(mf.get("expected_sign", "")), small_style),
                Paragraph(_escape(mf.get("observed_status", "")), small_style),
                Paragraph(_escape(mf.get("inventory_source", "")), small_style),
                Paragraph(_escape(mf.get("verification_status", "pending")), small_style),
            ])
        m_table = Table(m_rows, colWidths=[3.8 * cm, 4.4 * cm, 5.4 * cm, 3.4 * cm])
        m_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("FONTSIZE", (0, 0), (-1, 0), 8),
            ("PADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(m_table)

    # ------------------------------------------------------------------
    # C. Detailed Findings
    # ------------------------------------------------------------------
    risk_out = record.module_outputs.get("risk", {}) if isinstance(record.module_outputs, dict) else {}
    findings: List[Dict] = risk_out.get("findings", []) if isinstance(risk_out, dict) else []
    story.append(Paragraph("C. Detailed Findings", section_style))
    if findings:
        f_rows = [["Sign / Category", "Source", "Confidence", "Explanation & Evidence", "Time / Frame"]]
        for f in findings[:50]:
            ev_refs = ", ".join(str(r) for r in (f.get("evidence_refs", []) or [])[:3]) or "—"
            conf_val = f.get("confidence")
            conf_str = f"{float(conf_val):.2f}" if conf_val is not None else "N/A"
            ts_str = str(f.get("created_at", "—"))[:19]
            f_rows.append([
                Paragraph(f"<b>{_escape(f.get('deficiency_category', ''))}</b><br/>{_escape(f.get('finding_id', ''))}", small_style),
                Paragraph(_escape(f.get("source_module", "")), small_style),
                Paragraph(conf_str, small_style),
                Paragraph(f"{_escape(f.get('priority_explanation', ''))}<br/><i>Evidence:</i> {_escape(ev_refs)}", small_style),
                Paragraph(_escape(ts_str), small_style),
            ])
        f_table = Table(f_rows, colWidths=[3.0 * cm, 2.5 * cm, 1.7 * cm, 7.3 * cm, 2.5 * cm])
        f_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("FONTSIZE", (0, 0), (-1, 0), 8),
            ("PADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(f_table)
    else:
        story.append(Paragraph("No detailed deficiency findings recorded for this inspection.", body_style))

    # ------------------------------------------------------------------
    # D. Distance Assessment (only included when actual distance data exists)
    # ------------------------------------------------------------------
    dist_raw = record.module_outputs.get("distance", []) if isinstance(record.module_outputs, dict) else []
    dist_list = [dist_raw] if isinstance(dist_raw, dict) else (dist_raw if isinstance(dist_raw, list) else [])
    if dist_list:
        story.append(Paragraph("D. Warning-Distance Assessment", section_style))
        d_rows = [["Sign → Hazard", "Method", "Distance", "Uncertainty", "Reference", "Status"]]
        for d in dist_list:
            val = d.get("calculated_distance")
            unit = d.get("units", "")
            unc = d.get("measurement_uncertainty")
            d_rows.append([
                Paragraph(f"{_escape(d.get('sign_id', ''))} → {_escape(d.get('hazard_id', 'Unmatched'))}", small_style),
                Paragraph(_escape(d.get("measurement_method", "")), small_style),
                Paragraph(f"{val} {unit}" if val is not None else "Unavailable", small_style),
                Paragraph(f"±{unc} {unit}" if unc is not None else "N/A", small_style),
                Paragraph(_escape(d.get("reference_requirement", "Unavailable")), small_style),
                Paragraph(_escape(d.get("adequacy_assessment", "")), small_style),
            ])
        d_table = Table(d_rows, colWidths=[2.8 * cm, 2.5 * cm, 2.1 * cm, 2.0 * cm, 4.3 * cm, 3.3 * cm])
        d_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("FONTSIZE", (0, 0), (-1, 0), 8),
            ("PADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(d_table)

    # ------------------------------------------------------------------
    # E. Corrective Actions & Inspector Verification
    # ------------------------------------------------------------------
    ver_state = get_verification_state(record)
    ver_msg = verification_status_message(ver_state)
    story.append(Paragraph("E. Corrective Actions &amp; Inspector Verification", section_style))

    ver_summary_rows = [
        ["Final Verification Status", _escape(ver_state.get("status", "Pending Inspector Review"))],
        ["Verification Choice", _escape(ver_state.get("choice", "PENDING"))],
        ["Summary", _escape(ver_msg)],
        ["Verified By", _escape(ver_state.get("inspector_name") or "Pending")],
        ["Verification Timestamp", _escape((ver_state.get("verified_at") or "Pending")[:19].replace("T", " "))],
    ]
    if ver_state.get("confirmation_comment"):
        ver_summary_rows.append(["Inspector Comment", _escape(ver_state["confirmation_comment"])])
    ver_table = Table(ver_summary_rows, colWidths=[4.8 * cm, 12.2 * cm])
    ver_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f1f5f9")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("PADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(ver_table)

    corrections = ver_state.get("corrections", []) or []
    if corrections:
        story.append(Spacer(1, 6))
        story.append(Paragraph("<b>Inspector Corrections (Original AI Findings Preserved Above)</b>", small_style))
        c_rows = [["Finding ID", "Original → Corrected", "Severity", "Location &amp; Explanation", "Inspector / Time"]]
        for corr in corrections:
            cat_str = f"{_escape(corr.get('original_category', '—'))} → {_escape(corr.get('corrected_category', '—'))}"
            if corr.get("other_description"):
                cat_str += f" ({_escape(corr['other_description'])})"
            c_rows.append([
                Paragraph(_escape(corr.get("finding_id", "GENERAL")), small_style),
                Paragraph(cat_str, small_style),
                Paragraph(_escape(corr.get("severity", "—")), small_style),
                Paragraph(f"{_escape(corr.get('location', ''))} {_escape(corr.get('explanation', ''))}", small_style),
                Paragraph(f"{_escape(corr.get('inspector_name', ''))}<br/>{_escape(str(corr.get('timestamp', ''))[:19])}", small_style),
            ])
        c_table = Table(c_rows, colWidths=[2.6 * cm, 4.4 * cm, 1.8 * cm, 5.2 * cm, 3.0 * cm])
        c_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#b45309")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("FONTSIZE", (0, 0), (-1, 0), 8),
            ("PADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(c_table)

    add_defects = ver_state.get("additional_defects", []) or []
    if add_defects:
        story.append(Spacer(1, 6))
        story.append(Paragraph("<b>Additional Defects Reported by Inspector</b>", small_style))
        ad_rows = [["Defect ID", "Category", "Severity", "Location &amp; Description", "Inspector / Time"]]
        for ad in add_defects:
            cat_str = _escape(ad.get("category", ""))
            if ad.get("other_description"):
                cat_str += f" ({_escape(ad['other_description'])})"
            ad_rows.append([
                Paragraph(_escape(ad.get("defect_id", "")), small_style),
                Paragraph(cat_str, small_style),
                Paragraph(_escape(ad.get("severity", "—")), small_style),
                Paragraph(f"{_escape(ad.get('location', ''))} {_escape(ad.get('description', ''))}", small_style),
                Paragraph(f"{_escape(ad.get('inspector_name', ''))}<br/>{_escape(str(ad.get('timestamp', ''))[:19])}", small_style),
            ])
        ad_table = Table(ad_rows, colWidths=[2.4 * cm, 4.0 * cm, 1.8 * cm, 5.8 * cm, 3.0 * cm])
        ad_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#991b1b")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("FONTSIZE", (0, 0), (-1, 0), 8),
            ("PADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(ad_table)

    if findings or record.comments or record.notes:
        story.append(Spacer(1, 6))
        if findings:
            a_rows = [["Finding", "Priority", "Verification", "Action Status", "Recommended Action"]]
            for f in findings[:50]:
                a_rows.append([
                    Paragraph(_escape(f.get("finding_id", "")), small_style),
                    Paragraph(_escape(f.get("priority", "")), small_style),
                    Paragraph(_escape(f.get("verification_status", "pending")), small_style),
                    Paragraph(_escape(f.get("action_status", "pending")), small_style),
                    Paragraph(_escape(f.get("recommendation", "")), small_style),
                ])
            a_table = Table(a_rows, colWidths=[2.7 * cm, 3.0 * cm, 2.5 * cm, 2.3 * cm, 6.5 * cm])
            a_table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("FONTSIZE", (0, 0), (-1, 0), 8),
                ("PADDING", (0, 0), (-1, -1), 4),
            ]))
            story.append(a_table)

        if record.notes:
            story.append(Spacer(1, 6))
            story.append(Paragraph(f"<b>Inspection Notes:</b> {_escape(record.notes)}", small_style))
        for c in record.comments:
            story.append(Paragraph(f"&bull; {_escape(c)}", small_style))

    # Evidence images (only existing files on disk)
    valid_imgs = [Path(p) for p in record.evidence_paths if p and Path(p).is_file()]
    if valid_imgs:
        from PIL import Image as _PILImage

        story.append(Paragraph("Supporting Evidence Images", section_style))
        for img_path in valid_imgs[:4]:
            try:
                with _PILImage.open(img_path) as _chk:
                    _chk.verify()
                story.append(RLImage(str(img_path), width=12 * cm, height=7 * cm, kind="proportional"))
                story.append(Paragraph(_escape(img_path.name), small_style))
                story.append(Spacer(1, 6))
            except Exception:
                story.append(Paragraph(f"(Evidence image unreadable: {_escape(img_path.name)})", small_style))

    # ------------------------------------------------------------------
    # F. Technical Notes
    # ------------------------------------------------------------------
    story.append(Paragraph("F. Technical Notes &amp; Limitations", section_style))
    tech_rows = [
        ["Platform Version", f"RoadSafe AI v{app_version}"],
        ["Model Version", model_version],
        ["Report Generated At", record.updated_at],
        ["Known Limitations", (
            "1) Priorities reflect inspection urgency, not crash probabilities. "
            "2) Bounding-box overlaps are 2D approximations, not true 3D occlusion. "
            "3) Condition anomalies use explainable CV heuristics without a trained damage classifier. "
            "4) Sample inventories and unverified distance references must be replaced with authoritative standards before operational sign-off."
        )],
    ]
    tech_table = Table(tech_rows, colWidths=[4.2 * cm, 12.8 * cm])
    tech_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f8fafc")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(tech_table)
    return story


def generate_inspection_pdf_bytes(
    record: StoredInspectionRecord,
    app_version: str = "1.1.0",
    model_version: str = "Configured externally (no weights bundled)",
) -> bytes:
    """Render an evidence-based 6-section inspection PDF report directly to bytes."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.8 * cm,
        title=f"RoadSafe AI Inspection Report - {record.inspection_id}",
    )
    doc.build(_build_pdf_story(record, app_version=app_version, model_version=model_version))
    return buffer.getvalue()


def generate_inspection_pdf(
    record: StoredInspectionRecord,
    output_path: Path,
    app_version: str = "1.1.0",
    model_version: str = "Configured externally (no weights bundled)",
) -> Path:
    """Generate and save a 6-section ReportLab PDF inspection report."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(
        generate_inspection_pdf_bytes(record, app_version=app_version, model_version=model_version)
    )
    return output_path
