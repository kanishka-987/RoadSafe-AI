"""Primary user-facing views for the RoadSafe AI inspection platform.

Contains:
    - Overview Dashboard (real KPIs, interactive cards, activity, reports, charts)
    - New Inspection (connected 9-stage guided workflow)
    - Inspection Reports (PDF, JSON, and CSV exports)
    - Inspection History (search, filter, sort, expandable details, safe updates)
    - Geographical Map (interactive map of real GPS-tagged inspections)
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import plotly.express as px
import streamlit as st

from config.settings import AppSettings
from dashboard.components.layout import (
    navigate_to,
    render_page_header,
    render_workflow_tracker,
)
from dashboard.components.sample_library import render_sample_video_selector
from dashboard.components.views import load_cached_detector
from modules.detection import (
    DetectionError,
    IncompatibleModelError,
    ModelNotFoundError,
    draw_detections,
    image_to_png_bytes,
)
from modules.missing_sign import (
    assess_missing_signs,
    extract_observations_from_video_result,
    load_inventory,
)
from modules.obstruction import (
    assess_detection_result_obstructions,
    assess_video_obstructions,
)
from modules.reporting import (
    InspectionDatabase,
    StoredInspectionRecord,
    build_pydeck_map,
    compute_portfolio_metrics,
    detections_to_df,
    extract_map_records,
    generate_inspection_pdf,
    generate_inspection_pdf_bytes,
    history_to_df,
    list_inspection_records,
    missing_signs_to_df,
    obstructions_to_df,
    risk_to_df,
    safe_output_path,
    sanitize_inspection_id,
    save_inspection_record,
    update_inspection_record,
    validate_gps_pair,
    visibility_to_df,
)
from modules.reporting.conclusion import (
    STATE_OBSERVED,
    STATE_POTENTIALLY_MISSING,
    build_ai_inspection_conclusion,
    extract_expandable_findings,
)
from modules.reporting.verification import (
    DEFECT_CATEGORIES,
    SEVERITY_LEVELS,
    VERIFICATION_STATUSES,
    apply_no_correction,
    apply_yes_confirmation,
    get_verification_state,
    save_inspector_evidence_image,
    verification_status_message,
)
from modules.risk_assessment import (
    assess_inspection_risks,
    from_missing_sign_finding,
    from_obstruction_assessment,
    from_visibility_assessment,
)
from modules.video_processing import (
    FrameSamplingConfig,
    InvalidVideoError,
    VideoProcessingError,
    process_road_video,
    temporary_video_file,
    validate_video_file,
)
from modules.visibility import (
    assess_detection_result,
    assess_video_inspection,
)
from utils.file_manager import list_model_weights
from utils.validators import validate_image_bytes


_STATUS_LABELS: Dict[str, str] = {
    "saved": "Saved",
    "in_review": "In Review",
    "completed": "Completed",
    "reinspection_requested": "Reinspection Requested",
}


def render_overview_dashboard_page(app_settings: AppSettings) -> None:
    """Render the clean, executive RoadSafe AI Overview Dashboard."""
    records, warnings = list_inspection_records(app_settings.inspections_store_dir)
    for w in warnings:
        st.warning(w)

    metrics = compute_portfolio_metrics(records)
    found_weights = list_model_weights(app_settings)

    # Welcome header + prominent Start New Inspection action
    h_left, h_right = st.columns([3.0, 1.2], vertical_alignment="center")
    with h_left:
        render_page_header(
            "Welcome to RoadSafe AI",
            "Review road signage inspections, monitor pending verifications, prioritise "
            "findings requiring attention, and generate audit-ready reports.",
        )
    with h_right:
        if st.button("➕  Start New Inspection", type="primary", width="stretch", key="ov_cta_new"):
            navigate_to("New Inspection")
        q1, q2 = st.columns(2)
        if q1.button("History", width="stretch", key="ov_cta_hist"):
            navigate_to("Inspection History")
        if q2.button("Reports", width="stretch", key="ov_cta_rep"):
            navigate_to("Inspection Reports")

    # Primary interactive KPI cards (backed strictly by real stored records)
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f'<div class="rs-card">'
            f'<div class="rs-card-label">Total Inspections</div>'
            f'<div class="rs-card-value">{metrics["total_inspections"]}</div>'
            f'<div class="rs-card-hint">Archived road surveys</div>'
            f"</div>",
            unsafe_allow_html=True,
        )
        if st.button("View Inspection History →", width="stretch", key="kpi_go_hist"):
            navigate_to("Inspection History")
    with k2:
        st.markdown(
            f'<div class="rs-card">'
            f'<div class="rs-card-label">Pending Verification</div>'
            f'<div class="rs-card-value">{metrics["pending_verifications"]}</div>'
            f'<div class="rs-card-hint">Awaiting inspector review</div>'
            f"</div>",
            unsafe_allow_html=True,
        )
        if st.button("Review Pending Items →", width="stretch", key="kpi_go_verif"):
            navigate_to("Inspection History")
    with k3:
        st.markdown(
            f'<div class="rs-card">'
            f'<div class="rs-card-label">Findings Requiring Attention</div>'
            f'<div class="rs-card-value">{metrics["high_priority_findings"]}</div>'
            f'<div class="rs-card-hint">High &amp; critical urgency</div>'
            f"</div>",
            unsafe_allow_html=True,
        )
        if st.button("Open Risk Assessment →", width="stretch", key="kpi_go_risk"):
            navigate_to("Risk Assessment")
    with k4:
        st.markdown(
            f'<div class="rs-card">'
            f'<div class="rs-card-label">Completed Actions</div>'
            f'<div class="rs-card-value">{metrics["completed_actions"]}</div>'
            f'<div class="rs-card-hint">Verified &amp; closed items</div>'
            f"</div>",
            unsafe_allow_html=True,
        )
        if st.button("Open Reports →", width="stretch", key="kpi_go_rep"):
            navigate_to("Inspection Reports")

    # Compact secondary metrics row
    s1, s2, s3 = st.columns(3)
    s1.metric("Unique Signs Observed", str(metrics["unique_signs_observed"]))
    s2.metric("Potential Deficiencies", str(metrics["potential_deficiencies"]))
    s3.metric(
        "Detection Model",
        "Ready" if found_weights else "Not Configured",
        help=(
            "Trained traffic-sign detection weights must be installed in Settings "
            "before automated sign recognition can run on road images or videos."
        ),
    )

    if not found_weights:
        st.info(
            "**Detection model not yet configured.** Automated traffic-sign recognition "
            "requires validated Indian traffic-sign weights. All other inspection analysis, "
            "reporting, and history tools remain available."
        )

    # Visual connected workflow summary
    st.markdown("#### Inspection Workflow")
    render_workflow_tracker(active_step=1, completed_steps=0)

    # Real data sections vs clean empty state
    if not records:
        st.markdown(
            """
            <div class="rs-card" style="text-align:center; padding:1.9rem 1.5rem;">
                <h4 style="margin:0 0 0.35rem 0;">No Inspection Records Yet</h4>
                <p style="color:#64748b; margin:0; font-size:0.92rem;">
                    Start your first road inspection to populate activity trends, status
                    summaries, priority charts, and downloadable PDF reports.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        left_panel, right_panel = st.columns([1.45, 1.0])
        with left_panel:
            st.markdown("#### Recent Inspection Activity")
            recent_rows = [
                {
                    "Inspection ID": r.inspection_id,
                    "Road": r.road_name,
                    "Segment": r.segment_id,
                    "Date": r.inspection_date,
                    "Findings": r.potential_deficiencies,
                    "Status": _STATUS_LABELS.get(r.status, r.status),
                    "Assessment": build_ai_inspection_conclusion(r)["assessment_status"],
                }
                for r in records[:8]
            ]
            st.dataframe(pd.DataFrame(recent_rows), width="stretch", hide_index=True)

        with right_panel:
            st.markdown("#### Inspection Status Overview")
            status_counts = Counter(_STATUS_LABELS.get(r.status, r.status) for r in records)
            st_df = pd.DataFrame(
                [{"Status": k, "Count": v} for k, v in sorted(status_counts.items())]
            )
            fig_st = px.pie(
                st_df,
                names="Status",
                values="Count",
                hole=0.52,
                color_discrete_sequence=["#1e3a5f", "#2563eb", "#16a34a", "#d97706"],
            )
            fig_st.update_layout(height=250, margin=dict(l=8, r=8, t=8, b=8))
            st.plotly_chart(fig_st, width="stretch")

        # Recent Reports from SQLite when available
        try:
            db = InspectionDatabase(app_settings.sqlite_db_path)
            recent_reports: List[Dict[str, str]] = []
            for r in records[:10]:
                for ref in db.list_report_references(r.inspection_id):
                    recent_reports.append(
                        {
                            "Inspection ID": r.inspection_id,
                            "Road": r.road_name,
                            "Format": ref.get("report_format", "pdf").upper(),
                            "Generated": str(ref.get("created_at", ""))[:19],
                        }
                    )
            st.markdown("#### Recent Reports")
            if recent_reports:
                st.dataframe(pd.DataFrame(recent_reports[:6]), width="stretch", hide_index=True)
            else:
                st.caption("No PDF reports saved yet. Generate reports from **Inspection Reports**.")
        except Exception:
            st.caption("Report log unavailable right now.")

        ch1, ch2 = st.columns(2)
        with ch1:
            st.markdown("#### Findings by Category")
            cat_data = metrics["deficiencies_by_category"]
            if cat_data:
                df = pd.DataFrame([{"Category": k, "Count": v} for k, v in sorted(cat_data.items())])
                fig = px.bar(df, x="Category", y="Count", text="Count", color_discrete_sequence=["#2563eb"])
                fig.update_layout(height=270, margin=dict(l=10, r=10, t=10, b=10))
                st.plotly_chart(fig, width="stretch")
            else:
                st.caption("No findings recorded yet.")

        with ch2:
            st.markdown("#### Priority Distribution")
            prio_data = metrics["priority_distribution"]
            if prio_data:
                df = pd.DataFrame([{"Priority": k, "Count": v} for k, v in prio_data.items()])
                fig = px.pie(
                    df,
                    names="Priority",
                    values="Count",
                    hole=0.45,
                    color_discrete_sequence=["#dc2626", "#d97706", "#2563eb", "#16a34a", "#64748b"],
                )
                fig.update_layout(height=270, margin=dict(l=10, r=10, t=10, b=10))
                st.plotly_chart(fig, width="stretch")
            else:
                st.caption("No prioritised findings recorded yet.")

        ch3, ch4 = st.columns(2)
        with ch3:
            st.markdown("#### Inspection Activity Over Time")
            act_data = metrics["activity_by_date"]
            if act_data:
                df = pd.DataFrame([{"Date": k, "Inspections": v} for k, v in act_data.items()])
                fig = px.bar(df, x="Date", y="Inspections", text="Inspections", color_discrete_sequence=["#0f2544"])
                fig.update_layout(height=260, margin=dict(l=10, r=10, t=10, b=10))
                st.plotly_chart(fig, width="stretch")
            else:
                st.caption("No dated inspection activity yet.")

        with ch4:
            st.markdown("#### Sign-Class Distribution")
            sign_data = metrics["sign_class_distribution"]
            if sign_data:
                df = pd.DataFrame([{"Sign Class": k, "Count": v} for k, v in sorted(sign_data.items())])
                fig = px.bar(df, x="Sign Class", y="Count", text="Count", color_discrete_sequence=["#3b82f6"])
                fig.update_layout(height=260, margin=dict(l=10, r=10, t=10, b=10))
                st.plotly_chart(fig, width="stretch")
            else:
                st.caption("No sign detections recorded yet.")

    # Optional Reference Demonstration Gallery (strictly separated from real records)
    val_summary_path = app_settings.outputs_dir / "validation" / "validation_summary.json"
    if val_summary_path.is_file():
        st.divider()
        with st.expander(
            "Reference Demonstration Scenarios (Simulated — Separate from Inspection Records)",
            expanded=False,
        ):
            st.markdown(
                '<div class="rs-notice-box"><b>Reference Notice:</b> These four controlled '
                "examples use <b>simulated test fixtures</b> and are completely separate from "
                "your saved inspection records and dashboard statistics.</div>",
                unsafe_allow_html=True,
            )
            try:
                summary = json.loads(val_summary_path.read_text(encoding="utf-8"))
                scenario_tabs = st.tabs([
                    "Missing Warning Sign",
                    "Obstructed Sign",
                    "Warning Distance (Simulated)",
                    "Poor Visibility",
                ])
                scenarios = summary.get("scenarios", [])
                if len(scenarios) >= 4:
                    with scenario_tabs[0]:
                        s1 = scenarios[0]
                        out1 = s1.get("actual_output", {})
                        st.write("Demonstrates inventory comparison and inspector verification.")
                        st.dataframe(
                            pd.DataFrame(
                                [
                                    {"Expected Sign": k, "Observed Status": v}
                                    for k, v in out1.get("status_by_sign", {}).items()
                                ]
                            ),
                            width="stretch",
                            hide_index=True,
                        )
                    with scenario_tabs[1]:
                        s2 = scenarios[1]
                        out2 = s2.get("actual_output", {})
                        st.write("Demonstrates clear control vs foliage-occluded warning sign.")
                        c_l, c_r = st.columns(2)
                        clr_p = app_settings.outputs_dir / "validation" / "scenario_2_obstructed_sign" / "input_clear_synthetic.png"
                        ev_p = out2.get("evidence_image_path", "")
                        if clr_p.is_file():
                            c_l.image(str(clr_p), caption="Clear Control Sign", width="stretch")
                        if ev_p and Path(ev_p).is_file():
                            c_r.image(str(ev_p), caption="Detected Foliage Obstruction", width="stretch")
                    with scenario_tabs[2]:
                        s3 = scenarios[2]
                        out3 = s3.get("actual_output", {})
                        st.write("Simulated ground-truth distance compared against configured reference.")
                        sch_p = out3.get("schematic_path", "")
                        if sch_p and Path(sch_p).is_file():
                            st.image(str(sch_p), caption="Simulated Distance Schematic", width="stretch")
                        m1, m2, m3 = st.columns(3)
                        m1.metric("Simulated Distance", f"{out3.get('calculated_distance_m')} m")
                        m2.metric("Uncertainty", f"±{out3.get('measurement_uncertainty_m')} m")
                        m3.metric("Assessment", str(out3.get("adequacy_assessment", "")))
                    with scenario_tabs[3]:
                        s4 = scenarios[3]
                        out4 = s4.get("actual_output", {})
                        st.write("Image-quality measurements across five controlled visibility conditions.")
                        strip_p = out4.get("comparison_strip_path", "")
                        if strip_p and Path(strip_p).is_file():
                            st.image(str(strip_p), caption="Visibility Condition Comparison", width="stretch")
                        rows4 = out4.get("rows", [])
                        if rows4:
                            st.dataframe(pd.DataFrame(rows4), width="stretch", hide_index=True)
            except Exception as exc:
                st.warning(f"Unable to load reference scenarios: {exc}")


def render_new_inspection_page(app_settings: AppSettings) -> None:
    """Render the unified 9-stage guided inspection workflow."""
    render_page_header(
        "New Road Inspection",
        "Complete a connected road-signage audit: enter segment details, upload media, "
        "run selected analyses, review evidence, verify findings, and save an audit-ready report.",
    )

    if "new_insp_default_id" not in st.session_state:
        st.session_state["new_insp_default_id"] = f"INSP_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    pending = st.session_state.get("pending_inspection_record")
    last_saved = st.session_state.get("last_saved_inspection")

    # Compute visual tracker position dynamically
    if last_saved is not None and pending is None:
        render_workflow_tracker(active_step=9, completed_steps=9)
    elif pending is not None:
        render_workflow_tracker(active_step=8, completed_steps=7)
    else:
        render_workflow_tracker(active_step=1, completed_steps=0)

    # Stage 1: Inspection Details
    st.markdown("### 1. Inspection Details")
    i1, i2, i3 = st.columns(3)
    inspection_id = i1.text_input(
        "Inspection ID *",
        value=st.session_state["new_insp_default_id"],
        help="Unique identifier used to track evidence, history, and PDF reports.",
        key="ni_id",
    )
    road_name = i2.text_input("Road Name *", value="", placeholder="e.g., NH-48 Section 4", key="ni_road")
    segment_id = i3.text_input(
        "Road-Segment ID *",
        value="",
        placeholder="e.g., SEG-001",
        help="Matches road-segment records in an optional sign inventory.",
        key="ni_seg",
    )

    i4, i5, i6 = st.columns(3)
    location = i4.text_input("Location / Chainage", value="", placeholder="e.g., km 12.4 – km 14.0", key="ni_loc")
    insp_date = i5.date_input("Inspection Date", value=date.today(), key="ni_date")
    inspector_name = i6.text_input("Inspector Name *", value="", key="ni_inspector")
    inspector_org = st.text_input("Authority / Organisation", value="", placeholder="e.g., Highway Maintenance Division", key="ni_org")

    # Stage 2: Upload Road Media
    st.markdown("### 2. Upload Road Media & Optional Context")
    u1, u2 = st.columns(2)
    input_mode = u1.radio("Media Type", options=["Road Video", "Road Image"], horizontal=True, key="ni_type")
    media_file = u1.file_uploader(
        f"Drag & drop or browse {input_mode.lower()}",
        type=None,
        help="Supported images: JPG, PNG, BMP, WEBP. Supported videos: MP4, AVI, MOV, MKV, WEBM.",
        key="ni_media",
    )
    inv_file = u2.file_uploader(
        "Optional Sign Inventory (CSV / JSON)",
        type=["csv", "json"],
        help="Used to compare expected signage against observed detections.",
        key="ni_inv",
    )
    gps_note = u2.text_input(
        "Optional GPS Start/End Coordinates",
        value="",
        placeholder="e.g., 19.0760, 72.8777 -> 19.0820, 72.8850",
        help="Latitude/longitude in decimal degrees. Leave blank if unavailable; coordinates are never guessed.",
        key="ni_gps",
    )

    selected_sample = render_sample_video_selector(
        app_settings=app_settings,
        key_prefix="ni",
        heading="Try a Sample Inspection",
    )
    if selected_sample is not None:
        st.info(
            f"Loaded synthetic sample video: **{selected_sample.get('title')}** "
            "(will be processed through the real pipeline and labelled as simulated)."
        )

    # Analysis selection
    st.markdown("### 3. Analysis Scope")
    o1, o2, o3, o4 = st.columns(4)
    run_visibility = o1.checkbox("Visibility & Condition", value=True, key="ni_opt_vis")
    run_obstruction = o2.checkbox("Obstruction Check", value=True, key="ni_opt_obs")
    run_missing = o3.checkbox("Missing Sign Check", value=True, key="ni_opt_ms")
    run_risk = o4.checkbox("Risk Prioritisation", value=True, key="ni_opt_risk")

    found_weights = list_model_weights(app_settings)
    w_options = [str(p) for p in found_weights] or [str(app_settings.default_model_weights_path)]
    selected_weights = st.selectbox(
        "Detection Model",
        options=w_options,
        format_func=lambda p: Path(p).name if Path(p).exists() else "No compatible weights installed",
        help="Select a traffic-sign-trained detection model configured in Settings.",
        key="ni_weights",
    )
    notes = st.text_area("Inspection Notes", value="", placeholder="Weather, traffic conditions, or field observations...", key="ni_notes")

    # Quick navigation links to standalone analysis tools
    with st.expander("Open Individual Analysis Tools Directly"):
        n1, n2, n3, n4 = st.columns(4)
        if n1.button("Sign Detection", width="stretch", key="ni_jmp_det"):
            navigate_to("Traffic Sign Detection")
        if n2.button("Visibility & Condition", width="stretch", key="ni_jmp_vis"):
            navigate_to("Sign Visibility & Condition")
        if n3.button("Warning Distance", width="stretch", key="ni_jmp_dist"):
            navigate_to("Warning Distance Assessment")
        if n4.button("Risk Assessment", width="stretch", key="ni_jmp_risk"):
            navigate_to("Risk Assessment")

    # Run inspection
    st.markdown("### 4. Run Inspection Analysis")
    if st.button("Start Inspection Analysis", type="primary", key="ni_start_btn"):
        errors: List[str] = []
        safe_id = sanitize_inspection_id(inspection_id)
        if not road_name.strip():
            errors.append("Road Name is required.")
        if not segment_id.strip():
            errors.append("Road-Segment ID is required.")
        if not inspector_name.strip():
            errors.append("Inspector Name is required.")
        if media_file is None and selected_sample is None:
            errors.append(f"Please upload a {input_mode.lower()} file or select a sample video.")
        if (app_settings.inspections_store_dir / f"{safe_id}.json").exists():
            errors.append(f"Inspection ID '{safe_id}' already exists. Please use a unique ID.")

        if errors:
            for e in errors:
                st.error(e)
            return

        st.session_state.pop("last_saved_inspection", None)
        using_sample = media_file is None and selected_sample is not None
        if using_sample:
            sample_abs = app_settings.project_root / str(selected_sample["path"])
            media_name = sample_abs.name
            raw_bytes = sample_abs.read_bytes()
            effective_mode = "Road Video"
            sample_inv_rel = selected_sample.get("inventory_file")
        else:
            media_name = media_file.name
            raw_bytes = media_file.getvalue()
            effective_mode = input_mode
            sample_inv_rel = None

        progress = st.progress(0.0, text="Validating uploaded media...")
        sign_counts: Dict[str, int] = {}
        def_cat_counts: Dict[str, int] = {}
        prio_counts: Dict[str, int] = {}
        evidence_paths: List[str] = []
        mod_outputs: Dict[str, Any] = {"gps_note": gps_note}
        if using_sample:
            mod_outputs["is_simulated"] = True
            mod_outputs["sample_source"] = str(selected_sample.get("path", ""))
        unique_signs = 0
        total_dets = 0
        candidates = []

        try:
            if effective_mode == "Road Image":
                v_check = validate_image_bytes(raw_bytes, media_name, app_settings)
                if not v_check.is_valid:
                    progress.empty()
                    st.error(v_check.message)
                    return

                progress.progress(0.25, text="Running traffic sign detection...")
                det_res = None
                try:
                    detector = load_cached_detector(
                        weights_path=Path(selected_weights),
                        app_settings=app_settings,
                    )
                    det_res = detector.detect_image(raw_bytes, image_id=media_file.name)
                except (ModelNotFoundError, IncompatibleModelError, DetectionError) as exc:
                    st.warning(f"Automated sign detection unavailable: {exc}")
                    mod_outputs["detection_status"] = str(exc)

                if det_res is not None:
                    total_dets = det_res.count
                    unique_signs = len(det_res.class_counts())
                    sign_counts = det_res.class_counts()
                    mod_outputs["detection"] = det_res.to_dict()

                    ann_path = app_settings.detection_outputs_dir / safe_id / f"annotated_{Path(media_file.name).stem}.png"
                    ann_path.parent.mkdir(parents=True, exist_ok=True)
                    ann_img = draw_detections(raw_bytes, det_res)
                    ann_path.write_bytes(image_to_png_bytes(ann_img))
                    evidence_paths.append(str(ann_path))

                    if run_visibility:
                        progress.progress(0.55, text="Assessing sign visibility & condition...")
                        from io import BytesIO
                        from PIL import Image
                        pil_img = Image.open(BytesIO(raw_bytes)).convert("RGB")
                        vis_list = assess_detection_result(
                            pil_img, det_res, inspection_id=safe_id,
                            save_crops_dir=app_settings.visibility_outputs_dir / safe_id / "crops",
                        )
                        mod_outputs["visibility"] = [v.to_dict() for v in vis_list]
                        for v in vis_list:
                            c = from_visibility_assessment(v, segment_id=segment_id)
                            if c:
                                candidates.append(c)

                    if run_obstruction:
                        progress.progress(0.75, text="Analysing potential obstructions...")
                        from io import BytesIO
                        from PIL import Image
                        pil_img = Image.open(BytesIO(raw_bytes)).convert("RGB")
                        obs_list = assess_detection_result_obstructions(
                            pil_img, det_res, inspection_id=safe_id,
                            evidence_output_dir=app_settings.obstruction_outputs_dir / safe_id,
                        )
                        mod_outputs["obstruction"] = [o.to_dict() for o in obs_list]
                        for o in obs_list:
                            c = from_obstruction_assessment(o, segment_id=segment_id)
                            if c:
                                candidates.append(c)

            else:
                progress.progress(0.15, text="Validating & extracting video frames...")
                with temporary_video_file(raw_bytes, media_name, app_settings) as tmp_vid:
                    ok, msg, _ = validate_video_file(tmp_vid, app_settings)
                    if not ok:
                        progress.empty()
                        st.error(msg)
                        return

                    def _cb(pct: float, text: str) -> None:
                        progress.progress(0.15 + pct * 0.50, text=text)

                    vid_res = process_road_video(
                        video_path=tmp_vid,
                        sampling_config=FrameSamplingConfig(
                            frame_interval=app_settings.frame_sample_interval,
                            max_frames=min(60, app_settings.max_video_frames),
                            resize_max_width=app_settings.default_video_resize_width,
                        ),
                        weights_path=Path(selected_weights),
                        inspection_id=safe_id,
                        progress_callback=_cb,
                        app_settings=app_settings,
                    )
                st.session_state["last_video_inspection"] = vid_res
                mod_outputs["video"] = vid_res.to_dict()
                total_dets = vid_res.frame_level_detections_total
                unique_signs = vid_res.unique_track_count or 0
                for rec in vid_res.frames:
                    if rec.frame_info.saved_annotated_path:
                        evidence_paths.append(rec.frame_info.saved_annotated_path)
                    for d in rec.detections:
                        cname = d.get("class_name", "Unknown")
                        sign_counts[cname] = sign_counts.get(cname, 0) + 1

                if not vid_res.model_available:
                    st.warning(f"Frames extracted without sign detections: {vid_res.model_status_message}")

                if run_visibility and total_dets > 0:
                    progress.progress(0.70, text="Assessing sign visibility across frames...")
                    vis_rep = assess_video_inspection(vid_res, app_settings=app_settings)
                    st.session_state["last_visibility_report"] = vis_rep
                    mod_outputs["visibility_report"] = vis_rep["json_report_path"]
                    mod_outputs["visibility"] = [v.to_dict() for v in vis_rep["assessments"]]
                    for v in vis_rep["assessments"]:
                        c = from_visibility_assessment(v, segment_id=segment_id)
                        if c:
                            candidates.append(c)

                if run_obstruction and total_dets > 0:
                    progress.progress(0.80, text="Analysing potential obstructions across frames...")
                    obs_rep = assess_video_obstructions(vid_res, app_settings=app_settings)
                    st.session_state["last_obstruction_report"] = obs_rep
                    mod_outputs["obstruction_report"] = obs_rep["json_report_path"]
                    mod_outputs["obstruction"] = [o.to_dict() for o in obs_rep["assessments"]]
                    for o in obs_rep["assessments"]:
                        c = from_obstruction_assessment(o, segment_id=segment_id)
                        if c:
                            candidates.append(c)

                if run_missing and (inv_file is not None or sample_inv_rel):
                    progress.progress(0.88, text="Checking expected signs against inventory...")
                    inv_dir = app_settings.missing_sign_outputs_dir / safe_id
                    inv_dir.mkdir(parents=True, exist_ok=True)
                    if inv_file is not None:
                        tmp_inv = safe_output_path(inv_dir, inv_file.name)
                        tmp_inv.write_bytes(inv_file.getvalue())
                    else:
                        sample_inv_path = app_settings.project_root / str(sample_inv_rel)
                        tmp_inv = safe_output_path(inv_dir, sample_inv_path.name)
                        tmp_inv.write_bytes(sample_inv_path.read_bytes())
                    segs = load_inventory(tmp_inv)
                    seg = next((s for s in segs if s.segment_id == segment_id), segs[0] if segs else None)
                    if seg is not None:
                        obs_ev, cov = extract_observations_from_video_result(vid_res)
                        ms_rep = assess_missing_signs(
                            seg, obs_ev, cov, inspection_id=safe_id,
                            output_dir=inv_dir,
                        )
                        st.session_state["last_missing_sign_report"] = ms_rep
                        mod_outputs["missing_sign"] = ms_rep.to_dict()
                        for f in ms_rep.findings:
                            c = from_missing_sign_finding(f)
                            if c:
                                candidates.append(c)

            if run_risk and candidates:
                progress.progress(0.95, text="Prioritising findings...")
                risk_out_dir = app_settings.risk_outputs_dir / safe_id
                risk_rep = assess_inspection_risks(
                    candidates, inspection_id=safe_id,
                    output_dir=risk_out_dir,
                )
                st.session_state["last_risk_report"] = risk_rep
                st.session_state["last_risk_audit_path"] = str(
                    risk_out_dir / "risk_audit_history.jsonl"
                )
                st.session_state["last_risk_inspection_id"] = safe_id
                mod_outputs["risk"] = risk_rep.to_dict()
                def_cat_counts = risk_rep.category_counts()
                prio_counts = risk_rep.priority_counts()

            high_crit = prio_counts.get("Critical inspection priority", 0) + prio_counts.get("High inspection priority", 0)
            record = StoredInspectionRecord(
                inspection_id=safe_id,
                road_name=road_name.strip(),
                segment_id=segment_id.strip(),
                location=location.strip(),
                inspection_date=insp_date.isoformat(),
                inspector_name=inspector_name.strip(),
                inspector_org=inspector_org.strip(),
                input_type="image" if effective_mode == "Road Image" else "video",
                status="saved",
                unique_signs_observed=unique_signs,
                total_detections=total_dets,
                potential_deficiencies=len(candidates),
                pending_verifications=len(candidates),
                high_priority_findings=high_crit,
                completed_actions=0,
                sign_class_counts=sign_counts,
                deficiency_category_counts=def_cat_counts,
                priority_counts=prio_counts,
                evidence_paths=evidence_paths[:8],
                notes=notes.strip(),
                module_outputs=mod_outputs,
            )
            st.session_state["pending_inspection_record"] = record
            progress.progress(1.0, text="Analysis complete. Review findings and save below.")
            st.rerun()
        except (InvalidVideoError, VideoProcessingError, Exception) as exc:
            progress.empty()
            st.error(f"Inspection processing failed: {exc}")
            return

    # Stage 8–9: Review Evidence, Save & Download Report
    pending = st.session_state.get("pending_inspection_record")
    if pending is not None:
        st.divider()
        st.markdown("### 5. Review Evidence & Save Inspection")
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Inspection ID", pending.inspection_id)
        r2.metric("Total Detections", str(pending.total_detections))
        r3.metric("Unique Signs", str(pending.unique_signs_observed))
        r4.metric("Findings", str(pending.potential_deficiencies))

        _render_ai_conclusion_and_findings(pending)

        valid_ev = [Path(p) for p in pending.evidence_paths if p and Path(p).is_file()]
        if valid_ev:
            ev_cols = st.columns(min(3, len(valid_ev)))
            for idx, ev_path in enumerate(valid_ev[:3]):
                ev_cols[idx].image(str(ev_path), caption=ev_path.name, width="stretch")

        confirm_save = st.checkbox(
            "I have reviewed the inspection summary and want to save this record.",
            value=True,
            key="ni_confirm_save",
        )
        b_save, b_clear = st.columns([2.0, 1.0])
        if b_save.button("Save Inspection", type="primary", disabled=not confirm_save, key="ni_save_btn", width="stretch"):
            try:
                gps_dict: Dict[str, float] = {}
                raw_gps = str(pending.module_outputs.get("gps_note", "")).strip()
                if raw_gps:
                    parts = [p.strip() for p in raw_gps.replace("->", ";").split(";") if p.strip()]
                    if parts and "," in parts[0]:
                        lat_s, lon_s = parts[0].split(",", 1)
                        gps_dict["lat"] = float(lat_s.strip())
                        gps_dict["lon"] = float(lon_s.strip())
                    if len(parts) >= 2 and "," in parts[1]:
                        elat_s, elon_s = parts[1].split(",", 1)
                        gps_dict["end_lat"] = float(elat_s.strip())
                        gps_dict["end_lon"] = float(elon_s.strip())
                if gps_dict:
                    validate_gps_pair(gps_dict.get("lat"), gps_dict.get("lon"))
                    validate_gps_pair(gps_dict.get("end_lat"), gps_dict.get("end_lon"))
                    pending.module_outputs["gps"] = gps_dict

                db = InspectionDatabase(app_settings.sqlite_db_path)
                db.insert_inspection(pending, allow_overwrite=False)
                save_inspection_record(
                    pending, app_settings.inspections_store_dir, allow_overwrite=False
                )
                st.session_state["last_saved_inspection"] = pending
                st.success(f"Inspection `{pending.inspection_id}` saved successfully.")
                st.session_state.pop("pending_inspection_record", None)
                st.session_state["new_insp_default_id"] = f"INSP_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            except (FileExistsError, ValueError) as exc:
                st.error(str(exc))

        if b_clear.button("Discard Draft", width="stretch", key="ni_discard_btn"):
            st.session_state.pop("pending_inspection_record", None)
            st.rerun()

    last_saved = st.session_state.get("last_saved_inspection")
    if last_saved is not None and st.session_state.get("pending_inspection_record") is None:
        st.success(f"Ready: `{last_saved.inspection_id}` is archived and available in History, Reports, and Map.")
        a1, a2, a3 = st.columns(3)
        try:
            quick_pdf = generate_inspection_pdf_bytes(last_saved, app_version=app_settings.project_version)
            a1.download_button(
                "📄 Download PDF Report",
                data=quick_pdf,
                file_name=f"{sanitize_inspection_id(last_saved.inspection_id)}_report.pdf",
                mime="application/pdf",
                width="stretch",
                key="ni_quick_pdf_dl",
            )
        except Exception as exc:
            a1.warning(f"PDF unavailable: {exc}")
        if a2.button("View in Inspection History", width="stretch", key="ni_go_hist"):
            navigate_to("Inspection History")
        if a3.button("Open Inspection Reports", width="stretch", key="ni_go_rep"):
            navigate_to("Inspection Reports")
        st.divider()
        _render_inspector_verification_panel(last_saved, app_settings, key_prefix="ni")


def _render_ai_conclusion_and_findings(record: StoredInspectionRecord) -> None:
    """Display clear AI Inspection Conclusion and expandable finding details."""
    conclusion = build_ai_inspection_conclusion(record)
    state = conclusion["assessment_status"]

    st.markdown("#### AI Inspection Conclusion")
    if state == STATE_OBSERVED:
        st.success(f"**Assessment Status:** {state}")
    elif state == STATE_POTENTIALLY_MISSING:
        st.error(f"**Assessment Status:** {state}")
    else:
        st.warning(f"**Assessment Status:** {state}")

    st.markdown(f"**What the AI detected:** {conclusion['what_ai_detected']}")
    st.markdown("**What the AI could not establish:**")
    for item in conclusion["what_ai_could_not_establish"]:
        st.markdown(f"- {item}")
    if conclusion["evidence_supporting_finding"]:
        st.markdown(f"**Evidence supporting the finding:** {', '.join(conclusion['evidence_supporting_finding'])}")
    st.markdown(f"**Reason for classification:** {conclusion['reason_for_classification']}")
    st.info(f"**Recommended inspector action:** {conclusion['recommended_inspector_action']}")

    findings_rows = extract_expandable_findings(record)
    if findings_rows:
        st.markdown(f"#### Detailed Findings ({len(findings_rows)})")
        for idx, fr in enumerate(findings_rows, start=1):
            with st.expander(
                f"Finding {idx}: {fr['category']} — {fr['priority']} (ID: {fr['finding_id']})",
                expanded=(len(findings_rows) == 1),
            ):
                fc1, fc2, fc3 = st.columns(3)
                fc1.markdown(f"**Finding ID:** `{fr['finding_id']}`")
                fc2.markdown(f"**Category:** {fr['category']}")
                fc3.markdown(f"**Confidence:** {fr['confidence']}")
                fc4, fc5, fc6 = st.columns(3)
                fc4.markdown(f"**Severity:** {fr['severity']}")
                fc5.markdown(f"**Related Evidence:** {fr['evidence_frames']}")
                fc6.markdown(f"**Human Verification Required:** {fr['human_verification_required']}")
                st.write(f"**Reason:** {fr['reason']}")


def _render_inspector_verification_panel(
    record: StoredInspectionRecord,
    app_settings: AppSettings,
    key_prefix: str,
) -> None:
    """Reusable YES/NO Inspector Verification and Defect Correction workflow."""
    st.markdown("#### Inspector Verification & Defect Correction")
    ver_state = get_verification_state(record)
    ver_status = str(ver_state.get("status", "Pending Inspector Review"))
    ver_msg = verification_status_message(ver_state)

    if ver_state.get("choice") == "YES":
        st.success(f"**{ver_status}** — {ver_msg} (By: {ver_state.get('inspector_name') or '—'} | {str(ver_state.get('verified_at', ''))[:19].replace('T', ' ')})")
    elif ver_state.get("choice") == "NO":
        st.warning(f"**{ver_status}** — {ver_msg} (By: {ver_state.get('inspector_name') or '—'} | {str(ver_state.get('verified_at', ''))[:19].replace('T', ' ')})")
    else:
        st.info(f"**{ver_status}** — {ver_msg}")

    st.markdown("**After reviewing the inspection evidence, do you confirm the reported findings?**")
    choice_label = st.radio(
        "Inspector Verification Decision",
        options=[
            "YES — Findings are correct",
            "NO — Corrections or additional defects are required",
        ],
        index=0 if ver_state.get("choice") == "YES" else (1 if ver_state.get("choice") == "NO" else 0),
        key=f"{key_prefix}_ver_choice_{record.inspection_id}",
        label_visibility="collapsed",
    )

    insp_name = st.text_input(
        "Inspector Name",
        value=str(ver_state.get("inspector_name") or record.inspector_name or ""),
        key=f"{key_prefix}_ver_name_{record.inspection_id}",
    )

    if choice_label.startswith("YES"):
        confirm_note = st.text_input(
            "Optional confirmation note",
            value="",
            key=f"{key_prefix}_ver_yes_note_{record.inspection_id}",
        )
        if st.button("Confirm & Save Verified Report", type="primary", key=f"{key_prefix}_ver_yes_btn_{record.inspection_id}"):
            apply_yes_confirmation(record, inspector_name=insp_name, comment=confirm_note)
            update_inspection_record(record, app_settings.inspections_store_dir)
            db = InspectionDatabase(app_settings.sqlite_db_path)
            db.insert_inspection(record, allow_overwrite=True)
            st.success("Inspector confirmed the reported findings. Original AI findings preserved.")
            st.rerun()
    else:
        mod_out = record.module_outputs if isinstance(record.module_outputs, dict) else {}
        risk_findings = (
            mod_out.get("risk", {}).get("findings", [])
            if isinstance(mod_out.get("risk"), dict)
            else []
        )
        finding_opts = ["(Add additional defect only — no correction to existing finding)"] + [
            f"{f.get('finding_id', 'F')} — {f.get('deficiency_category', '')}" for f in risk_findings
        ]

        st.markdown("##### Record Correction / Additional Defect")
        sel_finding = st.selectbox(
            "Select existing AI finding to correct (optional)",
            options=finding_opts,
            key=f"{key_prefix}_ver_find_{record.inspection_id}",
        )
        mode_add = st.checkbox(
            "Add an additional defect not reported by AI",
            value=sel_finding.startswith("(Add"),
            key=f"{key_prefix}_ver_add_chk_{record.inspection_id}",
        )
        cc1, cc2 = st.columns(2)
        defect_cat = cc1.selectbox(
            "Defect Category",
            options=list(DEFECT_CATEGORIES),
            key=f"{key_prefix}_ver_cat_{record.inspection_id}",
        )
        severity = cc2.selectbox(
            "Severity",
            options=list(SEVERITY_LEVELS),
            index=2,
            key=f"{key_prefix}_ver_sev_{record.inspection_id}",
        )
        other_desc = ""
        if defect_cat == "Other road-sign-related defect":
            other_desc = st.text_input(
                "Describe 'Other' defect",
                value="",
                key=f"{key_prefix}_ver_other_{record.inspection_id}",
            )
        loc_desc = st.text_input(
            "Location / Chainage or Description",
            value=record.location or "",
            key=f"{key_prefix}_ver_loc_{record.inspection_id}",
        )
        explanation = st.text_area(
            "Explanation of correction / defect",
            value="",
            key=f"{key_prefix}_ver_expl_{record.inspection_id}",
        )
        ev_upload = st.file_uploader(
            "Attach optional supporting evidence image",
            type=["jpg", "jpeg", "png", "webp"],
            key=f"{key_prefix}_ver_ev_{record.inspection_id}",
        )
        final_status_opt = st.selectbox(
            "Final Verification Status",
            options=[s for s in VERIFICATION_STATUSES if s != "Pending Inspector Review"],
            index=1,
            key=f"{key_prefix}_ver_status_sel_{record.inspection_id}",
        )

        if st.button("Submit Corrections & Save Verified Report", type="primary", key=f"{key_prefix}_ver_no_btn_{record.inspection_id}"):
            saved_ev_path = ""
            if ev_upload is not None:
                try:
                    ev_p = save_inspector_evidence_image(
                        record.inspection_id,
                        ev_upload.name,
                        ev_upload.getvalue(),
                        app_settings.evidence_dir,
                    )
                    saved_ev_path = str(ev_p)
                except ValueError as exc:
                    st.error(str(exc))
                    return

            corr_payload = None
            if not sel_finding.startswith("(Add"):
                fid = sel_finding.split(" — ", 1)[0]
                orig_cat = sel_finding.split(" — ", 1)[1] if " — " in sel_finding else ""
                corr_payload = {
                    "finding_id": fid,
                    "original_category": orig_cat,
                    "corrected_category": defect_cat,
                    "other_description": other_desc,
                    "severity": severity,
                    "location": loc_desc,
                    "explanation": explanation,
                }

            add_payload = None
            if mode_add:
                add_payload = {
                    "category": defect_cat,
                    "other_description": other_desc,
                    "severity": severity,
                    "location": loc_desc,
                    "description": explanation,
                }

            apply_no_correction(
                record=record,
                inspector_name=insp_name,
                correction=corr_payload,
                additional_defect=add_payload,
                status_override=final_status_opt,
                evidence_path=saved_ev_path,
            )
            update_inspection_record(record, app_settings.inspections_store_dir)
            db = InspectionDatabase(app_settings.sqlite_db_path)
            db.insert_inspection(record, allow_overwrite=True)
            st.success("Inspector corrections/additional defects recorded. Original AI findings preserved.")
            st.rerun()

    if ver_state.get("corrections"):
        with st.expander(f"Recorded Inspector Corrections ({len(ver_state['corrections'])})", expanded=True):
            st.dataframe(pd.DataFrame(ver_state["corrections"]), width="stretch", hide_index=True)
    if ver_state.get("additional_defects"):
        with st.expander(f"Additional Defects Reported ({len(ver_state['additional_defects'])})", expanded=True):
            st.dataframe(pd.DataFrame(ver_state["additional_defects"]), width="stretch", hide_index=True)


def render_reports_page(app_settings: AppSettings) -> None:
    """Generate and download evidence-based PDF, JSON, and CSV inspection reports."""
    render_page_header(
        "Inspection Reports",
        "Generate formatted PDF inspection reports and export structured CSV or JSON "
        "datasets for any archived road inspection.",
    )

    records, warnings = list_inspection_records(app_settings.inspections_store_dir)
    for w in warnings:
        st.warning(w)

    if not records:
        st.info("No saved inspections available yet. Complete an inspection to generate reports.")
        if st.button("Start New Inspection", type="primary", key="rep_empty_cta"):
            navigate_to("New Inspection")
        return

    chosen = st.selectbox(
        "Select Inspection Record",
        options=records,
        format_func=lambda r: (
            f"{r.inspection_id} — {r.road_name} ({r.inspection_date}) "
            f"[{_STATUS_LABELS.get(r.status, r.status)}]"
        ),
        key="rep_select_insp",
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Road Segment", str(chosen.segment_id))
    c2.metric("Total Detections", str(chosen.total_detections))
    c3.metric("Findings", str(chosen.potential_deficiencies))
    c4.metric("High / Critical", str(chosen.high_priority_findings))

    st.divider()
    _render_ai_conclusion_and_findings(chosen)
    st.divider()
    _render_inspector_verification_panel(chosen, app_settings, key_prefix="rep")
    st.divider()

    if st.button("Generate & Archive PDF Report", type="primary"):
        safe_pdf_name = f"{sanitize_inspection_id(chosen.inspection_id)}_report.pdf"
        pdf_path = safe_output_path(app_settings.reports_dir, safe_pdf_name)
        try:
            with st.spinner("Generating PDF report..."):
                generate_inspection_pdf(chosen, pdf_path, app_version=app_settings.project_version)
                db = InspectionDatabase(app_settings.sqlite_db_path)
                db.migrate_from_json_archive(app_settings.inspections_store_dir)
                db.register_report_reference(chosen.inspection_id, "pdf", pdf_path)
            st.success(f"PDF report saved and registered for `{chosen.inspection_id}`.")
        except Exception as exc:
            st.error(f"PDF generation failed: {exc}")

    d1, d2, d3 = st.columns(3)
    try:
        pdf_bytes = generate_inspection_pdf_bytes(chosen, app_version=app_settings.project_version)
        d1.download_button(
            "Download PDF Report",
            data=pdf_bytes,
            file_name=f"{sanitize_inspection_id(chosen.inspection_id)}_report.pdf",
            mime="application/pdf",
            width="stretch",
        )
    except Exception as exc:
        d1.error(f"PDF error: {exc}")

    d2.download_button(
        "Download JSON Export",
        data=json.dumps(chosen.to_dict(), indent=2),
        file_name=f"{sanitize_inspection_id(chosen.inspection_id)}.json",
        mime="application/json",
        width="stretch",
    )
    d3.download_button(
        "Download Full History CSV",
        data=history_to_df(records).to_csv(index=False),
        file_name="roadsafe_inspection_history.csv",
        mime="text/csv",
        width="stretch",
    )

    st.markdown("#### Detailed CSV Exports")
    c_a, c_b, c_c, c_d, c_e = st.columns(5)
    c_a.download_button("Detections", detections_to_df(chosen).to_csv(index=False), f"{chosen.inspection_id}_detections.csv", "text/csv", width="stretch")
    c_b.download_button("Visibility", visibility_to_df(chosen).to_csv(index=False), f"{chosen.inspection_id}_visibility.csv", "text/csv", width="stretch")
    c_c.download_button("Obstructions", obstructions_to_df(chosen).to_csv(index=False), f"{chosen.inspection_id}_obstructions.csv", "text/csv", width="stretch")
    c_d.download_button("Missing Signs", missing_signs_to_df(chosen).to_csv(index=False), f"{chosen.inspection_id}_missing_signs.csv", "text/csv", width="stretch")
    c_e.download_button("Risk Priorities", risk_to_df(chosen).to_csv(index=False), f"{chosen.inspection_id}_risk.csv", "text/csv", width="stretch")

    st.divider()
    b1, b2 = st.columns(2)
    if b1.button("← Back to Overview", width="stretch", key="rep_back_ov"):
        navigate_to("Overview")
    if b2.button("View Inspection History", width="stretch", key="rep_go_hist"):
        navigate_to("Inspection History")


def render_history_page(app_settings: AppSettings) -> None:
    """Search, filter, sort, expand details, and safely update inspection records."""
    render_page_header(
        "Inspection History",
        "Search archived road inspections, inspect supporting details, update review status, "
        "and record inspector comments.",
    )

    records, warnings = list_inspection_records(app_settings.inspections_store_dir)
    for w in warnings:
        st.warning(w)

    if not records:
        st.info("No saved inspections found yet.")
        if st.button("Start New Inspection", type="primary", key="hist_empty_cta"):
            navigate_to("New Inspection")
        return

    statuses = sorted({r.status for r in records})

    s1, s2, s3, s4 = st.columns([1.8, 1.1, 1.0, 0.7], vertical_alignment="bottom")
    query = s1.text_input("Search", value="", placeholder="ID, road, segment, or inspector...", key="hist_q").strip().lower()
    sel_status = s2.multiselect(
        "Status",
        options=statuses,
        default=statuses,
        format_func=lambda s: _STATUS_LABELS.get(s, s),
        key="hist_status",
    )
    sort_by = s3.selectbox(
        "Sort By",
        options=["Newest Date", "Most Deficiencies", "Most High-Priority"],
        key="hist_sort",
    )
    if s4.button("Reset Filters", width="stretch", key="hist_reset"):
        st.session_state["hist_q"] = ""
        st.session_state["hist_status"] = statuses
        st.session_state["hist_sort"] = "Newest Date"
        st.rerun()

    filtered = [
        r
        for r in records
        if r.status in sel_status
        and (
            not query
            or query in r.inspection_id.lower()
            or query in r.road_name.lower()
            or query in r.segment_id.lower()
            or query in r.inspector_name.lower()
        )
    ]

    if sort_by == "Most Deficiencies":
        filtered.sort(key=lambda r: r.potential_deficiencies, reverse=True)
    elif sort_by == "Most High-Priority":
        filtered.sort(key=lambda r: r.high_priority_findings, reverse=True)
    else:
        filtered.sort(key=lambda r: (r.inspection_date, r.created_at), reverse=True)

    page_size = 10
    total_pages = max(1, (len(filtered) + page_size - 1) // page_size)
    page_num = int(st.number_input("Page", 1, total_pages, 1, key="hist_page")) if total_pages > 1 else 1
    start = (page_num - 1) * page_size
    page_records = filtered[start : start + page_size]

    if not filtered:
        st.warning("No inspections match the current search or filter criteria.")
        return

    rows = [
        {
            "Inspection ID": r.inspection_id,
            "Date": r.inspection_date,
            "Road Name": r.road_name,
            "Segment": r.segment_id,
            "Inspector": r.inspector_name,
            "Input": r.input_type.capitalize(),
            "Detections": r.total_detections,
            "Findings": r.potential_deficiencies,
            "High / Crit": r.high_priority_findings,
            "Status": _STATUS_LABELS.get(r.status, r.status),
            "Verification": get_verification_state(r).get("status", "Pending Inspector Review"),
            "Assessment": build_ai_inspection_conclusion(r)["assessment_status"],
        }
        for r in page_records
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    st.divider()
    chosen = st.selectbox(
        "Select Inspection to Review or Update",
        options=filtered,
        format_func=lambda r: f"{r.inspection_id} — {r.road_name} ({r.inspection_date})",
        key="hist_chosen",
    )

    with st.expander("View Inspection Details & Comments", expanded=False):
        d1, d2, d3 = st.columns(3)
        d1.write(f"**Location:** {chosen.location or 'Not specified'}")
        d2.write(f"**Organisation:** {chosen.inspector_org or 'Not specified'}")
        d3.write(f"**Last Updated:** {chosen.updated_at[:19]}")
        vs = get_verification_state(chosen)
        st.write(f"**Inspector Verification:** {vs.get('status', 'Pending Inspector Review')} — {verification_status_message(vs)}")
        conc = build_ai_inspection_conclusion(chosen)
        st.write(f"**AI Assessment Status:** {conc['assessment_status']}")
        st.caption(conc["reason_for_classification"])
        if vs.get("corrections"):
            st.caption(f"Recorded corrections: {len(vs['corrections'])} (original AI findings preserved)")
        if vs.get("additional_defects"):
            st.caption(f"Additional defects reported: {len(vs['additional_defects'])}")
        if chosen.notes:
            st.write(f"**Notes:** {chosen.notes}")
        if chosen.comments:
            st.markdown("**Review History:**")
            for cm in chosen.comments:
                st.caption(f"• {cm}")

    u1, u2 = st.columns(2)
    status_opts = ["saved", "in_review", "completed", "reinspection_requested"]
    new_status = u1.selectbox(
        "New Status",
        options=status_opts,
        index=status_opts.index(chosen.status) if chosen.status in status_opts else 0,
        format_func=lambda s: _STATUS_LABELS.get(s, s),
        key="hist_new_status",
    )
    comment = u2.text_input("Add Inspector Comment", value="", placeholder="Enter review notes or action update...", key="hist_comment")
    confirm_update = st.checkbox(
        f"Confirm update to inspection record `{chosen.inspection_id}`",
        value=False,
        key="hist_confirm_update",
    )

    b1, b2 = st.columns(2)
    if b1.button("Save Status / Comment Update", type="primary", disabled=not confirm_update, width="stretch"):
        chosen.status = new_status
        if comment.strip():
            chosen.comments.append(
                f"[{datetime.now().strftime('%Y-%m-%d %H:%M')}] {comment.strip()}"
            )
        update_inspection_record(chosen, app_settings.inspections_store_dir)
        db = InspectionDatabase(app_settings.sqlite_db_path)
        db.insert_inspection(chosen, allow_overwrite=True)
        st.success(f"Updated `{chosen.inspection_id}` successfully.")
    if b2.button("Open in Reports", width="stretch"):
        st.session_state["reopened_inspection"] = chosen
        navigate_to("Inspection Reports")


def render_geographical_map_page(app_settings: AppSettings) -> None:
    """Interactive map displaying ONLY actual GPS-tagged inspection records."""
    render_page_header(
        "Geographical Map",
        "Visualise road inspections with recorded GPS coordinates. Locations are never "
        "guessed or inferred from images.",
    )

    db = InspectionDatabase(app_settings.sqlite_db_path)
    db.migrate_from_json_archive(app_settings.inspections_store_dir)
    records = db.list_inspections()

    if not records:
        st.info("No inspections saved yet. Save an inspection with GPS coordinates to view it on the map.")
        if st.button("Start New Inspection", type="primary", key="map_empty_cta"):
            navigate_to("New Inspection")
        return

    all_segments = ["All"] + sorted({r.segment_id for r in records})
    all_cats = ["All"] + sorted(
        {cat for r in records for cat in r.deficiency_category_counts.keys()}
    )
    f1, f2, f3, f4, f5 = st.columns([1.0, 1.0, 1.0, 1.0, 0.7], vertical_alignment="bottom")
    date_from = f1.text_input("Date From (YYYY-MM-DD)", value="", key="map_df")
    date_to = f2.text_input("Date To (YYYY-MM-DD)", value="", key="map_dt")
    sel_seg = f3.selectbox("Road Segment", options=all_segments, key="map_seg")
    sel_cat = f4.selectbox("Finding Category", options=all_cats, key="map_cat")
    if f5.button("Reset", width="stretch", key="map_reset"):
        st.session_state["map_df"] = ""
        st.session_state["map_dt"] = ""
        st.session_state["map_seg"] = "All"
        st.session_state["map_cat"] = "All"
        st.rerun()

    points, lines, without_gps = extract_map_records(
        records,
        date_from=date_from.strip(),
        date_to=date_to.strip(),
        segment_filter="" if sel_seg == "All" else sel_seg,
        category_filter="" if sel_cat == "All" else sel_cat,
    )

    if points:
        deck = build_pydeck_map(points, lines)
        st.pydeck_chart(deck, width="stretch")
        st.markdown("#### Mapped Inspection Locations")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Inspection ID": p["inspection_id"],
                        "Road": p["road_name"],
                        "Segment": p["segment_id"],
                        "Date": p["inspection_date"],
                        "Latitude": p["lat"],
                        "Longitude": p["lon"],
                        "Findings": p["deficiencies"],
                        "Priority": p["priority"],
                    }
                    for p in points
                ]
            ),
            width="stretch",
            hide_index=True,
        )
    else:
        st.warning("No matching inspections contain valid GPS coordinates.")

    if without_gps:
        st.divider()
        st.markdown("#### Location Not Available")
        st.caption("Inspections without recorded GPS coordinates are listed here instead of being placed on the map.")
        st.dataframe(history_to_df(without_gps), width="stretch", hide_index=True)

    st.divider()
    if st.button("← Back to Overview", key="map_back_ov"):
        navigate_to("Overview")
