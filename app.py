"""RoadSafe AI - Complete Inspector Dashboard Entry Point (v1.1.0)."""

from __future__ import annotations

import streamlit as st

from config.settings import get_settings
from dashboard.components import (
    apply_custom_theme,
    render_brand_header,
    render_detection_page,
    render_distance_page,
    render_geographical_map_page,
    render_history_page,
    render_missing_sign_page,
    render_new_inspection_page,
    render_obstruction_page,
    render_overview_dashboard_page,
    render_reports_page,
    render_risk_page,
    render_sidebar,
    render_system_info_page,
    render_video_analysis_page,
    render_visibility_page,
)
from dashboard.components.views import ensure_risk_session_state
from utils.file_manager import ensure_required_directories


def main() -> None:
    """Initialise workspace directories and render the 12-page RoadSafe AI dashboard."""
    app_settings = get_settings()

    st.set_page_config(
        page_title=f"{app_settings.project_name} – Road Signage Inspection",
        page_icon="🛣️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    dir_statuses = ensure_required_directories(app_settings)
    dir_errors = [item for item in dir_statuses if item.status == "error"]

    apply_custom_theme()
    render_brand_header(app_settings)
    ensure_risk_session_state(app_settings)

    if dir_errors:
        for err in dir_errors:
            st.error(f"Directory error ({err.label}): {err.message}")

    selected_page = render_sidebar(app_settings)

    if selected_page == "Overview":
        render_overview_dashboard_page(app_settings)
    elif selected_page == "New Inspection":
        render_new_inspection_page(app_settings)
    elif selected_page == "Traffic Sign Detection":
        tab_img, tab_vid = st.tabs(["Image Detection", "Video Analysis"])
        with tab_img:
            render_detection_page(app_settings)
        with tab_vid:
            render_video_analysis_page(app_settings)
    elif selected_page == "Sign Visibility & Condition":
        render_visibility_page(app_settings)
    elif selected_page == "Obstruction Analysis":
        render_obstruction_page(app_settings)
    elif selected_page == "Missing Sign Assessment":
        render_missing_sign_page(app_settings)
    elif selected_page == "Warning Distance Assessment":
        render_distance_page(app_settings)
    elif selected_page == "Risk Assessment":
        render_risk_page(app_settings)
    elif selected_page == "Inspection Reports":
        render_reports_page(app_settings)
    elif selected_page == "Inspection History":
        render_history_page(app_settings)
    elif selected_page == "Geographical Map":
        render_geographical_map_page(app_settings)
    elif selected_page == "Settings":
        render_system_info_page(app_settings)


if __name__ == "__main__":
    main()
