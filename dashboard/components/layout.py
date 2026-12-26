"""Shared design system, branding, workflow tracker, and grouped sidebar navigation."""

from __future__ import annotations

from typing import Dict, List, Tuple

import streamlit as st

from config.settings import AppSettings
from dashboard.components.theme import mount_interactive_road_background


NAV_GROUPS: Tuple[Tuple[str, Tuple[Tuple[str, str], ...]], ...] = (
    (
        "MAIN",
        (
            ("Overview", "🏠"),
            ("New Inspection", "➕"),
            ("Inspection History", "🗂️"),
        ),
    ),
    (
        "INSPECTION ANALYSIS",
        (
            ("Traffic Sign Detection", "🚦"),
            ("Sign Visibility & Condition", "👁️"),
            ("Obstruction Analysis", "🌿"),
            ("Missing Sign Assessment", "📋"),
            ("Warning Distance Assessment", "📏"),
            ("Risk Assessment", "⚠️"),
        ),
    ),
    (
        "RECORDS",
        (
            ("Inspection Reports", "📄"),
            ("Geographical Map", "🗺️"),
        ),
    ),
    (
        "SYSTEM",
        (
            ("Settings", "⚙️"),
        ),
    ),
)

NAV_OPTIONS: Tuple[str, ...] = tuple(
    label for _, items in NAV_GROUPS for label, _ in items
)

WORKFLOW_STAGES: Tuple[str, ...] = (
    "Inspection Details",
    "Upload Road Media",
    "Traffic Sign Detection",
    "Visibility & Obstruction",
    "Missing Sign Assessment",
    "Warning Distance",
    "Risk Prioritisation",
    "Inspector Verification",
    "Save & Report",
)


def navigate_to(page_label: str) -> None:
    """Safely switch the active page in session state and trigger rerun."""
    if page_label in NAV_OPTIONS:
        st.session_state["roadsafe_nav"] = page_label
        st.rerun()


def apply_custom_theme() -> None:
    """Inject a restrained, modern deep-navy road-inspection design system."""
    st.markdown(
        """
        <style>
            /* Global spacing & clean typography */
            .block-container {
                padding-top: 1.35rem;
                padding-bottom: 2.5rem;
                max-width: 1380px;
            }
            h1, h2, h3, h4 {
                letter-spacing: -0.015em;
            }

            /* Sidebar refinement */
            section[data-testid="stSidebar"] {
                background-color: #0f2544;
                border-right: 1px solid #1e3a5f;
            }
            section[data-testid="stSidebar"] * {
                color: #e2e8f0;
            }
            section[data-testid="stSidebar"] hr {
                border-color: rgba(148, 163, 184, 0.22);
                margin: 0.65rem 0;
            }
            section[data-testid="stSidebar"] .stButton > button {
                justify-content: flex-start;
                text-align: left;
                border-radius: 8px;
                padding: 0.42rem 0.72rem;
                font-size: 0.87rem;
                font-weight: 500;
                border: 1px solid transparent;
                margin-bottom: 0.12rem;
                transition: background-color 0.12s ease, border-color 0.12s ease;
            }
            section[data-testid="stSidebar"] .stButton > button[kind="secondary"] {
                background-color: transparent;
                color: #cbd5e1;
            }
            section[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {
                background-color: rgba(255, 255, 255, 0.08);
                color: #ffffff;
                border-color: rgba(148, 163, 184, 0.22);
            }
            section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
                background-color: #2563eb;
                color: #ffffff;
                border-color: #3b82f6;
                font-weight: 600;
                box-shadow: 0 2px 6px rgba(37, 99, 235, 0.28);
            }
            .rs-nav-group {
                font-size: 0.68rem;
                font-weight: 700;
                letter-spacing: 0.09em;
                text-transform: uppercase;
                color: #93c5fd !important;
                margin: 0.75rem 0 0.28rem 0.35rem;
            }
            .rs-sidebar-brand {
                padding: 0.2rem 0.25rem 0.35rem 0.25rem;
            }
            .rs-sidebar-brand-title {
                font-size: 1.2rem;
                font-weight: 700;
                color: #ffffff !important;
                line-height: 1.2;
            }
            .rs-sidebar-brand-sub {
                font-size: 0.76rem;
                color: #94a3b8 !important;
                margin-top: 0.15rem;
            }

            /* Top brand banner */
            .rs-hero {
                background: linear-gradient(125deg, #0b1d36 0%, #0f2544 55%, #1e3a5f 100%);
                border-radius: 12px;
                padding: 1.15rem 1.55rem;
                margin-bottom: 1.15rem;
                border-left: 4px solid #3b82f6;
                box-shadow: 0 4px 16px rgba(15, 37, 68, 0.12);
                color: #f8fafc;
            }
            .rs-hero-row {
                display: flex;
                justify-content: space-between;
                align-items: center;
                flex-wrap: wrap;
                gap: 0.75rem;
            }
            .rs-hero-title {
                font-size: 1.55rem;
                font-weight: 700;
                color: #ffffff;
                margin: 0;
                line-height: 1.2;
            }
            .rs-hero-sub {
                font-size: 0.91rem;
                color: #cbd5e1;
                margin: 0.22rem 0 0 0;
            }
            .rs-hero-badge {
                display: inline-block;
                background: rgba(59, 130, 246, 0.20);
                border: 1px solid rgba(147, 197, 253, 0.42);
                color: #dbeafe;
                font-size: 0.74rem;
                font-weight: 600;
                padding: 0.24rem 0.65rem;
                border-radius: 999px;
                white-space: nowrap;
            }

            /* Clean card system */
            .rs-card {
                background: #ffffff;
                border: 1px solid #e2e8f0;
                border-radius: 12px;
                padding: 1.05rem 1.15rem;
                box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
                margin-bottom: 0.75rem;
            }
            .rs-card-label {
                font-size: 0.76rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.04em;
                color: #64748b;
                margin-bottom: 0.3rem;
            }
            .rs-card-value {
                font-size: 1.65rem;
                font-weight: 700;
                color: #0f2544;
                line-height: 1.15;
            }
            .rs-card-hint {
                font-size: 0.78rem;
                color: #64748b;
                margin-top: 0.25rem;
            }

            /* Page header block */
            .rs-page-header {
                margin-bottom: 0.85rem;
                padding-bottom: 0.55rem;
                border-bottom: 1px solid #e2e8f0;
            }
            .rs-page-title {
                font-size: 1.38rem;
                font-weight: 700;
                color: #0f2544;
                margin: 0;
            }
            .rs-page-desc {
                font-size: 0.90rem;
                color: #475569;
                margin: 0.22rem 0 0 0;
            }

            /* Status pills */
            .rs-badge-ok {
                display: inline-block;
                background: #dcfce7;
                color: #166534;
                font-size: 0.74rem;
                font-weight: 600;
                padding: 0.16rem 0.55rem;
                border-radius: 999px;
            }
            .rs-badge-warn {
                display: inline-block;
                background: #fef3c7;
                color: #92400e;
                font-size: 0.74rem;
                font-weight: 600;
                padding: 0.16rem 0.55rem;
                border-radius: 999px;
            }
            .rs-badge-info {
                display: inline-block;
                background: #dbeafe;
                color: #1e40af;
                font-size: 0.74rem;
                font-weight: 600;
                padding: 0.16rem 0.55rem;
                border-radius: 999px;
            }

            /* 9-step horizontal workflow tracker */
            .rs-tracker {
                display: grid;
                grid-template-columns: repeat(9, minmax(0, 1fr));
                gap: 0.35rem;
                margin: 0.55rem 0 1.0rem 0;
            }
            .rs-tracker-step {
                border: 1px solid #e2e8f0;
                background: #f8fafc;
                border-radius: 8px;
                padding: 0.45rem 0.35rem;
                text-align: center;
                font-size: 0.71rem;
                line-height: 1.25;
                color: #475569;
            }
            .rs-tracker-step.done {
                border-color: #bbf7d0;
                background: #f0fdf4;
                color: #166534;
            }
            .rs-tracker-step.active {
                border-color: #2563eb;
                background: #eff6ff;
                color: #1d4ed8;
                font-weight: 650;
            }
            .rs-tracker-idx {
                display: inline-flex;
                align-items: center;
                justify-content: center;
                width: 19px;
                height: 19px;
                border-radius: 999px;
                font-size: 0.67rem;
                font-weight: 700;
                margin-bottom: 0.22rem;
                background: #cbd5e1;
                color: #0f172a;
            }
            .rs-tracker-step.done .rs-tracker-idx {
                background: #16a34a;
                color: #ffffff;
            }
            .rs-tracker-step.active .rs-tracker-idx {
                background: #2563eb;
                color: #ffffff;
            }

            /* Subtle notice banner for reference scenarios */
            .rs-notice-box {
                border: 1px solid #bfdbfe;
                background: #eff6ff;
                color: #1e3a8a;
                border-radius: 8px;
                padding: 0.6rem 0.85rem;
                font-size: 0.84rem;
                margin-bottom: 0.7rem;
            }

            /* Metric card borders */
            div[data-testid="stMetric"] {
                background: #ffffff;
                border: 1px solid #e2e8f0;
                border-radius: 10px;
                padding: 0.7rem 0.85rem;
                box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
            }

            /* Upload dropzone polish */
            section[data-testid="stFileUploaderDropzone"] {
                border-radius: 10px;
                border: 1.5px dashed #93c5fd;
                background: #f8fafc;
            }

            /* Dark mode safety */
            @media (prefers-color-scheme: dark) {
                .rs-card, div[data-testid="stMetric"] {
                    background: rgba(15, 23, 42, 0.55);
                    border-color: rgba(148, 163, 184, 0.28);
                }
                .rs-card-value, .rs-page-title {
                    color: #f8fafc;
                }
                .rs-card-label, .rs-card-hint, .rs-page-desc {
                    color: #cbd5e1;
                }
                .rs-tracker-step {
                    background: rgba(15, 23, 42, 0.45);
                    border-color: rgba(148, 163, 184, 0.28);
                    color: #cbd5e1;
                }
                .rs-page-header {
                    border-bottom-color: rgba(148, 163, 184, 0.25);
                }
                section[data-testid="stFileUploaderDropzone"] {
                    background: rgba(15, 23, 42, 0.35);
                }
            }

            /* Responsive layout for smaller laptop / tablet widths */
            @media (max-width: 1100px) {
                .rs-tracker {
                    grid-template-columns: repeat(3, minmax(0, 1fr));
                }
            }
            @media (max-width: 680px) {
                .rs-tracker {
                    grid-template-columns: repeat(2, minmax(0, 1fr));
                }
                .rs-hero {
                    padding: 0.95rem 1.1rem;
                }
                .rs-hero-title {
                    font-size: 1.32rem;
                }
            }
        </style>
        """,
        unsafe_allow_html=True,
    )
    mount_interactive_road_background(
        enabled=bool(st.session_state.get("rs_falling_signs_enabled", True))
    )


def render_page_header(title: str, description: str) -> None:
    """Render a consistent user-facing header at the top of each page."""
    st.markdown(
        f"""
        <div class="rs-page-header">
            <h2 class="rs-page-title">{title}</h2>
            <p class="rs-page-desc">{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_workflow_tracker(active_step: int = 1, completed_steps: int = 0) -> None:
    """Render the connected 9-stage inspection workflow indicator.

    Args:
        active_step: 1-indexed stage currently highlighted.
        completed_steps: Number of stages completed from step 1.
    """
    parts: List[str] = ['<div class="rs-tracker">']
    for idx, label in enumerate(WORKFLOW_STAGES, start=1):
        if idx <= completed_steps:
            cls = "rs-tracker-step done"
            badge = "✓"
        elif idx == active_step:
            cls = "rs-tracker-step active"
            badge = str(idx)
        else:
            cls = "rs-tracker-step"
            badge = str(idx)
        parts.append(
            f'<div class="{cls}">'
            f'<div class="rs-tracker-idx">{badge}</div>'
            f"<div>{label}</div>"
            f"</div>"
        )
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def render_brand_header(app_settings: AppSettings) -> None:
    """Render the top RoadSafe AI product banner."""
    st.markdown(
        f"""
        <div class="rs-hero">
            <div class="rs-hero-row">
                <div>
                    <h1 class="rs-hero-title">{app_settings.project_name}</h1>
                    <p class="rs-hero-sub">{app_settings.project_subtitle}</p>
                </div>
                <span class="rs-hero-badge">Road Infrastructure Inspection</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(app_settings: AppSettings) -> str:
    """Render clean, grouped user-oriented sidebar navigation."""
    if "roadsafe_nav" not in st.session_state or st.session_state["roadsafe_nav"] not in NAV_OPTIONS:
        st.session_state["roadsafe_nav"] = NAV_OPTIONS[0]

    current = st.session_state["roadsafe_nav"]

    with st.sidebar:
        st.markdown(
            f"""
            <div class="rs-sidebar-brand">
                <div class="rs-sidebar-brand-title">🛣️ {app_settings.project_name}</div>
                <div class="rs-sidebar-brand-sub">Infrastructure Inspection Suite</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.divider()

        for group_label, items in NAV_GROUPS:
            st.markdown(
                f'<div class="rs-nav-group">{group_label}</div>',
                unsafe_allow_html=True,
            )
            for label, icon in items:
                is_active = current == label
                if st.button(
                    f"{icon}  {label}",
                    key=f"nav_btn_{label.lower().replace(' ', '_').replace('&', 'and')}",
                    type="primary" if is_active else "secondary",
                    width="stretch",
                ):
                    if not is_active:
                        st.session_state["roadsafe_nav"] = label
                        st.rerun()

        st.divider()
        st.checkbox(
            "Animated sign background",
            value=bool(st.session_state.get("rs_falling_signs_enabled", True)),
            key="rs_falling_signs_enabled",
            help="Toggle subtle falling Indian traffic-sign background animation.",
        )
        st.caption(
            "Built for highway inspection teams, road authorities, and contractors."
        )

    return st.session_state["roadsafe_nav"]
