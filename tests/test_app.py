"""Tests for the redesigned RoadSafe AI Streamlit dashboard."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from dashboard.components.layout import NAV_OPTIONS
from modules import get_module_registry, get_module_status_counts


APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_module_registry_reports_all_nine_modules_implemented() -> None:
    registry = get_module_registry()
    counts = get_module_status_counts()
    assert len(registry) == 9
    assert counts["Implemented"] == 9
    assert counts["Not Implemented"] == 0


def test_streamlit_app_renders_all_nav_pages_without_errors() -> None:
    app = AppTest.from_file(str(APP_PATH), default_timeout=25)
    app.run()
    assert not app.exception, f"Landing page raised: {app.exception}"

    expected_pages = [
        "Overview",
        "New Inspection",
        "Inspection History",
        "Traffic Sign Detection",
        "Sign Visibility & Condition",
        "Obstruction Analysis",
        "Missing Sign Assessment",
        "Warning Distance Assessment",
        "Risk Assessment",
        "Inspection Reports",
        "Geographical Map",
        "Settings",
    ]
    assert list(NAV_OPTIONS) == expected_pages

    for option in expected_pages:
        btn_key = f"nav_btn_{option.lower().replace(' ', '_').replace('&', 'and')}"
        app.sidebar.button(key=btn_key).click().run()
        assert not app.exception, f"Page '{option}' raised: {app.exception}"


def test_overview_hides_dev_status_and_shows_honest_metrics() -> None:
    app = AppTest.from_file(str(APP_PATH), default_timeout=25)
    app.run()
    assert not app.exception

    # Confirm no developer-facing module status wording appears on Overview
    all_md = " ".join(m.value for m in app.markdown)
    assert "Platform Module Status" not in all_md
    assert "Modules Implemented" not in all_md

    # Confirm real secondary metrics & CTA exist
    metric_labels = {m.label for m in app.metric}
    assert "Unique Signs Observed" in metric_labels
    assert "Potential Deficiencies" in metric_labels
    assert "Total Inspections" in all_md
    assert "Pending Verification" in all_md
    assert "Findings Requiring Attention" in all_md
