"""Reusable 'Try a Sample Inspection' selector reading the real sample video manifest.

Connects organised synthetic demonstration media under `data/sample/` directly
to existing RoadSafe AI upload/processing pipelines without bypassing inference
or generating fake detections.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit as st

from config.settings import AppSettings


def load_sample_video_manifest(app_settings: AppSettings) -> List[Dict[str, Any]]:
    """Return validated video entries from `data/sample/metadata/sample_video_manifest.json`."""
    manifest_path = app_settings.sample_data_dir / "metadata" / "sample_video_manifest.json"
    if not manifest_path.is_file():
        return []
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        entries = data.get("videos", []) if isinstance(data, dict) else []
        return [
            e
            for e in entries
            if isinstance(e, dict)
            and e.get("valid")
            and (app_settings.project_root / str(e.get("path", ""))).is_file()
        ]
    except Exception:
        return []


def render_sample_video_selector(
    app_settings: AppSettings,
    key_prefix: str = "sample",
    allowed_categories: Optional[List[str]] = None,
    heading: str = "Try a Sample Inspection",
) -> Optional[Dict[str, Any]]:
    """Render a compact sample video picker with thumbnail, metadata & description.

    Returns the selected manifest entry dict ONLY when the user explicitly selects
    a sample (otherwise `None`).
    """
    all_entries = load_sample_video_manifest(app_settings)
    if allowed_categories:
        allowed_set = {c.lower() for c in allowed_categories}
        entries = [e for e in all_entries if str(e.get("category", "")).lower() in allowed_set]
    else:
        entries = all_entries

    if not entries:
        return None

    with st.expander(f"🎬 {heading} (Synthetic Demo Library)", expanded=False):
        st.caption(
            "Select a clearly labelled **synthetic demonstration video** to test the real "
            "processing pipeline. These clips do not represent real-world road inspections."
        )
        categories = sorted({str(e.get("category", "General")) for e in entries})
        c_cat, c_vid = st.columns([1.0, 1.8])
        sel_cat = c_cat.selectbox(
            "Scenario Group",
            options=["All"] + categories,
            key=f"{key_prefix}_sample_cat",
        )
        pool = entries if sel_cat == "All" else [e for e in entries if e.get("category") == sel_cat]
        chosen = c_vid.selectbox(
            "Choose Sample Video",
            options=[None] + pool,
            format_func=lambda e: "— None (upload your own file) —" if e is None else f"{e.get('title')} ({e.get('duration_sec')}s, {e.get('resolution')})",
            key=f"{key_prefix}_sample_choice",
        )
        if chosen is None:
            return None

        col_thumb, col_meta = st.columns([1.0, 1.7])
        thumb_rel = chosen.get("thumbnail")
        if thumb_rel:
            thumb_abs = app_settings.project_root / str(thumb_rel)
            if thumb_abs.is_file():
                col_thumb.image(str(thumb_abs), caption=chosen.get("filename", ""), width="stretch")

        with col_meta:
            st.markdown(f"**{chosen.get('title', chosen.get('filename'))}**")
            st.write(f"*{chosen.get('conditions', '')}*")
            m1, m2, m3 = st.columns(3)
            m1.metric("Duration", f"{chosen.get('duration_sec')} s")
            m2.metric("Resolution", str(chosen.get("resolution")))
            m3.metric("FPS", str(chosen.get("fps")))
            st.caption(
                f"Demonstrates: **{chosen.get('supported_page', 'Road Inspection')}** · "
                "Source: **SYNTHETIC DEMONSTRATION**"
            )
            if chosen.get("inventory_file"):
                st.caption(f"Matching demo inventory available: `{Path(str(chosen['inventory_file'])).name}`")
        return chosen
