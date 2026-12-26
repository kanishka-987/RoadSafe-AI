"""Page-level Streamlit views for the RoadSafe AI Module 1 foundation."""

from __future__ import annotations

import ctypes
import importlib.metadata
import os
import platform
import sys
from typing import Dict, List, Optional, Tuple

import pandas as pd
import plotly.express as px
import streamlit as st

from config.settings import AppSettings
from dashboard.components.sample_library import render_sample_video_selector
from config.sign_classes import (
    SignCategory,
    get_all_sign_classes,
    get_category_summary,
    get_classes_by_category,
)
from modules import get_module_registry, get_module_status_counts
from modules.detection import (
    DetectionError,
    IncompatibleModelError,
    ModelNotFoundError,
    TrafficSignDetector,
    draw_detections,
    image_to_png_bytes,
    load_detection_config,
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
    InvalidROIError,
    assess_sign_crop,
    assess_video_inspection,
    load_visibility_thresholds,
)
from modules.obstruction import (
    AuxiliaryObstructionDetector,
    ObstructionError,
    analyze_vegetation_occlusion,
    assess_sign_obstruction,
    assess_video_obstructions,
    load_obstruction_config,
    render_obstruction_evidence,
)
from modules.missing_sign import (
    CoverageSummary,
    InspectorContext,
    VALID_VERIFICATION_STATUSES,
    assess_missing_signs,
    extract_observations_from_video_result,
    list_inventory_files,
    load_inventory,
    load_missing_sign_rules,
    load_verification_history,
    record_verification_decision,
)
from modules.distance_assessment import (
    GeoPoint,
    HazardRecord,
    Point3D,
    SignObservationInput,
    estimate_gps_distance,
    evaluate_warning_adequacy,
    load_distance_references,
    render_distance_schematic,
)
from modules.risk_assessment import (
    PRIORITY_CATEGORIES,
    VALID_ACTION_STATUSES,
    apply_inspector_feedback,
    assess_inspection_risks,
    from_missing_sign_finding,
    from_obstruction_assessment,
    from_visibility_assessment,
    load_risk_audit_history,
    load_risk_framework,
)
from utils.file_manager import (
    check_required_directories,
    ensure_required_directories,
    get_file_size_mb,
    list_model_weights,
)
from utils.validators import (
    validate_image_bytes,
    validate_model_weights,
    validate_video_bytes,
)


CORE_PACKAGES: Tuple[str, ...] = (
    "streamlit",
    "opencv-python",
    "ultralytics",
    "torch",
    "torchvision",
    "numpy",
    "pandas",
    "plotly",
    "Pillow",
    "reportlab",
    "pytest",
)


def _get_system_ram_gb() -> Optional[float]:
    """Return total physical RAM in GB on Windows without extra packages."""
    if os.name == "nt":
        try:
            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullTotalPhys / (1024**3), 1)
        except Exception:
            return None
    return None


def _get_installed_versions() -> List[Dict[str, str]]:
    """Query installed distribution versions for core project dependencies."""
    rows: List[Dict[str, str]] = []
    for pkg in CORE_PACKAGES:
        try:
            version = importlib.metadata.version(pkg)
            rows.append({"Package": pkg, "Installed Version": version, "Status": "Installed"})
        except importlib.metadata.PackageNotFoundError:
            rows.append({"Package": pkg, "Installed Version": "—", "Status": "Not Found"})
    return rows


def _detector_code_fingerprint() -> tuple[int, int]:
    """Return `(detector_mtime_ns, schemas_mtime_ns)` so hot-reloads bust cache."""
    from pathlib import Path
    import modules.detection.detector as _det_mod
    import modules.detection.schemas as _sch_mod

    det_mtime = Path(_det_mod.__file__).stat().st_mtime_ns if getattr(_det_mod, "__file__", None) else 0
    sch_mtime = Path(_sch_mod.__file__).stat().st_mtime_ns if getattr(_sch_mod, "__file__", None) else 0
    return (det_mtime, sch_mtime)


def _detector_supports_current_api(detector: object) -> bool:
    """Verify a cached detector instance accepts all current inference flags."""
    import inspect

    detect_fn = getattr(detector, "detect_image", None)
    if detect_fn is None:
        return False
    params = inspect.signature(detect_fn).parameters
    return all(flag in params for flag in ("tiled", "horizon_zoom", "multiscale"))


@st.cache_resource(show_spinner=False)
def _cached_yolo_detector(
    weights_path_str: str,
    mtime_ns: int,
    device: str,
    code_fingerprint: tuple[int, int] = (0, 0),
) -> TrafficSignDetector:
    """Cache a validated TrafficSignDetector keyed by file path, mtime, device, and code version."""
    from pathlib import Path

    _ = code_fingerprint  # Participates in Streamlit cache key
    detector = TrafficSignDetector(
        weights_path=Path(weights_path_str),
        device=device,
    )
    detector.load_model()
    return detector


def load_cached_detector(
    weights_path: object,
    app_settings: AppSettings,
    device: Optional[str] = None,
) -> TrafficSignDetector:
    """Return a cached loaded detector when weights exist, else raise cleanly.

    Never caches missing/incompatible weights or custom test settings paths.
    Automatically rebuilds if a hot-reload left a stale instance cached.
    """
    from pathlib import Path
    import importlib
    from config.settings import settings as default_settings
    import modules.detection.detector as _det_mod

    wp = Path(weights_path)
    resolved_device = (device or app_settings.default_device).lower()
    if wp.is_file() and wp.stat().st_size > 0 and app_settings.project_root == default_settings.project_root:
        fp = _detector_code_fingerprint()
        cached = _cached_yolo_detector(
            str(wp.resolve()),
            wp.stat().st_mtime_ns,
            resolved_device,
            fp,
        )
        if _detector_supports_current_api(cached):
            return cached
        # Hot-reload edge case: cached object predates current `detect_image` signature.
        _cached_yolo_detector.clear()
        fresh_mod = importlib.reload(_det_mod)
        fresh_det = fresh_mod.TrafficSignDetector(
            weights_path=wp,
            device=resolved_device,
            app_settings=app_settings,
        )
        fresh_det.load_model()
        return fresh_det

    detector = TrafficSignDetector(
        weights_path=wp,
        device=resolved_device,
        app_settings=app_settings,
    )
    detector.load_model()
    return detector


def render_overview_page(app_settings: AppSettings) -> None:
    """Render the RoadSafe AI landing overview page."""
    st.markdown(
        """
        **RoadSafe AI** is a computer-vision-based road infrastructure inspection
        platform built for **highway inspection teams**, **road authorities**, and
        **construction contractors**. It supports structured assessment of road
        signage presence, visibility, obstruction, and deficiency prioritisation.
        This application is an **inspection and audit tool**, not a conventional
        turn-by-turn navigation app.
        """
    )

    counts = get_module_status_counts()
    total_modules = sum(counts.values())
    weight_check = validate_model_weights(app_settings=app_settings)
    dir_statuses = check_required_directories(app_settings)
    ready_dirs = sum(1 for item in dir_statuses if item.exists)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Modules Implemented", f"{counts['Implemented']} / {total_modules}")
    col2.metric("Sign Classes Defined", str(len(get_all_sign_classes())))
    col3.metric("Directories Ready", f"{ready_dirs} / {len(dir_statuses)}")
    col4.metric("Inference Device", app_settings.default_device.upper())

    if not weight_check.is_valid:
        st.warning(
            "**Model weights not present:** "
            f"{weight_check.message} Live detection requires trained traffic-sign weights."
        )

    st.info(
        "**Scope Notice:** Modules 1–8 (Foundation, Detection, Video Processing, "
        "Visibility, Obstruction, Missing-Sign Inventory, Warning Distance, and "
        "Risk Prioritisation) are implemented. Module 9 (PDF Inspection Report "
        "Generation) is **not yet implemented**."
    )

    left, right = st.columns([1.25, 1.0])

    with left:
        st.subheader("Module Readiness Overview")
        registry_rows = [
            {
                "Phase": mod.phase,
                "Module": mod.name,
                "Status": mod.status,
                "Location": mod.package_path,
            }
            for mod in get_module_registry()
        ]
        st.dataframe(
            pd.DataFrame(registry_rows),
            width="stretch",
            hide_index=True,
        )

    with right:
        st.subheader("Configured Sign Taxonomy (IRC:67)")
        category_summary = get_category_summary()
        chart_df = pd.DataFrame(
            [
                {"Category": category, "Classes": count}
                for category, count in category_summary.items()
            ]
        )
        fig = px.bar(
            chart_df,
            x="Classes",
            y="Category",
            orientation="h",
            text="Classes",
            color="Category",
            color_discrete_sequence=["#0f172a", "#d97706", "#2563eb"],
        )
        fig.update_layout(
            showlegend=False,
            height=280,
            margin=dict(l=10, r=20, t=10, b=10),
            xaxis_title="Planned Sign Classes",
            yaxis_title="",
        )
        st.plotly_chart(fig, width="stretch")
        st.caption(
            "Counts reflect the target schema in `config/sign_classes.py`, "
            "not trained model outputs."
        )


def render_detection_page(app_settings: AppSettings) -> None:
    """Render Module 2 multi-class traffic-sign detection workbench."""
    import json
    from pathlib import Path

    st.subheader("Traffic Sign Detection")
    st.caption(
        "Detect and classify traffic signs from uploaded road images. "
        "Only traffic-sign-trained models are accepted; generic object detectors are automatically rejected."
    )

    try:
        det_cfg = load_detection_config(app_settings=app_settings)
    except Exception as exc:
        st.error(f"Failed to load detection configuration: {exc}")
        return

    found_weights = list_model_weights(app_settings)
    weight_options = [str(p) for p in found_weights]
    default_target = str(det_cfg.model.weights_path)
    if default_target not in weight_options:
        weight_options.append(default_target)

    # Lazy-load model class coverage preview to avoid eager torch/YOLO cold-load (>25s on CPU)
    # before the inspector runs detection or explicitly requests model inspection.
    coverage_info: Optional[Dict[str, object]] = None
    _target_path = Path(default_target)
    _target_key = (
        (str(_target_path.resolve()), _target_path.stat().st_mtime_ns)
        if _target_path.is_file()
        else None
    )
    _cached_cov = st.session_state.get("det_coverage_preview")
    if (
        isinstance(_cached_cov, dict)
        and _target_key is not None
        and _cached_cov.get("cache_key") == _target_key
    ):
        coverage_info = _cached_cov.get("coverage")  # type: ignore[assignment]

    supported_label = (
        f"{len(coverage_info['supported_classes'])} / {coverage_info['config_class_count']}"
        if coverage_info is not None
        else (f"{det_cfg.num_classes} configured" if found_weights else f"0 / {det_cfg.num_classes}")
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Model Supported Classes", supported_label)
    c2.metric("Extensible Backlog", f"+{len(det_cfg.extended_classes)} classes")
    c3.metric("Discovered Weights", str(len(found_weights)))
    c4.metric("Inference Device", det_cfg.model.device.upper())

    if not found_weights:
        st.warning(
            "**Trained traffic-sign weights not found:** "
            f"No `.pt` or `.onnx` weights are currently placed in `{app_settings.model_weights_dir}`. "
            "Genuine sign recognition requires validated Indian traffic-sign weights. "
            "Prepare your dataset with `python -m modules.detection.dataset_prep` and train via "
            "`python -m modules.detection.trainer`. No fake detections are ever generated."
        )

    with st.expander("Detection Settings", expanded=True):
        s_col1, s_col2, s_col3, s_col4 = st.columns([1.6, 1.0, 1.0, 0.9])
        selected_weights = s_col1.selectbox(
            "Model Weights Path",
            options=weight_options,
            format_func=lambda p: Path(p).name if Path(p).exists() else f"{Path(p).name} (missing)",
            key="det_weights_select",
        )
        conf_threshold = s_col2.slider(
            "Confidence Threshold",
            min_value=0.05,
            max_value=0.95,
            value=float(det_cfg.model.confidence_threshold),
            step=0.05,
            key="det_conf_slider",
        )
        iou_threshold = s_col3.slider(
            "NMS IoU Threshold",
            min_value=0.10,
            max_value=0.90,
            value=float(det_cfg.model.iou_threshold),
            step=0.05,
            key="det_iou_slider",
        )
        imgsz = s_col4.selectbox(
            "Image Size (px)",
            options=[416, 480, 640, 800],
            index=[416, 480, 640, 800].index(det_cfg.model.imgsz)
            if det_cfg.model.imgsz in [416, 480, 640, 800]
            else 2,
            key="det_imgsz_select",
        )
        det_mode_label = st.radio(
            "Detection Mode",
            options=[
                "Standard (Fast)",
                "Multi-Scale (416 + 800 — Distant + Nearby)",
                "Horizon Zoom (Distant Highway Signs)",
                "Smart Tiled (2×2 Overlapping Crops)",
            ],
            index=1,
            horizontal=True,
            help=(
                "Multi-Scale (default) fuses 416 and 800 px passes so nearby recall stays 75% "
                "while lifting distant recall and F1 (0.706 vs 0.639) with zero extra FPs at conf 0.35. "
                "Horizon Zoom adds a centered road-horizon crop (~1.47× linear zoom). "
                "Smart Tiled runs 4 overlapping crops for tiny/edge/hazy signs (~3–5× CPU)."
            ),
            key="det_mode_radio",
        )
        use_multiscale = det_mode_label.startswith("Multi-Scale")
        use_horizon_zoom = det_mode_label.startswith("Horizon Zoom")
        enable_tiled = det_mode_label.startswith("Smart Tiled")

    uploaded_files = st.file_uploader(
        "Upload one or more road images for traffic-sign detection",
        type=None,
        accept_multiple_files=True,
        key="det_image_uploader",
        help="Supports single and batch image inference. Invalid or corrupt files are safely rejected.",
    )

    run_clicked = st.button("Run Traffic Sign Detection", type="primary", disabled=not uploaded_files)

    if run_clicked and uploaded_files:
        valid_items: List[Tuple[str, bytes]] = []
        for uf in uploaded_files:
            raw_bytes = uf.getvalue()
            check = validate_image_bytes(raw_bytes, uf.name, app_settings)
            if check.is_valid:
                valid_items.append((uf.name, raw_bytes))
            else:
                st.error(f"Skipped '{uf.name}': {check.message}")

        if not valid_items:
            st.info("No valid images remained for inference.")
        else:
            try:
                with st.spinner("Loading model weights and running CPU inference..."):
                    detector = load_cached_detector(
                        weights_path=Path(selected_weights),
                        app_settings=app_settings,
                        device=det_cfg.model.device,
                    )
                    _sel_p = Path(selected_weights)
                    if _sel_p.is_file():
                        st.session_state["det_coverage_preview"] = {
                            "cache_key": (str(_sel_p.resolve()), _sel_p.stat().st_mtime_ns),
                            "coverage": detector.get_class_coverage(),
                        }
                    results = detector.detect_batch(
                        [data for _, data in valid_items],
                        image_ids=[name for name, _ in valid_items],
                        conf=conf_threshold,
                        iou=iou_threshold,
                        imgsz=None if use_multiscale else imgsz,
                        tiled=bool(enable_tiled),
                        horizon_zoom=bool(use_horizon_zoom),
                        multiscale=bool(use_multiscale),
                    )
            except ModelNotFoundError as exc:
                st.warning(str(exc))
            except IncompatibleModelError as exc:
                st.error(f"Incompatible model weights: {exc}")
            except DetectionError as exc:
                st.error(f"Detection failed: {exc}")
            else:
                total_dets = sum(r.count for r in results)
                total_small = sum(r.small_object_count() for r in results)
                avg_ms = sum(r.inference_time_ms for r in results) / len(results)

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Images Processed", str(len(results)))
                m2.metric("Total Detections", str(total_dets))
                m3.metric("Small-Object Signs", str(total_small))
                m4.metric("Avg Inference (ms)", f"{avg_ms:.1f}")

                all_rows = []
                combined_counts: Dict[str, int] = {}
                for (name, raw_bytes), res in zip(valid_items, results):
                    st.markdown(f"#### {name} — {res.count} detection(s)")
                    for w in res.warnings:
                        st.warning(w)

                    annotated_img = draw_detections(raw_bytes, res)
                    orig_col, ann_col = st.columns(2)
                    with orig_col:
                        st.image(
                            raw_bytes,
                            caption=f"Original: {name} ({res.image_width}×{res.image_height} px)",
                            width="stretch",
                        )
                    with ann_col:
                        st.image(
                            annotated_img,
                            caption=f"Annotated: {name} ({res.inference_time_ms:.1f} ms)",
                            width="stretch",
                        )
                        st.download_button(
                            label=f"Download Annotated PNG ({name})",
                            data=image_to_png_bytes(annotated_img),
                            file_name=f"annotated_{Path(name).stem}.png",
                            mime="image/png",
                            key=f"dl_png_{name}_{id(res)}",
                        )
                    df = res.to_dataframe()
                    # Objective image-quality check (does NOT invent details or alter inference pixels)
                    import cv2 as _cv2
                    import numpy as _np
                    from io import BytesIO as _BytesIO
                    from PIL import Image as _PILImage

                    _pil_orig = _PILImage.open(_BytesIO(raw_bytes)).convert("RGB")
                    _gray = _cv2.cvtColor(_np.asarray(_pil_orig), _cv2.COLOR_RGB2GRAY)
                    _hsv = _cv2.cvtColor(_np.asarray(_pil_orig), _cv2.COLOR_RGB2HSV)
                    _bright = float(_gray.mean())
                    _contrast = float(_gray.std())
                    _sat = float(_hsv[:, :, 1].mean())
                    _lap = float(_cv2.Laplacian(_gray, _cv2.CV_64F).var())
                    _low_quality = _bright < 35.0 or _contrast < 20.0 or _lap < 25.0
                    _hazy_low_sat = _sat < 35.0 and _contrast < 60.0

                    if _low_quality:
                        st.warning(
                            "**Image quality insufficient for reliable detection** "
                            f"(brightness={_bright:.1f}/255, contrast={_contrast:.1f}, "
                            f"sharpness={_lap:.1f}). Manual verification is recommended."
                        )
                    elif _hazy_low_sat:
                        st.caption(
                            f"Low colour saturation / hazy contrast detected "
                            f"(saturation={_sat:.1f}/255, contrast={_contrast:.1f}). "
                            "Tiny or distant signs may score lower than usual."
                        )

                    if df.empty:
                        st.info(
                            "**No sign detected above the validated threshold** "
                            f"(`conf={conf_threshold:.2f}`). This does **not** confirm a sign is "
                            "missing. For distant, tiny, or hazy highway signs, try **Multi-Scale "
                            "(416 + 800)**, **Horizon Zoom**, or **Smart Tiled** with confidence "
                            "`0.25`. Only classes supported by the loaded model can be detected."
                        )
                    else:
                        band_counts = df["size_band"].value_counts().to_dict()
                        band_summary = " · ".join(f"{k}: **{v}**" for k, v in band_counts.items())
                        st.caption(
                            f"Image-space size distribution (NOT metric distance): {band_summary}"
                        )
                        if any(
                            str(s).startswith("Possible small") for s in df["detection_status"]
                        ):
                            st.info(
                                "One or more detections are **possible small or distant signs** — "
                                "manual verification recommended."
                            )
                        else:
                            st.success("Sign detected.")
                        st.dataframe(df, width="stretch", hide_index=True)
                        all_rows.extend(df.to_dict(orient="records"))
                        for cls_name, cnt in res.class_counts().items():
                            combined_counts[cls_name] = combined_counts.get(cls_name, 0) + cnt

                        # Optional magnified crop inspector (original pixels only, never a new detection)
                        with st.expander(f"Inspect Magnified Crop of Detected Sign ({name})"):
                            crop_options = {
                                f"{idx + 1}. {d.class_name} ({d.confidence * 100:.1f}%) — "
                                f"{d.bbox.width}×{d.bbox.height} px": d
                                for idx, d in enumerate(res.detections)
                            }
                            chosen_lbl = st.selectbox(
                                "Select detection to magnify",
                                options=list(crop_options.keys()),
                                key=f"mag_sel_{name}_{id(res)}",
                            )
                            chosen_det = crop_options[chosen_lbl]
                            bx1, by1, bx2, by2 = chosen_det.bbox.as_xyxy()
                            pad = max(16, int(max(chosen_det.bbox.width, chosen_det.bbox.height) * 0.6))
                            cx1 = max(0, bx1 - pad)
                            cy1 = max(0, by1 - pad)
                            cx2 = min(_pil_orig.width, bx2 + pad)
                            cy2 = min(_pil_orig.height, by2 + pad)
                            crop_img = _pil_orig.crop((cx1, cy1, cx2, cy2))
                            scale = max(2, min(6, int(240 / max(1, max(crop_img.size)))))
                            enlarged = crop_img.resize(
                                (crop_img.width * scale, crop_img.height * scale),
                                _PILImage.Resampling.NEAREST,
                            )
                            st.image(
                                enlarged,
                                caption=(
                                    f"Enlarged crop ({scale}× nearest-neighbour) of original pixels around "
                                    f"{chosen_det.class_name} ({chosen_det.bbox.width}×{chosen_det.bbox.height} px) — "
                                    "NOT additional resolution or a new detection."
                                ),
                                width="content",
                            )

                if combined_counts:
                    chart_df = pd.DataFrame(
                        [{"Class": k, "Count": v} for k, v in sorted(combined_counts.items())]
                    )
                    fig = px.bar(chart_df, x="Class", y="Count", text="Count")
                    fig.update_layout(height=280, margin=dict(l=10, r=10, t=20, b=10))
                    st.plotly_chart(fig, width="stretch")

                exp_col1, exp_col2 = st.columns(2)
                batch_json = json.dumps(
                    {
                        "image_count": len(results),
                        "total_detections": total_dets,
                        "results": [r.to_dict() for r in results],
                    },
                    indent=2,
                )
                exp_col1.download_button(
                    "Download Batch Results (JSON)",
                    data=batch_json,
                    file_name="roadsafe_detections.json",
                    mime="application/json",
                )
                if all_rows:
                    exp_col2.download_button(
                        "Download Batch Results (CSV)",
                        data=pd.DataFrame(all_rows).to_csv(index=False),
                        file_name="roadsafe_detections.csv",
                        mime="text/csv",
                    )

    st.divider()
    expander_title = (
        f"Loaded Model Class Support ({len(coverage_info['supported_classes'])} supported / "
        f"{len(coverage_info['unsupported_config_classes'])} unsupported of {det_cfg.num_classes} configured)"
        if coverage_info is not None
        else f"Configured Class Profile ({det_cfg.num_classes} classes — inspect model on demand)"
    )
    with st.expander(expander_title):
        if coverage_info is None and found_weights and _target_path.is_file():
            st.caption(
                "Model weights are loaded lazily to keep page navigation fast. "
                "Run detection above or click below to inspect the exact classes supported by the active weights."
            )
            if st.button("Inspect Loaded Model Classes", key="det_inspect_model_classes"):
                try:
                    with st.spinner("Loading model metadata..."):
                        _preview_det = load_cached_detector(
                            weights_path=_target_path,
                            app_settings=app_settings,
                            device=det_cfg.model.device,
                        )
                        st.session_state["det_coverage_preview"] = {
                            "cache_key": _target_key,
                            "coverage": _preview_det.get_class_coverage(),
                        }
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not inspect model classes: {exc}")
        if coverage_info is not None:
            st.markdown(
                "**Supported by the currently loaded model** "
                "(only these classes can be detected by the active weights):"
            )
            st.dataframe(
                pd.DataFrame(coverage_info["supported_classes"]),
                width="stretch",
                hide_index=True,
            )
            if coverage_info["unsupported_config_classes"]:
                st.markdown(
                    "**Class unsupported by the current model** "
                    "(configured in `roadsafe_detection.yaml`, but 0 training samples in current weights — "
                    "cannot be detected until labelled data is collected and trained):"
                )
                st.dataframe(
                    pd.DataFrame(coverage_info["unsupported_config_classes"]),
                    width="stretch",
                    hide_index=True,
                )
            if coverage_info["unmapped_model_classes"]:
                st.markdown("**Unmapped raw model labels (retained verbatim):**")
                st.dataframe(
                    pd.DataFrame(coverage_info["unmapped_model_classes"]),
                    width="stretch",
                    hide_index=True,
                )
        else:
            active_df = pd.DataFrame(
                [
                    {
                        "ID": c.class_id,
                        "Code": c.code,
                        "Display Name": c.name,
                        "Group": c.group,
                        "IRC Ref": c.irc_reference,
                        "Priority": c.priority,
                    }
                    for c in det_cfg.classes
                ]
            )
            st.markdown("**Configured Taxonomy (`roadsafe_detection.yaml`)**")
            st.dataframe(active_df, width="stretch", hide_index=True)

        if det_cfg.extended_classes:
            st.markdown(
                "**Extensible Expansion Backlog** (promote into `classes` in "
                "`models/model_config/roadsafe_detection.yaml` when labelled data is ready)"
            )
            st.dataframe(
                pd.DataFrame(list(det_cfg.extended_classes)),
                width="stretch",
                hide_index=True,
            )


def render_video_analysis_page(app_settings: AppSettings) -> None:
    """Render Module 3 streaming road video processing & frame analysis page."""
    import json
    from pathlib import Path

    st.subheader("Video Analysis & Frame Extraction")
    st.caption(
        "Extract sampled frames from road inspection videos, screen frame quality, "
        "run traffic sign detection when a compatible model is available, and track repeated observations."
    )

    found_weights = list_model_weights(app_settings)
    if not found_weights:
        st.warning(
            "**Detection model unavailable:** No compatible traffic-sign weights are configured yet. "
            "Videos can still be validated and sampled into raw evidence frames without mock detections."
        )

    uploaded_video = st.file_uploader(
        "Upload a road inspection video (MP4, AVI, MOV, MKV, WEBM)",
        type=None,
        key="vid_proc_uploader",
        help="Large videos are streamed one frame at a time and temporary copies are deleted immediately.",
    )
    selected_vid_sample = render_sample_video_selector(
        app_settings=app_settings,
        key_prefix="vid_tab",
        heading="Try a Sample Video",
    )

    with st.expander("Sampling, Resolution & Tracking Controls", expanded=True):
        c1, c2, c3, c4 = st.columns(4)
        sampling_mode = c1.selectbox(
            "Sampling Mode",
            options=["interval", "fps", "time"],
            key="vid_sampling_mode",
        )
        frame_interval = c2.number_input(
            "Frame Interval (every Nth)",
            min_value=1,
            max_value=300,
            value=int(app_settings.frame_sample_interval),
            disabled=(sampling_mode != "interval"),
            key="vid_frame_interval",
        )
        target_fps = c3.number_input(
            "Sample FPS",
            min_value=0.1,
            max_value=30.0,
            value=float(app_settings.default_video_sample_fps),
            step=0.5,
            disabled=(sampling_mode != "fps"),
            key="vid_target_fps",
        )
        time_interval_sec = c4.number_input(
            "Time Interval (sec)",
            min_value=0.1,
            max_value=60.0,
            value=1.0,
            step=0.5,
            disabled=(sampling_mode != "time"),
            key="vid_time_interval",
        )

        r1, r2, r3, r4 = st.columns(4)
        max_frames = r1.number_input(
            "Max Sampled Frames",
            min_value=1,
            max_value=int(app_settings.max_video_frames),
            value=min(60, int(app_settings.max_video_frames)),
            key="vid_max_frames",
        )
        resize_width = r2.selectbox(
            "Max Processing Width (px)",
            options=[480, 640, 800, 960, 1280],
            index=3,
            key="vid_resize_width",
        )
        batch_size = r3.selectbox(
            "CPU Batch Size",
            options=[1, 2, 4, 8],
            index=2,
            key="vid_batch_size",
        )
        conf_threshold = r4.slider(
            "Confidence Threshold",
            min_value=0.05,
            max_value=0.95,
            value=float(app_settings.default_confidence_threshold),
            step=0.05,
            key="vid_conf_slider",
        )

        t1, t2, t3, t4 = st.columns(4)
        enable_tracking = t1.checkbox("Enable IoU Tracking", value=True, key="vid_track_on")
        tracking_iou = t2.slider(
            "Tracking Min IoU",
            min_value=0.10,
            max_value=0.80,
            value=0.25,
            step=0.05,
            disabled=not enable_tracking,
            key="vid_track_iou",
        )
        save_raw = t3.checkbox("Save Raw Frames", value=True, key="vid_save_raw")
        save_annotated = t4.checkbox("Save Annotated Frames", value=True, key="vid_save_ann")

        weight_choices = [str(p) for p in found_weights]
        if not weight_choices:
            weight_choices = [str(app_settings.default_model_weights_path)]
        selected_weights = st.selectbox(
            "Detection Weights",
            options=weight_choices,
            format_func=lambda p: Path(p).name if Path(p).exists() else f"{Path(p).name} (missing)",
            key="vid_weights_select",
        )

    has_video_input = uploaded_video is not None or selected_vid_sample is not None
    if st.button("Process Video", type="primary", disabled=not has_video_input):
        sampling_cfg = FrameSamplingConfig(
            sampling_mode=sampling_mode,
            frame_interval=int(frame_interval),
            target_fps=float(target_fps),
            time_interval_sec=float(time_interval_sec),
            max_frames=int(max_frames),
            resize_max_width=int(resize_width),
            batch_size=int(batch_size),
            save_raw_frames=bool(save_raw),
            save_annotated_frames=bool(save_annotated),
        )
        progress_bar = st.progress(0.0, text="Validating uploaded video...")

        def _update_progress(pct: float, message: str) -> None:
            progress_bar.progress(max(0.0, min(1.0, pct)), text=message)

        try:
            if uploaded_video is not None:
                vid_bytes = uploaded_video.getvalue()
                vid_name = uploaded_video.name
            else:
                sample_vid_path = app_settings.project_root / str(selected_vid_sample["path"])
                vid_bytes = sample_vid_path.read_bytes()
                vid_name = sample_vid_path.name

            with temporary_video_file(vid_bytes, vid_name, app_settings) as temp_path:
                is_valid, val_msg, _ = validate_video_file(temp_path, app_settings)
                if not is_valid:
                    progress_bar.empty()
                    st.error(val_msg)
                    return

                result = process_road_video(
                    video_path=temp_path,
                    sampling_config=sampling_cfg,
                    weights_path=Path(selected_weights),
                    confidence_threshold=float(conf_threshold),
                    enable_tracking=bool(enable_tracking),
                    tracking_min_iou=float(tracking_iou),
                    progress_callback=_update_progress,
                    app_settings=app_settings,
                )
            st.session_state["last_video_inspection"] = result
        except (InvalidVideoError, VideoProcessingError) as exc:
            progress_bar.empty()
            st.error(str(exc))
            return
        except Exception as exc:
            progress_bar.empty()
            st.error(f"Unexpected error during video processing: {exc}")
            return

    last_result = st.session_state.get("last_video_inspection")
    if last_result is not None:
        st.divider()
        st.markdown(f"### Inspection Summary: `{last_result.inspection_id}`")

        if not last_result.model_available:
            st.warning(
                f"**Frames extracted without AI inference:** {last_result.model_status_message}"
            )
        elif last_result.status == "completed_no_detections":
            st.info("Video processed cleanly; no traffic signs exceeded the confidence threshold.")
        else:
            st.success(f"Video inspection completed ({last_result.status}).")

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Frames Extracted", str(last_result.frames_extracted))
        m2.metric("Frame Detections", str(last_result.frame_level_detections_total))
        m3.metric("Unique Tracks", str(last_result.unique_track_count))
        m4.metric("Repeated Detections", str(last_result.repeated_detection_count))
        m5.metric("Speed (FPS)", f"{last_result.processing_fps:.2f}")

        meta_col, track_col = st.columns([1.0, 1.4])
        with meta_col:
            st.markdown("**Video Metadata**")
            st.json(last_result.video_metadata.to_dict())
        with track_col:
            st.markdown("**Tracked Sign Observations**")
            tracks_df = last_result.to_tracks_dataframe()
            if tracks_df.empty:
                st.caption("No tracked sign observations recorded for this inspection.")
            else:
                st.dataframe(tracks_df, width="stretch", hide_index=True)
                st.caption(
                    "Note: IoU tracking links boxes across consecutive sampled frames "
                    "without appearance embeddings; physical identity is not guaranteed "
                    "across occlusion or large camera motion."
                )

        st.markdown("**Extracted Frame Timeline**")
        frames_df = last_result.to_frames_dataframe()
        if not frames_df.empty:
            st.dataframe(frames_df, width="stretch", hide_index=True)

        # Evidence frame preview selector
        preview_candidates = [
            rec
            for rec in last_result.frames
            if rec.frame_info.saved_annotated_path or rec.frame_info.saved_raw_path
        ]
        if preview_candidates:
            st.markdown("**Evidence Frame Preview**")
            labels = [
                f"Frame {r.frame_info.frame_index} ({r.frame_info.timestamp_formatted}) — {r.detection_count} sign(s)"
                for r in preview_candidates
            ]
            chosen_idx = st.selectbox(
                "Select frame to inspect",
                options=range(len(preview_candidates)),
                format_func=lambda i: labels[i],
                key="vid_preview_selector",
            )
            chosen = preview_candidates[chosen_idx]
            img_path = chosen.frame_info.saved_annotated_path or chosen.frame_info.saved_raw_path
            if img_path and Path(img_path).is_file():
                st.image(
                    img_path,
                    caption=(
                        f"{Path(img_path).name} | Timestamp {chosen.frame_info.timestamp_formatted} | "
                        f"Quality: {chosen.frame_info.quality.quality_status}"
                    ),
                    width="stretch",
                )
            if chosen.detections:
                st.json(chosen.detections)

        d1, d2 = st.columns(2)
        d1.download_button(
            "Download Inspection Summary (JSON)",
            data=json.dumps(last_result.to_dict(), indent=2),
            file_name=f"{last_result.inspection_id}_summary.json",
            mime="application/json",
        )
        if last_result.tracks:
            d2.download_button(
                "Download Tracked Observations (CSV)",
                data=last_result.to_tracks_dataframe().to_csv(index=False),
                file_name=f"{last_result.inspection_id}_tracks.csv",
                mime="text/csv",
            )


def _render_direct_video_input(
    app_settings: AppSettings,
    key_prefix: str,
    allowed_categories: List[str],
    button_label: str = "Process Video",
) -> Optional[object]:
    """Reusable direct video upload + sample selector feeding the existing pipeline.

    Reuses `temporary_video_file`, `validate_video_file`, and `process_road_video`
    so no duplicate video-processing logic is introduced.
    """
    from pathlib import Path

    uploaded_vid = st.file_uploader(
        "Upload a road video (MP4, AVI, MOV, MKV, WEBM)",
        type=None,
        key=f"{key_prefix}_direct_vid_upload",
        help="Videos are validated and streamed frame-by-frame to keep memory usage bounded.",
    )
    sample_vid = render_sample_video_selector(
        app_settings=app_settings,
        key_prefix=f"{key_prefix}_vid_sample",
        allowed_categories=allowed_categories,
        heading="Try Sample Video",
    )

    vid_bytes: Optional[bytes] = None
    vid_name = ""
    if uploaded_vid is not None:
        vid_bytes = uploaded_vid.getvalue()
        vid_name = uploaded_vid.name
    elif sample_vid is not None:
        sample_abs = app_settings.project_root / str(sample_vid["path"])
        if sample_abs.is_file():
            vid_bytes = sample_abs.read_bytes()
            vid_name = sample_abs.name

    if vid_bytes is not None:
        st.video(vid_bytes)
        with temporary_video_file(vid_bytes, vid_name, app_settings) as preview_path:
            ok, msg, meta = validate_video_file(preview_path, app_settings)
            if ok and meta is not None:
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Filename", vid_name[:22])
                m2.metric("Duration", f"{meta.duration_seconds:.1f} s")
                m3.metric("Resolution", f"{meta.width}×{meta.height}")
                m4.metric("FPS", f"{meta.fps:.1f}")
            else:
                st.error(msg)

    found_weights = list_model_weights(app_settings)
    if not found_weights:
        st.warning(
            "**Detection model unavailable:** No compatible traffic-sign weights found. "
            "Frames can still be extracted and screened, without mock detections. "
            "Standalone image analysis remains fully available."
        )

    s1, s2, s3, s4 = st.columns(4)
    frame_interval = s1.number_input(
        "Frame Interval",
        min_value=1,
        max_value=120,
        value=max(5, int(app_settings.frame_sample_interval)),
        key=f"{key_prefix}_vid_interval",
    )
    max_frames = s2.number_input(
        "Max Frames",
        min_value=1,
        max_value=min(120, int(app_settings.max_video_frames)),
        value=min(30, int(app_settings.max_video_frames)),
        key=f"{key_prefix}_vid_max_frames",
    )
    conf_thresh = s3.slider(
        "Confidence Threshold",
        min_value=0.05,
        max_value=0.95,
        value=float(app_settings.default_confidence_threshold),
        step=0.05,
        key=f"{key_prefix}_vid_conf",
    )
    w_opts = [str(p) for p in found_weights] or [str(app_settings.default_model_weights_path)]
    selected_w = s4.selectbox(
        "Detection Model",
        options=w_opts,
        format_func=lambda p: Path(p).name if Path(p).exists() else "Not configured",
        key=f"{key_prefix}_vid_weights",
    )
    vid_det_mode = st.radio(
        "Detection Mode",
        options=[
            "Standard (Fast)",
            "Multi-Scale (416 + 800 — Distant + Nearby)",
            "Horizon Zoom (Distant Highway Signs)",
            "Smart Tiled (2×2 Overlapping Crops)",
        ],
        index=0,
        horizontal=True,
        help="Uses the exact same shared TrafficSignDetector pipeline as image detection.",
        key=f"{key_prefix}_vid_det_mode",
    )
    vid_multiscale = vid_det_mode.startswith("Multi-Scale")
    vid_horizon_zoom = vid_det_mode.startswith("Horizon Zoom")
    enable_tiled = vid_det_mode.startswith("Smart Tiled")

    if st.button(button_label, type="primary", disabled=(vid_bytes is None), key=f"{key_prefix}_vid_run"):
        prog = st.progress(0.0, text="Validating video...")
        try:
            with temporary_video_file(vid_bytes, vid_name, app_settings) as tmp_path:
                ok, msg, _ = validate_video_file(tmp_path, app_settings)
                if not ok:
                    prog.empty()
                    st.error(msg)
                    return None
                det_obj = None
                if Path(selected_w).is_file():
                    try:
                        det_obj = TrafficSignDetector(
                            weights_path=Path(selected_w),
                            confidence_threshold=float(conf_thresh),
                            image_size=416 if vid_horizon_zoom else int(app_settings.default_image_size),
                            app_settings=app_settings,
                            default_tiled=bool(enable_tiled),
                            default_horizon_zoom=bool(vid_horizon_zoom),
                            default_multiscale=bool(vid_multiscale),
                        )
                        det_obj.load_model()
                    except Exception:
                        det_obj = None
                res = process_road_video(
                    video_path=tmp_path,
                    sampling_config=FrameSamplingConfig(
                        sampling_mode="interval",
                        frame_interval=int(frame_interval),
                        max_frames=int(max_frames),
                        resize_max_width=int(app_settings.default_video_resize_width),
                        save_raw_frames=True,
                        save_annotated_frames=True,
                    ),
                    detector=det_obj,
                    weights_path=Path(selected_w),
                    confidence_threshold=float(conf_thresh),
                    enable_tracking=True,
                    progress_callback=lambda pct, txt: prog.progress(max(0.0, min(1.0, pct)), text=txt),
                    app_settings=app_settings,
                )
            st.session_state["last_video_inspection"] = res
            prog.progress(1.0, text="Video frames extracted and analysed.")
            return res
        except (InvalidVideoError, VideoProcessingError) as exc:
            prog.empty()
            st.error(str(exc))
        except Exception as exc:
            prog.empty()
            st.error(f"Unexpected video processing error: {exc}")
    return None


def render_visibility_page(app_settings: AppSettings) -> None:
    """Render Module 4 explainable sign condition & visibility assessment page."""
    import json
    from io import BytesIO
    from pathlib import Path
    from PIL import Image, ImageDraw

    st.subheader("Sign Visibility & Condition")
    st.caption(
        "Evaluate sign brightness, contrast, blur, sharpness, saturation, and environmental visibility. "
        "Flagged issues represent potential visual anomalies requiring inspector verification."
    )

    thresholds = load_visibility_thresholds(app_settings=app_settings)

    tab_image, tab_video = st.tabs(
        ["Option A – Upload Image", "Option B – Upload / Analyse Video"]
    )

    with tab_image:
        st.markdown(
            "Upload a cropped traffic-sign image (or a road image with a manual bounding box) "
            "to inspect measured brightness, contrast, blur, sharpness, noise, saturation, "
            "illumination, and haze proxies."
        )
        uploaded = st.file_uploader(
            "Upload a sign image or road frame",
            type=None,
            key="vis_image_uploader",
        )
        if uploaded is not None:
            raw_bytes = uploaded.getvalue()
            check = validate_image_bytes(raw_bytes, uploaded.name, app_settings)
            if not check.is_valid:
                st.error(check.message)
            else:
                pil_img = Image.open(BytesIO(raw_bytes)).convert("RGB")
                w, h = pil_img.size

                use_full = st.checkbox(
                    "Analyse entire uploaded image as cropped sign ROI",
                    value=True,
                    key="vis_use_full_img",
                )
                if use_full:
                    bbox = (0, 0, w, h)
                else:
                    b1, b2, b3, b4 = st.columns(4)
                    x1 = int(b1.number_input("x1", 0, max(0, w - 1), 0, key="vis_x1"))
                    y1 = int(b2.number_input("y1", 0, max(0, h - 1), 0, key="vis_y1"))
                    x2 = int(b3.number_input("x2", 1, w, w, key="vis_x2"))
                    y2 = int(b4.number_input("y2", 1, h, h, key="vis_y2"))
                    bbox = (x1, y1, x2, y2)

                sign_label = st.text_input(
                    "Sign label (manual ROI)", value="Traffic Sign", key="vis_sign_label"
                )

                try:
                    assessment = assess_sign_crop(
                        image=pil_img,
                        bbox=bbox,
                        class_name=sign_label.strip() or "Traffic Sign",
                        inspection_id="manual_visibility_check",
                        detection_id=Path(uploaded.name).stem,
                        thresholds=thresholds,
                    )
                except InvalidROIError as exc:
                    st.error(f"Invalid ROI: {exc}")
                else:
                    # Highlight ROI on original image copy
                    overlay = pil_img.copy()
                    draw = ImageDraw.Draw(overlay)
                    draw.rectangle(list(assessment.bbox_original), outline=(245, 158, 11), width=3)
                    crop_pil = pil_img.crop(assessment.bbox_original)

                    c_orig, c_crop = st.columns([1.2, 1.0])
                    c_orig.image(overlay, caption="Original Image (ROI highlighted)", width="stretch")
                    c_crop.image(crop_pil, caption=f"Extracted Sign Crop ({assessment.measured_quality.roi_width}x{assessment.measured_quality.roi_height} px)", width="stretch")

                    q = assessment.measured_quality
                    e = assessment.environmental_visibility
                    cond = assessment.condition_observation

                    if not assessment.visibility_concerns:
                        st.success(f"**{cond.condition_label}** (Evidence strength: {assessment.evidence_strength})")
                    else:
                        st.warning(f"**{cond.condition_label}** — Requires manual verification (Evidence strength: {assessment.evidence_strength})")

                    m1, m2, m3, m4, m5 = st.columns(5)
                    m1.metric("Brightness", f"{q.mean_brightness:.1f}/255")
                    m2.metric("RMS Contrast", f"{q.rms_contrast:.1f}")
                    m3.metric("Blur (Laplacian)", f"{q.laplacian_variance:.1f}")
                    m4.metric("Sharpness (Tenengrad)", f"{q.tenengrad_sharpness:.0f}")
                    m5.metric("Saturation", f"{q.mean_saturation:.1f}/255")

                    m6, m7, m8, m9 = st.columns(4)
                    m6.metric("Noise Proxy", f"{q.noise_estimate:.2f}")
                    m7.metric("Haze Index", f"{e.haze_index:.2f}")
                    m8.metric("Illum. Quad Std", f"{e.illumination_quadrant_std:.1f}")
                    m9.metric("Backlight Delta", f"{e.backlighting_delta:.1f}")

                    st.markdown("**Assessment Explanation (Measured CV Properties Only)**")
                    st.info(assessment.assessment_explanation)

                    st.download_button(
                        "Download Assessment Report (JSON)",
                        data=json.dumps(assessment.to_dict(), indent=2),
                        file_name=f"{Path(uploaded.name).stem}_visibility.json",
                        mime="application/json",
                    )

    with tab_video:
        new_vid_res = _render_direct_video_input(
            app_settings=app_settings,
            key_prefix="vis",
            allowed_categories=["Visibility & Condition", "Complete Road Inspection"],
            button_label="Process Video & Run Visibility Analysis",
        )
        if new_vid_res is not None:
            if new_vid_res.model_available and new_vid_res.frame_level_detections_total > 0:
                report = assess_video_inspection(
                    video_result=new_vid_res,
                    thresholds=thresholds,
                    app_settings=app_settings,
                )
                st.session_state["last_visibility_report"] = report
            else:
                st.session_state.pop("last_visibility_report", None)

        last_video_res = st.session_state.get("last_video_inspection")
        if last_video_res is None:
            st.info(
                "Upload a road video above (or choose **Try Sample Video**) to run "
                "timestamped multi-frame visibility and condition assessment."
            )
        elif not last_video_res.model_available or last_video_res.frame_level_detections_total == 0:
            st.warning(
                f"Latest inspection `{last_video_res.inspection_id}` contains 0 detected signs "
                f"across {last_video_res.frames_extracted} sampled frame(s) "
                f"(status: `{last_video_res.status}`). Only detected sign crops are analysed."
            )
        else:
            st.caption(
                f"Active video inspection: `{last_video_res.inspection_id}` — "
                f"{last_video_res.frames_extracted} frame(s), "
                f"{last_video_res.frame_level_detections_total} detection(s), "
                f"{last_video_res.unique_track_count} unique track(s)."
            )
            if st.button("Re-run Visibility Assessment on Latest Video Inspection", type="secondary"):
                report = assess_video_inspection(
                    video_result=last_video_res,
                    thresholds=thresholds,
                    app_settings=app_settings,
                )
                st.session_state["last_visibility_report"] = report

            vis_rep = st.session_state.get("last_visibility_report")
            if vis_rep is not None:
                assessments = vis_rep["assessments"]
                temporals = vis_rep["temporal_summaries"]
                st.success(
                    f"Assessed {len(assessments)} sign crop(s) across {len(temporals)} tracked sign(s)."
                )
                if temporals:
                    st.markdown("**Temporal Evidence Comparison (Best-Quality Frame Selection)**")
                    t_rows = [
                        {
                            "Track ID": t.track_id,
                            "Sign Class": t.class_name,
                            "Observations": t.observation_count,
                            "Best Frame": t.best_frame_number,
                            "Summary": t.summary_label,
                            "Persistent Concerns": ", ".join(t.persistent_concerns) or "None",
                            "Transient Concerns": ", ".join(t.transient_concerns) or "None",
                        }
                        for t in temporals
                    ]
                    st.dataframe(pd.DataFrame(t_rows), width="stretch", hide_index=True)

                if assessments:
                    st.markdown("**Per-Crop Measurements**")
                    st.dataframe(
                        pd.DataFrame([a.to_flat_row() for a in assessments]),
                        width="stretch",
                        hide_index=True,
                    )
                    crop_items = [a for a in assessments if a.crop_path and Path(a.crop_path).is_file()]
                    if crop_items:
                        st.markdown("**Extracted Sign Crop Evidence**")
                        ev_cols = st.columns(min(4, len(crop_items)))
                        for idx, a in enumerate(crop_items[:4]):
                            ev_cols[idx].image(
                                a.crop_path,
                                caption=f"{a.class_name} @ {a.timestamp_formatted} ({a.condition_observation.condition_label})",
                                width="stretch",
                            )
                    json_file = Path(vis_rep["json_report_path"])
                    if json_file.is_file():
                        st.download_button(
                            "Download Full Visibility Report (JSON)",
                            data=json_file.read_text(encoding="utf-8"),
                            file_name=json_file.name,
                            mime="application/json",
                        )

    with st.expander("View Active Thresholds (`models/model_config/visibility_thresholds.yaml`)"):
        st.json(thresholds.__dict__)


def render_obstruction_page(app_settings: AppSettings) -> None:
    """Render Module 5 traffic-sign obstruction detection & spatial analysis page."""
    import json
    from io import BytesIO
    from pathlib import Path
    import cv2
    import numpy as np
    from PIL import Image

    st.subheader("Obstruction Analysis")
    st.caption(
        "Check whether detected signs are partially or substantially obscured by vegetation "
        "or nearby objects. Bounding-box overlap is an approximation, not true 3D occlusion."
    )

    obs_cfg = load_obstruction_config(app_settings=app_settings)
    aux_det = AuxiliaryObstructionDetector(obs_cfg)
    aux_status = aux_det.get_status()
    if not aux_status["enabled"] or not aux_status["weights_exists"]:
        st.info(
            "**Auxiliary object/segmentation model not active:** "
            f"{aux_status['supported_categories_note']} "
            "Vegetation-mask intrusion and sign-to-sign spatial overlap checks are active."
        )

    tab_img, tab_vid = st.tabs(
        ["Option A – Upload Image", "Option B – Upload / Analyse Video"]
    )

    with tab_img:
        uploaded = st.file_uploader(
            "Upload a road or sign image for obstruction analysis",
            type=None,
            key="obs_image_uploader",
        )
        if uploaded is not None:
            raw = uploaded.getvalue()
            check = validate_image_bytes(raw, uploaded.name, app_settings)
            if not check.is_valid:
                st.error(check.message)
            else:
                pil_img = Image.open(BytesIO(raw)).convert("RGB")
                w, h = pil_img.size
                bgr = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)

                use_full = st.checkbox(
                    "Use entire image as sign ROI", value=True, key="obs_use_full"
                )
                if use_full:
                    bbox = (0, 0, w, h)
                else:
                    b1, b2, b3, b4 = st.columns(4)
                    x1 = int(b1.number_input("x1", 0, max(0, w - 1), 0, key="obs_x1"))
                    y1 = int(b2.number_input("y1", 0, max(0, h - 1), 0, key="obs_y1"))
                    x2 = int(b3.number_input("x2", 1, w, w, key="obs_x2"))
                    y2 = int(b4.number_input("y2", 1, h, h, key="obs_y2"))
                    bbox = (x1, y1, x2, y2)

                sign_label = st.text_input("Sign label", value="Traffic Sign", key="obs_sign_label")
                try:
                    assessment = assess_sign_obstruction(
                        image=bgr,
                        sign_bbox=bbox,
                        class_name=sign_label.strip() or "Traffic Sign",
                        inspection_id="manual_obstruction_check",
                        detection_id=Path(uploaded.name).stem,
                        config=obs_cfg,
                    )
                    veg_res, veg_mask = analyze_vegetation_occlusion(
                        bgr, assessment.sign_bbox, obs_cfg, sign_label
                    )
                    rendered_bgr = render_obstruction_evidence(
                        bgr, assessment, veg_mask if veg_res.is_potential_obstruction else None
                    )
                    rendered_rgb = cv2.cvtColor(rendered_bgr, cv2.COLOR_BGR2RGB)
                except ObstructionError as exc:
                    st.error(str(exc))
                else:
                    c1, c2 = st.columns([1.2, 1.0])
                    c1.image(pil_img, caption="Original Image (preserved)", width="stretch")
                    c2.image(rendered_rgb, caption="Obstruction Evidence Overlay", width="stretch")

                    if assessment.status == "no_obstruction_detected":
                        st.success(f"Status: **{assessment.status}** (confidence: {assessment.confidence:.2f})")
                    elif assessment.status == "uncertain":
                        st.warning(f"Status: **{assessment.status}** — Manual verification required.")
                    else:
                        st.error(
                            f"Status: **{assessment.status}** | Category: **{assessment.obstruction_category}** | "
                            f"Overlap: **{assessment.estimated_overlap_ratio*100:.1f}%**"
                        )

                    st.info(assessment.explanation)
                    st.download_button(
                        "Download Obstruction Report (JSON)",
                        data=json.dumps(assessment.to_dict(), indent=2),
                        file_name=f"{Path(uploaded.name).stem}_obstruction.json",
                        mime="application/json",
                    )

    with tab_vid:
        new_obs_vid = _render_direct_video_input(
            app_settings=app_settings,
            key_prefix="obs",
            allowed_categories=["Obstruction Analysis", "Complete Road Inspection"],
            button_label="Process Video & Run Obstruction Analysis",
        )
        if new_obs_vid is not None:
            if new_obs_vid.model_available and new_obs_vid.frame_level_detections_total > 0:
                rep = assess_video_obstructions(
                    video_result=new_obs_vid, config=obs_cfg, app_settings=app_settings
                )
                st.session_state["last_obstruction_report"] = rep
            else:
                st.session_state.pop("last_obstruction_report", None)

        last_vid = st.session_state.get("last_video_inspection")
        if last_vid is None:
            st.info(
                "Upload a road video above (or choose **Try Sample Video**) to run "
                "temporal obstruction analysis across sampled frames."
            )
        elif not last_vid.model_available or last_vid.frame_level_detections_total == 0:
            st.warning(
                f"Latest inspection `{last_vid.inspection_id}` has 0 detected signs "
                f"across {last_vid.frames_extracted} sampled frame(s) "
                f"(status: `{last_vid.status}`)."
            )
        else:
            st.caption(
                f"Active video inspection: `{last_vid.inspection_id}` — "
                f"{last_vid.frames_extracted} frame(s), "
                f"{last_vid.frame_level_detections_total} detection(s), "
                f"{last_vid.unique_track_count} unique track(s)."
            )
            if st.button("Re-run Temporal Obstruction Analysis", type="secondary"):
                rep = assess_video_obstructions(
                    video_result=last_vid, config=obs_cfg, app_settings=app_settings
                )
                st.session_state["last_obstruction_report"] = rep

            obs_rep = st.session_state.get("last_obstruction_report")
            if obs_rep is not None:
                temporals = obs_rep["temporal_summaries"]
                assessments = obs_rep["assessments"]
                st.success(
                    f"Evaluated {len(assessments)} detection(s) across {len(temporals)} track(s)."
                )
                if temporals:
                    t_rows = [
                        {
                            "Track ID": t.track_id,
                            "Sign": t.class_name,
                            "Temporal Status": t.temporal_status,
                            "Category": t.dominant_category,
                            "Obstructed / Total": f"{t.obstructed_frame_count}/{t.observation_count}",
                            "Max Overlap %": round(t.max_overlap_ratio * 100, 1),
                            "Manual Check": t.manual_verification_status,
                        }
                        for t in temporals
                    ]
                    st.dataframe(pd.DataFrame(t_rows), width="stretch", hide_index=True)

                ev_items = [a for a in assessments if a.evidence_image_path and Path(a.evidence_image_path).is_file()]
                if ev_items:
                    st.markdown("**Annotated Obstruction Evidence Frames**")
                    ev_cols = st.columns(min(4, len(ev_items)))
                    for idx, a in enumerate(ev_items[:4]):
                        ev_cols[idx].image(
                            a.evidence_image_path,
                            caption=f"{a.class_name} @ {a.timestamp_formatted} ({a.status})",
                            width="stretch",
                        )

                json_file = Path(obs_rep["json_report_path"])
                if json_file.is_file():
                    st.download_button(
                        "Download Full Obstruction Report (JSON)",
                        data=json_file.read_text(encoding="utf-8"),
                        file_name=json_file.name,
                        mime="application/json",
                    )


def _load_missing_sign_demo_gt(app_settings: AppSettings) -> List[Dict[str, object]]:
    """Load synthetic Missing-Sign demonstration scenario metadata if available."""
    import json

    gt_path = app_settings.project_root / "data" / "sample" / "missing_sign" / "missing_sign_ground_truth.json"
    if not gt_path.is_file():
        return []
    try:
        payload = json.loads(gt_path.read_text(encoding="utf-8"))
        items = payload.get("scenarios", [])
        return items if isinstance(items, list) else []
    except Exception:
        return []


def _render_segment_details_card(seg: object) -> None:
    """Render readable inspector-facing road segment details (NO raw JSON by default)."""
    from modules.missing_sign.schemas import humanize_label

    if getattr(seg, "is_sample_data", False):
        st.warning(
            "**DEMO DATA – This is illustrative sample information and is not verified "
            "road-authority inventory.**"
        )
    else:
        st.success(
            f"**Inventory Source:** {seg.inventory_source}  ·  "
            f"**Last Verified:** {seg.last_verification_date or 'Date not recorded'}"
        )

    st.markdown("##### A. Road Segment Details")
    d1, d2, d3 = st.columns(3)
    d1.markdown(f"**Segment ID:** `{seg.segment_id}`  \n**Road Category:** {seg.road_category}")
    d2.markdown(f"**Road Name:** {seg.road_name}  \n**Inventory Source:** {seg.inventory_source}")
    start_loc = f"{seg.start_lat:.5f}, {seg.start_lon:.5f}" if (seg.start_lat is not None and seg.start_lon is not None) else "Not specified"
    end_loc = f"{seg.end_lat:.5f}, {seg.end_lon:.5f}" if (seg.end_lat is not None and seg.end_lon is not None) else "Not specified"
    d3.markdown(f"**Last Verification:** {seg.last_verification_date or 'Not recorded'}  \n**Start → End:** {start_loc} → {end_loc}")
    if seg.description:
        st.caption(seg.description)

    st.markdown("##### B. Known Road Hazards")
    if seg.known_hazards:
        st.markdown("  ·  ".join(f"**{humanize_label(h)}**" for h in seg.known_hazards))
    else:
        st.caption("No known hazards listed for this segment.")

    st.markdown("##### C. Expected Traffic Signs")
    w_col, r_col, t_col = st.columns(3)
    with w_col:
        st.markdown("**Expected Warning Signs**")
        if seg.expected_warning_signs:
            for s in seg.expected_warning_signs:
                st.markdown(f"- {humanize_label(s)}")
        else:
            st.caption("None listed")
    with r_col:
        st.markdown("**Expected Regulatory Signs**")
        if seg.expected_regulatory_signs:
            for s in seg.expected_regulatory_signs:
                st.markdown(f"- {humanize_label(s)}")
        else:
            st.caption("None listed")
    with t_col:
        st.markdown("**Expected Temporary Signs**")
        if seg.expected_temporary_signs:
            for s in seg.expected_temporary_signs:
                st.markdown(f"- {humanize_label(s)}")
        else:
            st.caption("None listed")

    with st.expander("Technical Record (Debug View)", expanded=False):
        st.json(seg.to_dict())


def render_missing_sign_page(app_settings: AppSettings) -> None:
    """Render Module 6 road-context missing-sign inventory & verification page."""
    import json
    from datetime import date, datetime
    from pathlib import Path
    from modules.missing_sign.schemas import humanize_label, humanize_observed_status
    from modules.reporting import InspectionDatabase, StoredInspectionRecord, save_inspection_record
    from modules.reporting.verification import (
        apply_no_correction,
        apply_yes_confirmation,
        get_verification_state,
        verification_status_message,
    )

    st.subheader("Missing Sign Assessment")
    st.caption(
        "Compare expected road-segment traffic signs against multi-frame video detections "
        "using coverage, confidence, and inventory-verification safeguards. "
        "A single missed frame never marks a sign as missing."
    )

    rules = load_missing_sign_rules(app_settings=app_settings)
    demo_scenarios = _load_missing_sign_demo_gt(app_settings)
    demo_inv_path = app_settings.project_root / "data" / "sample" / "missing_sign" / "missing_sign_demo_inventory.json"

    tab_demo, tab_custom = st.tabs([
        "Built-In Demo Scenarios (with Ground Truth)",
        "Select / Upload Inventory & Road Video",
    ])

    selected_seg = None
    active_demo_sc = None
    extra_hazards: List[str] = []
    inspector_name = ""
    context_notes = ""

    with tab_demo:
        if not demo_scenarios or not demo_inv_path.is_file():
            st.info(
                "Demo scenarios not found under `data/sample/missing_sign/`. "
                "Generate them via `python scripts/generate_missing_sign_samples.py`."
            )
        else:
            st.caption(
                "Select one of the 4 synthetic Indian highway scenarios. Runs **actual YOLO "
                "model inference** across extracted frames; demo ground truth is displayed "
                "separately as a validation reference and **never** fed into predictions."
            )
            sc_idx = st.selectbox(
                "Select Missing-Sign Demo Scenario",
                options=list(range(len(demo_scenarios))),
                format_func=lambda i: str(demo_scenarios[i].get("display_label", demo_scenarios[i].get("scenario_id"))),
                key="ms_demo_select",
            )
            active_demo_sc = demo_scenarios[sc_idx]
            try:
                demo_segs = load_inventory(demo_inv_path)
                selected_seg = next(
                    (s for s in demo_segs if s.segment_id == active_demo_sc.get("segment_id")),
                    demo_segs[0],
                )
            except Exception as exc:
                st.error(f"Failed to load demo inventory: {exc}")

            if selected_seg is not None:
                _render_segment_details_card(selected_seg)

            demo_vp = app_settings.project_root / str(active_demo_sc.get("video_path", ""))
            if demo_vp.is_file():
                st.video(demo_vp.read_bytes())
                cov_info = active_demo_sc.get("coverage_info", {}) or {}
                st.caption(
                    f"File: `{demo_vp.name}` · Duration: {cov_info.get('duration_seconds', '—')} s · "
                    f"Frames: {cov_info.get('total_frames', '—')} · "
                    f"SYNTHETIC DEMONSTRATION DATA"
                )
            else:
                st.error(f"Demo video missing: `{demo_vp}`")

            if selected_seg is not None and demo_vp.is_file():
                if st.button("Run Demo Scenario Assessment (Real Model Inference)", type="primary", key="ms_run_demo"):
                    weights = app_settings.default_model_weights_path
                    prog = st.progress(0.0, text="Extracting frames and running detector...")
                    try:
                        vid_res = process_road_video(
                            video_path=demo_vp,
                            sampling_config=FrameSamplingConfig(
                                sampling_mode="interval",
                                frame_interval=18,
                                max_frames=10,
                                resize_max_width=int(app_settings.default_video_resize_width),
                                save_raw_frames=True,
                                save_annotated_frames=True,
                            ),
                            weights_path=weights,
                            confidence_threshold=0.25,
                            enable_tracking=True,
                            progress_callback=lambda pct, txt: prog.progress(max(0.0, min(1.0, pct)), text=txt),
                            app_settings=app_settings,
                        )
                        prog.progress(1.0, text="Frame analysis complete.")
                        st.session_state["last_video_inspection"] = vid_res
                        observations, coverage = extract_observations_from_video_result(vid_res)
                        # Enforce honest insufficient-footage flag from video duration
                        dur = float(vid_res.video_metadata.duration_seconds or 0.0)
                        if dur < 2.5 or vid_res.frames_extracted < rules.min_frames_for_coverage:
                            coverage = CoverageSummary(
                                total_frames_sampled=coverage.total_frames_sampled,
                                good_quality_frames=coverage.good_quality_frames,
                                poor_visibility_frames=coverage.poor_visibility_frames,
                                video_coverage_complete=False,
                                detector_available=coverage.detector_available,
                                video_duration_sec=dur,
                                notes="Short video clip provides insufficient road-segment coverage.",
                            )
                        insp_id = f"{vid_res.inspection_id}_ms"
                        out_dir = app_settings.missing_sign_outputs_dir / insp_id
                        report = assess_missing_signs(
                            segment=selected_seg,
                            observations=observations,
                            coverage=coverage,
                            inspection_id=insp_id,
                            rules=rules,
                            output_dir=out_dir,
                            app_settings=app_settings,
                        )
                        st.session_state["last_missing_sign_report"] = report
                        st.session_state["last_missing_sign_history_path"] = str(out_dir / "verification_history.jsonl")
                        st.session_state["last_missing_sign_demo_gt"] = active_demo_sc
                    except Exception as exc:
                        prog.empty()
                        st.error(f"Demo assessment failed: {exc}")

    with tab_custom:
        inv_files = list_inventory_files(app_settings)
        up_inv = st.file_uploader(
            "Upload custom road inventory file (CSV or JSON — optional)",
            type=["csv", "json"],
            key="ms_upload_inv",
        )
        cust_seg = None
        if up_inv is not None:
            try:
                tmp_inv = app_settings.missing_sign_outputs_dir / "_uploaded_inv" / Path(up_inv.name).name
                tmp_inv.parent.mkdir(parents=True, exist_ok=True)
                tmp_inv.write_bytes(up_inv.getvalue())
                segments = load_inventory(tmp_inv)
                if segments:
                    cust_seg = st.selectbox(
                        "Select Road Segment",
                        options=segments,
                        format_func=lambda s: f"{s.segment_id} — {s.road_name}{' [DEMO DATA]' if s.is_sample_data else ''}",
                        key="ms_up_segment",
                    )
            except Exception as exc:
                st.error(f"Failed to load uploaded inventory: {exc}")
        elif inv_files:
            selected_inv = st.selectbox(
                "Select Road Inventory File",
                options=inv_files,
                format_func=lambda p: p.name,
                key="ms_inv_file",
            )
            try:
                segments = load_inventory(selected_inv)
                if segments:
                    cust_seg = st.selectbox(
                        "Select Road Segment",
                        options=segments,
                        format_func=lambda s: f"{s.segment_id} — {s.road_name}{' [DEMO DATA]' if s.is_sample_data else ''}",
                        key="ms_segment",
                    )
            except Exception as exc:
                st.error(f"Failed to load inventory '{selected_inv.name}': {exc}")
        else:
            st.warning("No road inventory files (CSV or JSON) found. Upload one above.")

        if cust_seg is not None:
            _render_segment_details_card(cust_seg)
            hazard_options = sorted(rules.context_rules.keys())
            c_h1, c_h2 = st.columns(2)
            extra_hazards = c_h1.multiselect(
                "Inspector-Recorded Hazards (Optional Advisory)",
                options=hazard_options,
                format_func=humanize_label,
                key="ms_extra_hazards",
            )
            inspector_name = c_h2.text_input("Inspector Name", value="", key="ms_inspector_name")
            context_notes = st.text_area("Context Notes", value="", key="ms_context_notes")

            with st.expander("Upload / Select Road Video for Multi-Frame Coverage Evidence", expanded=True):
                _render_direct_video_input(
                    app_settings=app_settings,
                    key_prefix="ms",
                    allowed_categories=["Missing Sign Assessment", "Complete Road Inspection"],
                    button_label="Process Video for Coverage Evidence",
                )

            last_vid = st.session_state.get("last_video_inspection")
            if last_vid is not None:
                st.info(
                    f"Linked to latest video inspection `{last_vid.inspection_id}` "
                    f"({last_vid.frames_extracted} extracted frames, "
                    f"detector available: `{last_vid.model_available}`)."
                )
            else:
                st.caption(
                    "No video loaded yet. Running comparison with 0 observations will honestly "
                    "classify expected signs as **UNCERTAIN – INSUFFICIENT FOOTAGE**."
                )

            if st.button("Run Missing Sign Comparison", type="primary", key="ms_run_custom"):
                insp_ctx = InspectorContext(
                    recorded_hazards=tuple(extra_hazards),
                    inspector_name=inspector_name,
                    notes=context_notes,
                )
                if last_vid is not None:
                    obs_tracks: set[str] = set()
                    obs_rep = st.session_state.get("last_obstruction_report")
                    if obs_rep:
                        for t in obs_rep.get("temporal_summaries", []):
                            if t.temporal_status in ("persistent_obstruction", "temporary_obstruction"):
                                obs_tracks.add(t.track_id)
                    observations, coverage = extract_observations_from_video_result(
                        last_vid, obstructed_track_ids=obs_tracks
                    )
                    insp_id = f"{last_vid.inspection_id}_ms"
                else:
                    observations = []
                    coverage = CoverageSummary(
                        total_frames_sampled=0,
                        good_quality_frames=0,
                        poor_visibility_frames=0,
                        video_coverage_complete=False,
                        detector_available=False,
                        notes="No video inspection loaded.",
                    )
                    insp_id = f"ms_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

                out_dir = app_settings.missing_sign_outputs_dir / insp_id
                report = assess_missing_signs(
                    segment=cust_seg,
                    observations=observations,
                    coverage=coverage,
                    inspection_id=insp_id,
                    inspector_context=insp_ctx,
                    rules=rules,
                    output_dir=out_dir,
                    app_settings=app_settings,
                )
                st.session_state["last_missing_sign_report"] = report
                st.session_state["last_missing_sign_history_path"] = str(out_dir / "verification_history.jsonl")
                st.session_state.pop("last_missing_sign_demo_gt", None)

    # ------------------------------------------------------------------
    # Clean Result Dashboard + Inspector YES/NO Verification
    # ------------------------------------------------------------------
    ms_report = st.session_state.get("last_missing_sign_report")
    if ms_report is not None:
        st.divider()
        st.markdown("### Missing Sign Assessment Results")
        inv_ver_label = (
            "DEMO DATA (Unverified)"
            if ms_report.inventory_freshness_status == "sample_data"
            else ms_report.inventory_freshness_status.replace("_", " ").title()
        )
        cov_label = "Adequate" if (
            ms_report.coverage.video_coverage_complete
            and ms_report.coverage.total_frames_sampled >= rules.min_frames_for_coverage
        ) else "Insufficient Footage"

        display_counts: Dict[str, int] = {}
        for f in ms_report.findings:
            ds = f.display_status()
            display_counts[ds] = display_counts.get(ds, 0) + 1

        k1, k2, k3, k4, k5, k6 = st.columns(6)
        k1.metric("Expected", str(len(ms_report.findings)))
        k2.metric("Observed", str(display_counts.get("OBSERVED", 0)))
        k3.metric("Partially Obs.", str(display_counts.get("PARTIALLY OBSERVED", 0)))
        k4.metric("Pot. Missing", str(display_counts.get("POTENTIALLY MISSING", 0)))
        k5.metric("Uncertain / Verif.", str(
            display_counts.get("UNCERTAIN – INSUFFICIENT FOOTAGE", 0)
            + display_counts.get("NEEDS INSPECTOR VERIFICATION", 0)
            + display_counts.get("INVENTORY NOT VERIFIED", 0)
        ))
        k6.metric("Coverage", cov_label)

        st.caption(f"**Road Segment:** {ms_report.segment.road_name} (`{ms_report.segment.segment_id}`)  ·  **Inventory Status:** {inv_ver_label}")

        for w in ms_report.warnings:
            st.warning(w)

        # Readable summary table (NO raw internal identifiers)
        table_rows = []
        for f in ms_report.findings:
            ev_txt = (
                f"Frame(s): {', '.join(str(x) for x in f.evidence_frame_refs[:4])}"
                + (f" (max conf {f.max_detection_confidence*100:.0f}%)" if f.max_detection_confidence is not None else "")
                if f.evidence_frame_refs
                else "No matching frame detections"
            )
            table_rows.append({
                "Expected Sign": f"{humanize_label(f.expected_sign)} ({f.expected_sign_type.title()})",
                "Detection Status": f.display_status(),
                "Evidence": ev_txt,
                "Inspector Status": f.verification_status.replace("_", " ").title(),
            })
        st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)

        # Optional Demo Ground Truth comparison kept strictly separate from model predictions
        demo_gt = st.session_state.get("last_missing_sign_demo_gt")
        if demo_gt and demo_gt.get("segment_id") == ms_report.segment.segment_id:
            with st.expander("Demo Validation Reference (Synthetic Ground Truth — NOT Model Prediction)"):
                st.write(f"**Signs Visually Included in Video:** {', '.join(humanize_label(s) for s in demo_gt.get('signs_included_in_video', [])) or 'None'}")
                st.write(f"**Expected Demonstration Outcome:** {demo_gt.get('expected_demo_outcome', '')}")
                st.caption("Model predictions above are generated solely by YOLO inference on extracted frames.")

        # Per-sign evidence viewer
        last_vid_ref = st.session_state.get("last_video_inspection")
        with st.expander("Inspect Per-Sign Evidence & Explanations", expanded=False):
            for f in ms_report.findings:
                st.markdown(f"**{humanize_label(f.expected_sign)}** — {f.display_status()}")
                st.write(f.reason)
                if last_vid_ref is not None and f.evidence_frame_refs:
                    first_fi = f.evidence_frame_refs[0]
                    matched_fr = next((fr for fr in last_vid_ref.frames if fr.frame_info.frame_index == first_fi), None)
                    if matched_fr is not None:
                        img_p = matched_fr.annotated_frame_path or matched_fr.raw_frame_path
                        if img_p and Path(img_p).is_file():
                            st.image(str(img_p), caption=f"Evidence Frame #{first_fi} (t={matched_fr.frame_info.timestamp_sec:.2f} s)", width=460)
                st.divider()

        # Inspector YES / NO Verification
        st.divider()
        st.markdown("#### Inspector Verification")
        st.markdown("**Do you agree with the Missing Sign Assessment findings?**")
        hist_path = Path(st.session_state.get("last_missing_sign_history_path") or (app_settings.missing_sign_outputs_dir / ms_report.inspection_id / "verification_history.jsonl"))
        agree_choice = st.radio(
            "Missing Sign Verification Choice",
            options=[
                "YES – Assessment findings are correct.",
                "NO – Corrections or additional information are required.",
            ],
            key=f"ms_agree_{ms_report.inspection_id}",
            label_visibility="collapsed",
        )
        v_insp_name = st.text_input("Inspector Name", value=inspector_name, key=f"ms_v_name_{ms_report.inspection_id}")

        if agree_choice.startswith("YES"):
            v_yes_note = st.text_input("Optional confirmation comment", value="", key=f"ms_v_yes_note_{ms_report.inspection_id}")
            if st.button("Confirm & Save Assessment", type="primary", key=f"ms_yes_btn_{ms_report.inspection_id}"):
                for f in ms_report.findings:
                    record_verification_decision(
                        report=ms_report,
                        finding_id=f.finding_id,
                        new_status="confirmed_deficiency" if f.observed_status == "potentially_missing" else "marked_uncertain" if "uncertain" in f.observed_status else "pending",
                        inspector_name=v_insp_name or "Unspecified Inspector",
                        comment=v_yes_note or "YES – Assessment findings are correct.",
                        history_path=hist_path,
                    )
                ms_report.export_json(hist_path.parent / "missing_sign_report.json")
                st.session_state["ms_final_ver_status"] = "Confirmed by Inspector"
                st.success("Assessment marked as **Confirmed by Inspector**. Original AI results preserved.")
        elif ms_report.findings:
            chosen_finding = st.selectbox(
                "Select Expected Sign to Correct",
                options=ms_report.findings,
                format_func=lambda f: f"{humanize_label(f.expected_sign)} ({f.display_status()})",
                key=f"ms_verify_finding_{ms_report.inspection_id}",
            )
            corr_action = st.selectbox(
                "Correction Action",
                options=[
                    "Mark as present (false alert)",
                    "Mark as potentially missing",
                    "Report an obstructed sign",
                    "Report an incorrect inventory entry",
                    "Add an additional sign not in inventory",
                ],
                key=f"ms_corr_action_{ms_report.inspection_id}",
            )
            v_comment = st.text_area("Description / Correction Reason", value="", key=f"ms_v_comment_{ms_report.inspection_id}")
            status_map = {
                "Mark as present (false alert)": "rejected_false_alert",
                "Mark as potentially missing": "confirmed_deficiency",
                "Report an obstructed sign": "marked_uncertain",
                "Report an incorrect inventory entry": "rejected_false_alert",
                "Add an additional sign not in inventory": "reinspection_requested",
            }
            if st.button("Save Correction & Mark Corrected", type="primary", key=f"ms_no_btn_{ms_report.inspection_id}"):
                entry = record_verification_decision(
                    report=ms_report,
                    finding_id=chosen_finding.finding_id,
                    new_status=status_map[corr_action],
                    inspector_name=v_insp_name or "Unspecified Inspector",
                    comment=f"{corr_action}: {v_comment}".strip(": "),
                    history_path=hist_path,
                )
                ms_report.export_json(hist_path.parent / "missing_sign_report.json")
                st.session_state["ms_final_ver_status"] = "Corrected by Inspector"
                st.success(f"Saved correction `{entry.entry_id}` — marked **Corrected by Inspector**. Original AI result preserved.")

        cur_ver_banner = st.session_state.get("ms_final_ver_status", "Pending Inspector Review")
        st.caption(f"**Verification Status:** {cur_ver_banner}")

        history = load_verification_history(hist_path)
        if history:
            with st.expander(f"Verification Audit History ({len(history)} entries)", expanded=False):
                st.dataframe(pd.DataFrame([h.to_dict() for h in history]), width="stretch", hide_index=True)

        # Save into main inspection archive (SQLite v2 + JSON) for Reports/History/PDF/CSV
        sv_c1, sv_c2 = st.columns(2)
        if sv_c1.button("Archive to Inspection Reports & History", width="stretch", key=f"ms_archive_{ms_report.inspection_id}"):
            rec = StoredInspectionRecord(
                inspection_id=ms_report.inspection_id,
                road_name=ms_report.segment.road_name,
                segment_id=ms_report.segment.segment_id,
                location=ms_report.segment.road_category,
                inspection_date=date.today().isoformat(),
                inspector_name=v_insp_name or "Unspecified Inspector",
                input_type="video",
                potential_deficiencies=display_counts.get("POTENTIALLY MISSING", 0),
                pending_verifications=0 if cur_ver_banner == "Confirmed by Inspector" else len(ms_report.findings),
                deficiency_category_counts={"missing_sign": display_counts.get("POTENTIALLY MISSING", 0)} if display_counts.get("POTENTIALLY MISSING", 0) else {},
                module_outputs={"missing_sign": ms_report.to_dict(), "is_simulated": ms_report.segment.is_sample_data},
            )
            if cur_ver_banner == "Confirmed by Inspector":
                apply_yes_confirmation(rec, inspector_name=v_insp_name or "Unspecified Inspector")
            elif cur_ver_banner == "Corrected by Inspector":
                apply_no_correction(rec, inspector_name=v_insp_name or "Unspecified Inspector", status_override="Corrected by Inspector")
            save_inspection_record(rec, app_settings.inspections_store_dir, allow_overwrite=True)
            InspectionDatabase(app_settings.sqlite_db_path).insert_inspection(rec, allow_overwrite=True)
            st.success(f"Archived `{rec.inspection_id}` into Inspection Reports, History, and PDF exports.")

        sv_c2.download_button(
            "Download Missing-Sign Report (JSON)",
            data=json.dumps(ms_report.to_dict(), indent=2),
            file_name=f"{ms_report.inspection_id}_missing_signs.json",
            mime="application/json",
            width="stretch",
        )


def _load_warning_distance_gt(app_settings: AppSettings) -> List[Dict[str, object]]:
    """Load synthetic warning-distance scenario metadata from JSON if present."""
    import json

    gt_path = app_settings.project_root / "data" / "sample" / "warning_distance" / "warning_distance_ground_truth.json"
    if not gt_path.is_file():
        return []
    try:
        payload = json.loads(gt_path.read_text(encoding="utf-8"))
        items = payload.get("scenarios", [])
        return items if isinstance(items, list) else []
    except Exception:
        return []


def _extract_evidence_frame_rgb(video_path: Path, timestamp_s: float) -> Optional[Tuple[object, float]]:
    """Extract one RGB evidence frame from a video near `timestamp_s`."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        target_idx = int(round(max(0.0, timestamp_s) * fps))
        if total > 0:
            target_idx = max(0, min(total - 1, target_idx))
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
        ok, bgr = cap.read()
        if not ok or bgr is None:
            return None
        actual_ts = round(target_idx / max(fps, 1e-6), 2)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), actual_ts
    finally:
        cap.release()


def _format_distance_verdict(res: object) -> Tuple[str, str]:
    """Map DistanceAssessmentResult to clear PASS / FAIL / NEEDS VERIFICATION label."""
    adequacy = str(getattr(res, "adequacy_assessment", ""))
    ref_entry = getattr(res, "reference_entry", None)
    is_demo = ref_entry is not None and not bool(getattr(ref_entry, "is_verified_standard", False))
    tag = "DEMO ASSESSMENT" if is_demo else "ASSESSMENT"
    if adequacy == "Adequate under configured reference":
        return "PASS", tag
    if adequacy == "Potentially inadequate":
        return "FAIL", tag
    return "NEEDS VERIFICATION", tag


def _render_distance_result_panel(
    res: object,
    sign_label: str,
    hazard_label: str,
    source_label: str,
    is_simulated: bool,
    evidence_frame: Optional[object] = None,
    evidence_timestamp_s: Optional[float] = None,
) -> None:
    """Render a consistent PASS / FAIL / NEEDS VERIFICATION result panel."""
    import json

    verdict, tag = _format_distance_verdict(res)
    if verdict == "PASS":
        st.success(f"**{verdict}** — {tag}: Advance distance meets the configured threshold.")
    elif verdict == "FAIL":
        st.error(f"**{verdict}** — {tag}: Advance distance falls below the configured threshold.")
    else:
        st.warning(f"**{verdict}** — Reliable distance measurement or verified threshold is unavailable.")

    if is_simulated:
        st.info(
            "**SIMULATED RESULT (SYNTHETIC DEMONSTRATION DATA):** Derived from stored "
            "simulation ground-truth road positions — NOT real-world road-survey evidence."
        )

    dist_val = res.measurement.distance_value
    unc_val = res.measurement.uncertainty_value
    dist_str = f"{dist_val:.2f} {res.measurement.units}" if dist_val is not None else "Unavailable"
    unc_str = f"± {unc_val:.2f} {res.measurement.units}" if unc_val is not None else "N/A"

    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Result", verdict)
    p2.metric("Advance Distance", dist_str)
    p3.metric("Uncertainty", unc_str)
    p4.metric("Measurement Source", source_label)

    detail_rows = [
        ("Detected / Evaluated Warning Sign", sign_label),
        ("Identified Hazard", hazard_label),
        ("Sign-to-Hazard Advance Distance", dist_str),
        ("Measurement Source", source_label),
        ("Reference Threshold Used", str(res.reference_requirement)),
        ("Assessment Result", f"{verdict} ({tag})"),
    ]
    if evidence_timestamp_s is not None:
        detail_rows.append(("Video Evidence Timestamp", f"{evidence_timestamp_s:.2f} s"))
    st.dataframe(
        pd.DataFrame([{"Field": k, "Value": v} for k, v in detail_rows]),
        width="stretch",
        hide_index=True,
    )

    st.info(res.explanation)

    c_ev, c_sch = st.columns(2)
    with c_ev:
        if evidence_frame is not None:
            cap_ts = f" at t = {evidence_timestamp_s:.2f} s" if evidence_timestamp_s is not None else ""
            st.image(
                evidence_frame,
                caption=f"Evidence Frame{cap_ts} ({'Synthetic Demo' if is_simulated else 'Uploaded Media'})",
                width="stretch",
            )
        else:
            st.caption("No video/image evidence frame attached for this manual coordinate check.")
    with c_sch:
        schematic = render_distance_schematic(res)
        st.image(schematic, caption="Top-Down Sign-to-Hazard Schematic", width="stretch")

    st.download_button(
        "Download Distance Assessment (JSON)",
        data=json.dumps({**res.to_dict(), "verdict": verdict, "assessment_tag": tag, "is_simulated": is_simulated}, indent=2),
        file_name="warning_distance_assessment.json",
        mime="application/json",
        key=f"dist_dl_{id(res)}",
    )


def render_distance_page(app_settings: AppSettings) -> None:
    """Render Module 7 warning-distance and sign-placement workbench."""
    from pathlib import Path

    st.subheader("Warning Distance Assessment")
    st.caption(
        "Upload a road image/video or select a sample video with ground-truth metadata to evaluate "
        "sign-to-hazard advance distance. Pixel distances are never converted directly into metres."
    )
    st.warning(
        "**Reference Standard Notice:** Default warning-distance thresholds are "
        "illustrative placeholders—not official Indian road-authority standards. "
        "Outcomes against illustrative thresholds are labelled **DEMO ASSESSMENT**."
    )

    refs = load_distance_references(app_settings=app_settings)
    gt_scenarios = _load_warning_distance_gt(app_settings)

    tab_sample, tab_upload, tab_manual = st.tabs([
        "Sample Video (with Ground Truth)",
        "Upload Road Image / Video",
        "Advanced / Manual Coordinates & GPS Input",
    ])

    with tab_sample:
        if not gt_scenarios:
            st.info(
                "No ground-truth sample scenarios found under `data/sample/warning_distance/`. "
                "Generate them via `python scripts/generate_warning_distance_samples.py`."
            )
        else:
            st.caption(
                "All sample clips below are **SYNTHETIC DEMONSTRATION DATA** connected to "
                "`data/sample/warning_distance/warning_distance_ground_truth.json`. Distance is "
                "calculated dynamically from the scenario's stored sign & hazard positions using "
                "the exact `evaluate_warning_adequacy()` engine — never hardcoded from scenario names."
            )
            labels = [str(s.get("display_label", s.get("scenario_id"))) for s in gt_scenarios]
            chosen_idx = st.selectbox(
                "Select Warning-Distance Sample Scenario",
                options=list(range(len(gt_scenarios))),
                format_func=lambda i: labels[i],
                key="dist_sample_select",
            )
            sc = gt_scenarios[chosen_idx]
            vid_path = app_settings.project_root / str(sc.get("video_path", ""))
            if vid_path.is_file():
                st.video(vid_path.read_bytes())
                st.caption(
                    f"File: `{vid_path.name}` · Resolution: {sc.get('resolution', '1280x720')} · "
                    f"Duration: {sc.get('duration_seconds', 6.0)} s · {sc.get('notes', '')}"
                )
            else:
                st.error(f"Sample video missing on disk: `{vid_path}`")

            if st.button("Run Warning Distance Assessment", type="primary", key="dist_run_sample"):
                s_pos = sc.get("sign_position_m")
                h_pos = sc.get("hazard_position_m")
                h_type = str(sc.get("hazard_type", "sharp_curve"))
                s_type = str(sc.get("sign_type", h_type))
                r_type = str(sc.get("road_type", "national_highway"))
                spd = float(sc.get("speed_kmh", 80))

                sign_obj = SignObservationInput(
                    sign_id=f"{sc.get('scenario_id', 'SIM')}_SIGN",
                    sign_code=s_type,
                    sign_name=s_type.replace("_", " ").title(),
                    segment_id=str(sc.get("scenario_id", "SEG_DEMO")),
                    position_3d=Point3D(float(s_pos), 0.0, 0.0) if s_pos is not None else None,
                )
                hazard_obj = HazardRecord(
                    hazard_id=f"{sc.get('scenario_id', 'SIM')}_HAZ",
                    hazard_type=h_type,
                    segment_id=str(sc.get("scenario_id", "SEG_DEMO")),
                    position_3d=Point3D(float(h_pos), 0.0, 0.0) if h_pos is not None else None,
                )
                res = evaluate_warning_adequacy(
                    sign=sign_obj,
                    hazards=[hazard_obj] if (h_pos is not None) else [],
                    road_type=r_type,
                    inspection_id=str(sc.get("scenario_id", "sim_demo")),
                    speed_kmh=spd,
                    references=refs,
                    allow_unverified_demo_reference=True,
                    evidence_refs=[str(vid_path.name)],
                    app_settings=app_settings,
                )
                key_ts_list = sc.get("key_frame_timestamps_s") or [2.0]
                ev_info = _extract_evidence_frame_rgb(vid_path, float(key_ts_list[0])) if vid_path.is_file() else None
                ev_img, ev_ts = ev_info if ev_info is not None else (None, None)
                src_txt = (
                    "SIMULATED RESULT — Simulation Ground Truth"
                    if (s_pos is not None and h_pos is not None)
                    else "Unavailable (Insufficient Evidence)"
                )
                _render_distance_result_panel(
                    res=res,
                    sign_label=s_type.replace("_", " ").title() if s_pos is not None else "Not reliably identified",
                    hazard_label=h_type.replace("_", " ").title() if h_pos is not None else "Not reliably identified",
                    source_label=src_txt,
                    is_simulated=True,
                    evidence_frame=ev_img,
                    evidence_timestamp_s=ev_ts,
                )

    with tab_upload:
        st.caption(
            "Upload a road image or MP4/AVI/MOV video. RoadSafe AI analyses available signs and "
            "checks whether calibrated geometry or GPS metadata is supplied. **Without valid metric "
            "calibration, GPS, or simulation ground truth, the result is honestly NEEDS VERIFICATION.**"
        )
        uploaded_media = st.file_uploader(
            "Upload road image or video",
            type=["jpg", "jpeg", "png", "webp", "mp4", "avi", "mov", "mkv"],
            key="dist_upload_media",
        )
        u_c1, u_c2 = st.columns(2)
        up_hazard = u_c1.selectbox(
            "Expected / Observed Hazard Type",
            options=["sharp_curve", "narrow_bridge", "steep_descent", "pedestrian_crossing", "road_narrows"],
            key="dist_up_hazard",
        )
        up_road = u_c2.selectbox(
            "Road Type",
            options=["national_highway", "state_highway", "urban_arterial", "rural_road"],
            key="dist_up_road",
        )
        if uploaded_media is not None:
            raw_bytes = uploaded_media.getvalue()
            ext = Path(uploaded_media.name).suffix.lower()
            is_video = ext in {".mp4", ".avi", ".mov", ".mkv"}
            if is_video:
                st.video(raw_bytes)
            else:
                st.image(raw_bytes, caption=f"Uploaded: {uploaded_media.name}", width="stretch")

            if st.button("Analyse Uploaded Media for Warning Distance", type="primary", key="dist_run_upload"):
                ev_rgb = None
                ev_ts = None
                detected_sign_name = "Not detected / Requires verification"
                if is_video:
                    with temporary_video_file(raw_bytes, uploaded_media.name, app_settings) as tmp_vp:
                        ex = _extract_evidence_frame_rgb(tmp_vp, 1.5)
                        if ex is not None:
                            ev_rgb, ev_ts = ex
                else:
                    from io import BytesIO
                    from PIL import Image

                    ev_rgb = Image.open(BytesIO(raw_bytes)).convert("RGB")

                if ev_rgb is not None and Path(app_settings.default_model_weights_path).is_file():
                    try:
                        det = load_cached_detector(app_settings.default_model_weights_path, app_settings)
                        dr = det.detect_image(ev_rgb, image_id=uploaded_media.name, conf=0.25, multiscale=True, imgsz=None)
                        if dr.count > 0:
                            top = dr.detections[0]
                            detected_sign_name = f"{top.class_name} ({top.confidence*100:.0f}%)"
                            ev_rgb = draw_detections(ev_rgb, dr)
                    except Exception:
                        pass

                sign_u = SignObservationInput(
                    sign_id="UP_SIGN_01",
                    sign_code=up_hazard,
                    sign_name=detected_sign_name,
                    segment_id="UPLOADED_MEDIA",
                )
                haz_u = HazardRecord(
                    hazard_id="UP_HAZ_01",
                    hazard_type=up_hazard,
                    segment_id="UPLOADED_MEDIA",
                )
                res_u = evaluate_warning_adequacy(
                    sign=sign_u,
                    hazards=[haz_u],
                    road_type=up_road,
                    inspection_id=Path(uploaded_media.name).stem,
                    references=refs,
                    allow_unverified_demo_reference=False,
                    evidence_refs=[uploaded_media.name],
                    app_settings=app_settings,
                )
                _render_distance_result_panel(
                    res=res_u,
                    sign_label=detected_sign_name,
                    hazard_label=up_hazard.replace("_", " ").title(),
                    source_label="Unavailable (No calibration / GPS / GT)",
                    is_simulated=False,
                    evidence_frame=ev_rgb,
                    evidence_timestamp_s=ev_ts,
                )

    with tab_manual:
        st.caption(
            "Preserved engineering input mode for inspectors supplying exact simulation "
            "ground-truth coordinates or verified GPS coordinates."
        )
        method = st.radio(
            "Measurement Input Method",
            options=["Simulation Ground Truth (Exact Coordinates)", "GPS / Geodesic Coordinates"],
            horizontal=True,
            key="dist_method_radio",
        )

        c1, c2, c3 = st.columns(3)
        hazard_type = c1.selectbox(
            "Hazard Type",
            options=["sharp_curve", "narrow_bridge", "steep_descent", "pedestrian_crossing", "road_narrows"],
            key="dist_hazard_type",
        )
        road_type = c2.selectbox(
            "Road Type",
            options=["national_highway", "state_highway", "urban_arterial", "rural_road"],
            key="dist_road_type",
        )
        speed_kmh = float(c3.number_input("Design / Vehicle Speed (km/h)", 20, 140, 80, key="dist_speed"))

        if method.startswith("Simulation"):
            s1, s2, s3 = st.columns(3)
            sx = s1.number_input("Sign X (m)", value=0.0, key="dist_sx")
            sy = s2.number_input("Sign Y (m)", value=0.0, key="dist_sy")
            hx = s3.number_input("Hazard X (m)", value=110.0, key="dist_hx")
            hy = st.number_input("Hazard Y (m)", value=0.0, key="dist_hy")
            sign = SignObservationInput(
                sign_id="SIGN_01",
                sign_code=hazard_type,
                sign_name=hazard_type.replace("_", " ").title(),
                segment_id="SEG_DEMO",
                position_3d=Point3D(sx, sy, 0.0),
            )
            hazard = HazardRecord(
                hazard_id="HAZ_01",
                hazard_type=hazard_type,
                segment_id="SEG_DEMO",
                position_3d=Point3D(hx, hy, 0.0),
            )
            meas_override = None
            src_label = "SIMULATED RESULT — Manual Coordinates"
            sim_flag = True
        else:
            g1, g2, g3, g4 = st.columns(4)
            slat = g1.number_input("Sign Lat", value=19.07600, format="%.6f", key="dist_slat")
            slon = g2.number_input("Sign Lon", value=72.87770, format="%.6f", key="dist_slon")
            hlat = g3.number_input("Hazard Lat", value=19.07690, format="%.6f", key="dist_hlat")
            hlon = g4.number_input("Hazard Lon", value=72.87770, format="%.6f", key="dist_hlon")
            acc = st.number_input("Assumed GPS Accuracy (m)", value=4.0, min_value=0.0, key="dist_acc")
            sg = GeoPoint(slat, slon, accuracy_m=acc)
            hg = GeoPoint(hlat, hlon, accuracy_m=acc)
            sign = SignObservationInput(
                sign_id="SIGN_GPS_01",
                sign_code=hazard_type,
                sign_name=hazard_type.replace("_", " ").title(),
                segment_id="SEG_DEMO",
                geo_point=sg,
            )
            hazard = HazardRecord(
                hazard_id="HAZ_GPS_01",
                hazard_type=hazard_type,
                segment_id="SEG_DEMO",
                geo_point=hg,
            )
            meas_override = estimate_gps_distance(sg, hg)
            src_label = "GPS / Geodesic Coordinates (straight-line)"
            sim_flag = False

        allow_demo = st.checkbox(
            "Compare against unverified demo reference (clearly labelled as assumption)",
            value=False,
            key="dist_allow_demo",
        )

        if st.button("Evaluate Warning Distance", type="primary", key="dist_eval_manual"):
            res = evaluate_warning_adequacy(
                sign=sign,
                hazards=[hazard],
                road_type=road_type,
                speed_kmh=speed_kmh,
                measurement_override=meas_override,
                references=refs,
                allow_unverified_demo_reference=allow_demo,
                app_settings=app_settings,
            )
            _render_distance_result_panel(
                res=res,
                sign_label=hazard_type.replace("_", " ").title(),
                hazard_label=hazard_type.replace("_", " ").title(),
                source_label=src_label,
                is_simulated=sim_flag,
            )


def ensure_risk_session_state(app_settings: AppSettings) -> None:
    """Safely initialise all Risk Assessment session-state keys before page routing."""
    defaults = {
        "last_risk_report": None,
        "last_risk_audit_path": None,
        "last_risk_inspection_id": None,
        "risk_last_feedback_signature": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

    # If a report exists in memory without an audit path, derive it safely.
    current_rep = st.session_state.get("last_risk_report")
    current_audit = st.session_state.get("last_risk_audit_path")
    if current_rep is not None and not current_audit:
        insp_id = getattr(current_rep, "inspection_id", None)
        if insp_id:
            derived = app_settings.risk_outputs_dir / str(insp_id) / "risk_audit_history.jsonl"
            st.session_state["last_risk_audit_path"] = str(derived)
            st.session_state["last_risk_inspection_id"] = str(insp_id)


def _restore_latest_risk_report(app_settings: AppSettings) -> Optional[Tuple[object, object]]:
    """Restore the most recent persisted risk report from disk after restart/refresh."""
    import json
    from pathlib import Path
    from modules.risk_assessment.schemas import RiskAssessmentReport, RiskFinding

    risk_root = app_settings.risk_outputs_dir
    if not risk_root.is_dir():
        return None
    candidates = sorted(
        risk_root.glob("*/risk_assessment_report.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for rep_path in candidates:
        try:
            data = json.loads(rep_path.read_text(encoding="utf-8"))
            findings = []
            for f in (data.get("findings", []) or []):
                sev = f.get("severity_assessment", {}) if isinstance(f.get("severity_assessment"), dict) else {}
                findings.append(
                    RiskFinding(
                        finding_id=str(f["finding_id"]),
                        inspection_id=str(f.get("inspection_id", data.get("inspection_id", ""))),
                        segment_id=str(f.get("road_segment_id", f.get("segment_id", "UNSPECIFIED"))),
                        deficiency_category=str(f.get("deficiency_category", "uncertain_finding")),
                        source_module=str(f.get("source_module", "")),
                        severity_score=float(sev.get("score", f.get("severity_score", 0.0))),
                        severity_level=str(sev.get("level", f.get("severity_level", "Low"))),
                        confidence=float(f.get("confidence", 0.0)),
                        evidence_quality=str(f.get("evidence_quality", "limited")),
                        evidence_reliability=float(f.get("evidence_reliability", 0.0)),
                        evidence_refs=list(f.get("evidence_refs", []) or []),
                        priority_score=float(f.get("priority_score", 0.0)),
                        ai_priority=str(f.get("ai_priority", f.get("priority", "Insufficient evidence"))),
                        effective_priority=str(f.get("priority", f.get("effective_priority", "Insufficient evidence"))),
                        priority_explanation=str(f.get("priority_explanation", "")),
                        recommendation=str(f.get("recommendation", "")),
                        assumptions=list(f.get("assumptions", []) or []),
                        uncertainties=list(f.get("uncertainties", []) or []),
                        conflict_notes=list(f.get("conflict_notes", []) or []),
                        verification_status=str(f.get("verification_status", "pending")),
                        action_status=str(f.get("action_status", "pending")),
                        inspector_comments=list(f.get("inspector_comments", []) or []),
                        created_at=str(f.get("created_at", "")),
                        updated_at=str(f.get("last_updated_timestamp", f.get("updated_at", ""))),
                    )
                )
            report = RiskAssessmentReport(
                inspection_id=str(data.get("inspection_id", rep_path.parent.name)),
                framework_version=str(data.get("framework_version", "1.0")),
                findings=findings,
                warnings=list(data.get("warnings", []) or []),
                created_at=str(data.get("created_at", "")),
            )
            audit_path = rep_path.parent / "risk_audit_history.jsonl"
            return report, audit_path
        except Exception:
            continue
    return None


def render_risk_page(app_settings: AppSettings) -> None:
    """Render transparent inspection risk prioritisation & corrective-action page."""
    import json
    from datetime import datetime
    from pathlib import Path

    ensure_risk_session_state(app_settings)

    st.subheader("Risk Assessment")
    st.caption(
        "Combine inspection findings into transparent **inspection urgency** priorities "
        "(not crash probabilities). Original priority scores remain preserved even when "
        "inspectors record overrides or corrective actions."
    )

    framework = load_risk_framework(app_settings=app_settings)

    # Restore latest saved risk report safely after browser refresh / app restart
    if st.session_state.get("last_risk_report") is None:
        restored = _restore_latest_risk_report(app_settings)
        if restored is not None:
            rep_obj, aud_obj = restored
            st.session_state["last_risk_report"] = rep_obj
            st.session_state["last_risk_audit_path"] = str(aud_obj)
            st.session_state["last_risk_inspection_id"] = rep_obj.inspection_id

    if st.button("Aggregate Active Session Findings", type="primary"):
        candidates = []
        vis_rep = st.session_state.get("last_visibility_report")
        if vis_rep:
            for item in vis_rep.get("assessments", []):
                cand = from_visibility_assessment(item)
                if cand is not None:
                    candidates.append(cand)
        obs_rep = st.session_state.get("last_obstruction_report")
        if obs_rep:
            for item in obs_rep.get("assessments", []):
                cand = from_obstruction_assessment(item)
                if cand is not None:
                    candidates.append(cand)
        ms_rep = st.session_state.get("last_missing_sign_report")
        if ms_rep:
            for item in ms_rep.findings:
                cand = from_missing_sign_finding(item)
                if cand is not None:
                    candidates.append(cand)

        if not candidates:
            st.warning(
                "No active deficiency findings found in this session. Complete an "
                "inspection or analysis first—no synthetic findings are generated automatically."
            )
        else:
            insp_id = f"risk_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            out_dir = app_settings.risk_outputs_dir / insp_id
            report = assess_inspection_risks(
                candidates=candidates,
                inspection_id=insp_id,
                framework=framework,
                output_dir=out_dir,
                app_settings=app_settings,
            )
            st.session_state["last_risk_report"] = report
            st.session_state["last_risk_audit_path"] = str(out_dir / "risk_audit_history.jsonl")
            st.session_state["last_risk_inspection_id"] = insp_id

    risk_rep = st.session_state.get("last_risk_report")
    if risk_rep is None:
        st.info(
            "No risk assessment audit is available yet. Complete a risk assessment "
            "to review findings and record corrective actions."
        )
        with st.expander("View Active Risk Framework"):
            st.json(
                {
                    "framework_version": framework.framework_version,
                    "category_base_severity": framework.category_base_severity,
                    "min_evidence_reliability": framework.min_evidence_reliability,
                    "priority_thresholds": {
                        "critical": framework.threshold_critical,
                        "high": framework.threshold_high,
                        "medium": framework.threshold_medium,
                    },
                }
            )
        return

    p_counts = risk_rep.priority_counts()
    a_counts = risk_rep.action_counts()
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Critical", str(p_counts.get("Critical inspection priority", 0)))
    c2.metric("High", str(p_counts.get("High inspection priority", 0)))
    c3.metric("Medium", str(p_counts.get("Medium inspection priority", 0)))
    c4.metric("Pending Actions", str(a_counts.get("pending", 0)))
    c5.metric("Completed", str(a_counts.get("completed", 0)))

    for w in risk_rep.warnings:
        st.warning(w)

    # Charts
    ch1, ch2 = st.columns(2)
    with ch1:
        pdf = pd.DataFrame(
            [{"Priority": k, "Count": v} for k, v in p_counts.items() if v > 0]
        )
        if not pdf.empty:
            st.plotly_chart(px.bar(pdf, x="Priority", y="Count", text="Count"), width="stretch")
    with ch2:
        cdf = pd.DataFrame(
            [{"Category": k, "Count": v} for k, v in risk_rep.category_counts().items()]
        )
        if not cdf.empty:
            st.plotly_chart(px.bar(cdf, x="Category", y="Count", text="Count"), width="stretch")

    # Filtering controls
    f1, f2 = st.columns(2)
    sel_prios = f1.multiselect("Filter by Priority", options=PRIORITY_CATEGORIES, default=list(PRIORITY_CATEGORIES))
    all_cats = sorted(risk_rep.category_counts().keys())
    sel_cats = f2.multiselect("Filter by Deficiency Category", options=all_cats, default=all_cats)

    filtered = [
        f
        for f in risk_rep.findings
        if f.effective_priority in sel_prios and f.deficiency_category in sel_cats
    ]
    if filtered:
        st.dataframe(
            pd.DataFrame([f.to_flat_row() for f in filtered]),
            width="stretch",
            hide_index=True,
        )

    st.divider()
    st.markdown("#### Inspector Feedback & Corrective-Action Tracking")

    # Safe audit-path resolution (never raises KeyError or Path(None))
    raw_audit_path = st.session_state.get("last_risk_audit_path")
    if not raw_audit_path:
        insp_id = getattr(risk_rep, "inspection_id", None) or "default_risk_audit"
        audit_path = app_settings.risk_outputs_dir / str(insp_id) / "risk_audit_history.jsonl"
        st.session_state["last_risk_audit_path"] = str(audit_path)
    else:
        audit_path = Path(str(raw_audit_path))

    if not risk_rep.findings:
        st.info(
            "No risk assessment audit is available yet. Complete a risk assessment "
            "with one or more findings to review and record corrective actions."
        )
    else:
        chosen = st.selectbox(
            "Select Finding",
            options=risk_rep.findings,
            format_func=lambda f: f"{f.finding_id} — {f.deficiency_category} [{f.effective_priority}]",
            key="risk_select_finding",
        )
        det1, det2, det3, det4 = st.columns(4)
        det1.write(f"**Finding ID:** `{chosen.finding_id}`")
        det2.write(f"**Road Segment:** `{chosen.segment_id}`")
        det3.write(f"**Verification:** `{chosen.verification_status}`")
        det4.write(f"**Action Status:** `{chosen.action_status}`")

        st.info(chosen.priority_explanation)
        ev_text = ", ".join(chosen.evidence_refs) if chosen.evidence_refs else "None attached"
        st.caption(
            f"**Evidence:** {ev_text} | **Reinspection:** "
            f"{'Requested' if chosen.action_status == 'reinspection_requested' else 'Not requested'} | "
            f"**Last Updated:** {chosen.updated_at or '—'}"
        )
        st.caption(f"**Recommendation:** {chosen.recommendation}")
        if chosen.inspector_comments:
            with st.expander(f"Inspector Comments ({len(chosen.inspector_comments)})"):
                for cm in chosen.inspector_comments:
                    st.caption(f"• {cm}")

        fb1, fb2, fb3 = st.columns(3)
        action_type = fb1.selectbox(
            "Action Type",
            options=[
                "confirm",
                "reject",
                "mark_uncertain",
                "override_priority",
                "action_status",
                "reinspection",
                "comment",
            ],
            key="risk_action_type",
        )
        insp_name = fb2.text_input("Inspector Name", value="", key="risk_inspector")
        override_prio = (
            fb3.selectbox("New Priority", options=PRIORITY_CATEGORIES, key="risk_override_prio")
            if action_type == "override_priority"
            else None
        )
        new_act = (
            fb3.selectbox("Action Status", options=VALID_ACTION_STATUSES, key="risk_new_act")
            if action_type == "action_status"
            else None
        )
        note = st.text_input("Explanation / Comment", value="", key="risk_note")

        if st.button("Record Feedback", type="primary"):
            sig = (
                risk_rep.inspection_id,
                chosen.finding_id,
                action_type,
                insp_name.strip(),
                override_prio,
                new_act,
                note.strip(),
            )
            if st.session_state.get("risk_last_feedback_signature") == sig:
                st.info("This identical feedback entry was already recorded in this step.")
            else:
                try:
                    entry = apply_inspector_feedback(
                        report=risk_rep,
                        finding_id=chosen.finding_id,
                        inspector_name=insp_name,
                        action_type=action_type,
                        explanation=note,
                        override_priority=override_prio,
                        new_action_status=new_act,
                        audit_log_path=audit_path,
                    )
                    audit_path.parent.mkdir(parents=True, exist_ok=True)
                    risk_rep.export_json(audit_path.parent / "risk_assessment_report.json")
                    st.session_state["last_risk_audit_path"] = str(audit_path)
                    st.session_state["risk_last_feedback_signature"] = sig
                    st.success(
                        f"Logged `{entry.entry_id}` ({entry.action_type}). "
                        f"Original priority preserved as `{chosen.ai_priority}`."
                    )
                except Exception as exc:
                    st.error(str(exc))

    audit_entries = load_risk_audit_history(audit_path) if audit_path.is_file() else []
    if audit_entries:
        st.markdown("**Audit History**")
        st.dataframe(pd.DataFrame([e.to_dict() for e in audit_entries]), width="stretch", hide_index=True)
    else:
        st.caption("No inspector feedback entries recorded for this audit yet.")

    st.download_button(
        "Download Risk Assessment Report (JSON)",
        data=json.dumps(risk_rep.to_dict(), indent=2),
        file_name=f"{risk_rep.inspection_id}_risk.json",
        mime="application/json",
    )


def render_upload_page(app_settings: AppSettings) -> None:
    """Render image and video upload placeholders with live input validation."""
    st.subheader("Media Upload & Input Validation")
    st.warning(
        "**Placeholder Interface (Module 1):** Uploaded files are validated for "
        "format, size, and integrity only. **No AI sign detection or condition "
        "analysis is executed yet.**"
    )

    image_tab, video_tab = st.tabs(["Image Upload", "Video Upload"])

    with image_tab:
        st.markdown(
            f"Supported formats: `{', '.join(app_settings.supported_image_extensions)}` "
            f"| Max size: **{app_settings.max_image_size_mb:.0f} MB**"
        )
        uploaded_image = st.file_uploader(
            "Select a road image to validate",
            type=None,  # Accept all files so custom validator catches invalid extensions cleanly
            key="image_uploader",
            help="Any file extension can be dropped here to test RoadSafe AI's validation.",
        )

        if uploaded_image is not None:
            raw_bytes = uploaded_image.getvalue()
            result = validate_image_bytes(
                data=raw_bytes,
                filename=uploaded_image.name,
                app_settings=app_settings,
            )
            if result.is_valid:
                st.success(result.message)
                meta_col, preview_col = st.columns([1, 1.3])
                with meta_col:
                    st.markdown("**Validated Image Metadata**")
                    st.json(result.details)
                    st.info(
                        "Traffic-sign detection (Module 2) is not implemented yet. "
                        "No bounding boxes or safety scores have been generated."
                    )
                with preview_col:
                    st.image(
                        raw_bytes,
                        caption=f"Preview: {uploaded_image.name} (unprocessed)",
                        width="stretch",
                    )
            else:
                st.error(result.message)
        else:
            st.caption("No image selected yet. Upload an image to run validation checks.")

    with video_tab:
        st.markdown(
            f"Supported formats: `{', '.join(app_settings.supported_video_extensions)}` "
            f"| Max size: **{app_settings.max_video_size_mb:.0f} MB** "
            f"| Configured frame cap: **{app_settings.max_video_frames} frames** "
            f"(every **{app_settings.frame_sample_interval}th** frame)"
        )
        uploaded_video = st.file_uploader(
            "Select a road inspection video to validate",
            type=None,
            key="video_uploader",
            help="Any file extension can be dropped here to test RoadSafe AI's validation.",
        )

        if uploaded_video is not None:
            raw_bytes = uploaded_video.getvalue()
            with st.spinner("Validating video container and metadata..."):
                result = validate_video_bytes(
                    data=raw_bytes,
                    filename=uploaded_video.name,
                    app_settings=app_settings,
                )
            if result.is_valid:
                st.success(result.message)
                st.markdown("**Validated Video Metadata**")
                st.json(result.details)

                frame_count = result.details.get("frame_count", 0)
                if frame_count and frame_count > app_settings.max_video_frames:
                    st.warning(
                        f"This video contains {frame_count} frames, exceeding the "
                        f"default CPU processing cap of {app_settings.max_video_frames} "
                        "frames configured for future video processing."
                    )

                st.info(
                    "Video frame extraction and AI inspection (Modules 2–3) are "
                    "not implemented yet. No frames were analysed."
                )
            else:
                st.error(result.message)
        else:
            st.caption("No video selected yet. Upload a video to run validation checks.")


def render_module_roadmap_page(app_settings: AppSettings) -> None:
    """Render honest status cards for all modules and the IRC:67 sign schema."""
    st.subheader("System Modules & Implementation Status")
    st.caption(
        f"Current milestone: **{app_settings.current_module}**. "
        "Future modules are scaffolded as documented packages only."
    )

    modules = get_module_registry()
    for idx in range(0, len(modules), 3):
        cols = st.columns(3)
        for col, mod in zip(cols, modules[idx : idx + 3]):
            badge_class = (
                "rs-badge-ok" if mod.status == "Implemented" else "rs-badge-pending"
            )
            with col:
                st.markdown(
                    f"""
                    <div class="rs-module-card-dark">
                        <span class="{badge_class}">{mod.phase} &bull; {mod.status}</span>
                        <div class="rs-module-title">{mod.name}</div>
                        <p class="rs-module-desc">{mod.description}</p>
                        <div class="rs-meta"><code>{mod.package_path}</code></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.divider()
    st.subheader("Configured Indian Traffic-Sign Class Schema")
    st.caption(
        "Target inspection categories aligned with IRC:67 conventions. "
        "Model class indices will be mapped and evaluated in Module 2."
    )

    filter_options = ["All Categories"] + [cat.value for cat in SignCategory]
    selected_category = st.selectbox("Filter by IRC:67 category", filter_options)

    if selected_category == "All Categories":
        signs = list(get_all_sign_classes())
    else:
        category_enum = SignCategory(selected_category)
        signs = get_classes_by_category(category_enum)

    sign_rows = [
        {
            "ID": s.class_id,
            "Code": s.code,
            "Sign Name": s.name,
            "Category": s.category.value,
            "IRC Reference": s.irc_reference,
            "Priority": s.inspection_priority,
            "Description": s.description,
        }
        for s in signs
    ]
    st.dataframe(pd.DataFrame(sign_rows), width="stretch", hide_index=True)


def render_system_info_page(app_settings: AppSettings) -> None:
    """Render runtime diagnostics, directory checks, weights status, and config."""
    st.subheader("Settings & System Health")

    ram_gb = _get_system_ram_gb()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Python Version", platform.python_version())
    c2.metric("Operating System", f"{platform.system()} {platform.release()}")
    c3.metric("CPU Logical Cores", str(os.cpu_count() or "Unknown"))
    c4.metric("System RAM", f"{ram_gb:.1f} GB" if ram_gb is not None else "Unknown")

    st.caption(f"Python executable: `{sys.executable}`")

    st.divider()
    st.markdown("#### Storage Readiness")
    if st.button("Verify & Create Missing Directories"):
        dir_results = ensure_required_directories(app_settings)
        created_count = sum(1 for item in dir_results if item.status == "created")
        error_count = sum(1 for item in dir_results if item.status == "error")
        if error_count:
            st.error(f"Encountered {error_count} directory error(s).")
        elif created_count:
            st.success(f"Created {created_count} missing directory(ies).")
        else:
            st.success("All required directories already exist.")
    else:
        dir_results = check_required_directories(app_settings)

    dir_df = pd.DataFrame(
        [
            {
                "Directory": item.label,
                "Status": item.status.capitalize(),
                "Message": item.message,
                "Path": str(item.path),
            }
            for item in dir_results
        ]
    )
    st.dataframe(dir_df, width="stretch", hide_index=True)

    st.divider()
    st.markdown("#### Model Weights Status")
    weight_check = validate_model_weights(app_settings=app_settings)
    if weight_check.is_valid:
        st.success(weight_check.message)
    else:
        st.warning(weight_check.message)

    found_weights = list_model_weights(app_settings)
    if found_weights:
        weights_df = pd.DataFrame(
            [
                {
                    "Filename": path.name,
                    "Size (MB)": get_file_size_mb(path),
                    "Path": str(path),
                }
                for path in found_weights
            ]
        )
        st.dataframe(weights_df, width="stretch", hide_index=True)
    else:
        st.caption(
            f"No `.pt` or `.onnx` weight files currently found in `{app_settings.model_weights_dir}`."
        )

    st.divider()
    st.markdown("#### Core Python Dependencies")
    st.dataframe(
        pd.DataFrame(_get_installed_versions()),
        width="stretch",
        hide_index=True,
    )

    st.divider()
    with st.expander("View Active System Configuration"):
        st.json(app_settings.to_dict())
