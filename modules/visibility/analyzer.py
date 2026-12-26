"""Explainable OpenCV/NumPy traffic-sign quality, visibility & condition analysis.

All metrics computed here are deterministic image-processing measurements.
No single metric is treated as definitive proof of physical sign damage.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image

from config.settings import AppSettings, settings
from modules.detection.schemas import BoundingBox, DetectionResult
from modules.video_processing.schemas import format_timestamp
from modules.visibility.config_loader import load_visibility_thresholds
from modules.visibility.roi import extract_sign_roi, save_roi_crop
from modules.visibility.schemas import (
    EnvironmentalVisibilityMetrics,
    ImageQualityMetrics,
    InvalidROIError,
    SignConditionObservation,
    SignVisibilityAssessment,
    VisibilityThresholds,
)


def _estimate_noise_immerkaer(gray_f64: np.ndarray) -> float:
    """Fast Laplacian-based high-frequency noise proxy (Immerkaer 1996)."""
    h, w = gray_f64.shape[:2]
    if h < 4 or w < 4:
        return 0.0
    kernel = np.array(
        [[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]],
        dtype=np.float64,
    )
    filtered = cv2.filter2D(gray_f64, cv2.CV_64F, kernel, borderType=cv2.BORDER_REFLECT)
    inner = filtered[1:-1, 1:-1]
    denom = 6.0 * max(1, (w - 2) * (h - 2))
    sigma = math.sqrt(math.pi / 2.0) * float(np.sum(np.abs(inner))) / denom
    return max(0.0, sigma)


def measure_image_quality(
    tight_bgr: np.ndarray,
    analysis_bgr: np.ndarray,
    roi_width: int,
    roi_height: int,
    was_upscaled: bool,
    thresholds: VisibilityThresholds,
) -> ImageQualityMetrics:
    """Compute explainable brightness, contrast, blur, sharpness, noise & colour stats."""
    gray = cv2.cvtColor(analysis_bgr, cv2.COLOR_BGR2GRAY)
    gray_f64 = gray.astype(np.float64)

    mean_brightness = float(np.mean(gray_f64))
    rms_contrast = float(np.std(gray_f64))
    p5, p95 = np.percentile(gray_f64, [5, 95])
    percentile_contrast = float(p95 - p5)

    # Blur & edge sharpness indicators on normalised analysis crop.
    # Normalize Sobel(ksize=3) by 8.0 so gradient values represent per-pixel slope.
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    sobel_x = cv2.Sobel(gray_f64, cv2.CV_64F, 1, 0, ksize=3) / 8.0
    sobel_y = cv2.Sobel(gray_f64, cv2.CV_64F, 0, 1, ksize=3) / 8.0
    tenengrad = float(np.mean(sobel_x * sobel_x + sobel_y * sobel_y))
    edges = cv2.Canny(gray, 80, 180)
    edge_density = float(np.count_nonzero(edges)) / float(max(1, edges.size))

    noise_est = _estimate_noise_immerkaer(gray_f64)

    # Measure colour distribution on the ORIGINAL tight crop (avoid upscaling artifacts).
    tight_rgb = cv2.cvtColor(tight_bgr, cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(tight_bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1].astype(np.float64)
    mean_sat = float(np.mean(sat))
    vivid_ratio = float(np.mean(sat >= thresholds.vivid_saturation_cutoff))

    r_mean = float(np.mean(tight_rgb[:, :, 0]))
    g_mean = float(np.mean(tight_rgb[:, :, 1]))
    b_mean = float(np.mean(tight_rgb[:, :, 2]))

    pixel_area = int(roi_width * roi_height)
    is_low_res = (
        pixel_area < thresholds.low_resolution_area_px
        or min(roi_width, roi_height) < thresholds.min_valid_side_px
    )

    return ImageQualityMetrics(
        mean_brightness=mean_brightness,
        rms_contrast=rms_contrast,
        percentile_contrast=percentile_contrast,
        laplacian_variance=lap_var,
        tenengrad_sharpness=tenengrad,
        edge_density=edge_density,
        noise_estimate=noise_est,
        mean_saturation=mean_sat,
        vivid_pixel_ratio=vivid_ratio,
        rgb_means=(r_mean, g_mean, b_mean),
        roi_width=int(roi_width),
        roi_height=int(roi_height),
        pixel_area=pixel_area,
        is_low_resolution=is_low_res,
        was_upscaled_for_analysis=was_upscaled,
    )


def measure_environmental_visibility(
    tight_bgr: np.ndarray,
    context_bgr: np.ndarray,
    quality: ImageQualityMetrics,
    thresholds: VisibilityThresholds,
) -> EnvironmentalVisibilityMetrics:
    """Estimate low-light, glare, uneven illumination, backlighting & haze proxies."""
    gray_tight = cv2.cvtColor(tight_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    dark_ratio = float(np.mean(gray_tight < 35.0))
    # Count truly clipped highlight pixels (>= 250) so normal white sign faces aren't flagged as glare.
    overexp_ratio = float(np.mean(gray_tight >= 250.0))

    # 2x2 quadrant brightness variation inside sign region -> uneven illumination / shadow
    h, w = gray_tight.shape[:2]
    mh, mw = max(1, h // 2), max(1, w // 2)
    quads = [
        gray_tight[:mh, :mw],
        gray_tight[:mh, mw:],
        gray_tight[mh:, :mw],
        gray_tight[mh:, mw:],
    ]
    quad_means = [float(np.mean(q)) for q in quads if q.size > 0]
    quad_std = float(np.std(quad_means)) if len(quad_means) >= 2 else 0.0

    # Backlighting proxy: outer context border brightness minus inner sign brightness
    gray_ctx = cv2.cvtColor(context_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    if gray_ctx.size > gray_tight.size:
        ctx_mean = float(np.mean(gray_ctx))
        tight_mean = float(np.mean(gray_tight))
        border_pixels = gray_ctx.size - gray_tight.size
        border_mean = (
            (ctx_mean * gray_ctx.size - tight_mean * gray_tight.size) / float(border_pixels)
        )
        backlighting_delta = float(border_mean - tight_mean)
    else:
        backlighting_delta = 0.0

    # Lightweight atmospheric haze/fog proxy: elevated dark-channel floor + compressed contrast
    min_channel = np.min(tight_bgr, axis=2).astype(np.float64) / 255.0
    dark_channel_floor = float(np.percentile(min_channel, 20))
    contrast_norm = min(1.0, quality.rms_contrast / 70.0)
    haze_index = max(0.0, min(1.0, 0.55 * dark_channel_floor + 0.45 * (1.0 - contrast_norm)))

    low_light = (
        quality.mean_brightness < thresholds.min_mean_brightness
        or dark_ratio > thresholds.max_dark_pixel_ratio
    )
    glare = (
        quality.mean_brightness > thresholds.max_mean_brightness
        or overexp_ratio > thresholds.max_overexposed_pixel_ratio
    )
    uneven = quad_std > thresholds.max_illumination_quadrant_std
    backlit = (
        backlighting_delta > thresholds.min_backlighting_delta
        and quality.mean_brightness < 130.0
    )
    haze = (
        haze_index > thresholds.max_haze_index
        and quality.rms_contrast < thresholds.min_rms_contrast * 1.4
    )

    return EnvironmentalVisibilityMetrics(
        dark_pixel_ratio=dark_ratio,
        overexposed_pixel_ratio=overexp_ratio,
        illumination_quadrant_std=quad_std,
        backlighting_delta=backlighting_delta,
        haze_index=haze_index,
        low_light_detected=low_light,
        glare_or_overexposure=glare,
        uneven_illumination=uneven,
        possible_backlighting=backlit,
        possible_haze_or_fog=haze,
    )


def assess_condition_heuristics(
    analysis_bgr: np.ndarray,
    quality: ImageQualityMetrics,
    env: EnvironmentalVisibilityMetrics,
    touches_boundary: bool,
    thresholds: VisibilityThresholds,
) -> Tuple[SignConditionObservation, List[str], str]:
    """Combine multiple measured signals into conservative, explainable observations.

    Avoids relying on any single metric as definitive proof of physical damage.
    Returns `(condition_observation, visibility_concerns, evidence_strength)`.
    """
    concerns: List[str] = []

    # 1. Resolution check
    if quality.is_low_resolution:
        concerns.append("Low sign resolution")

    # 2. Lighting / exposure
    if env.low_light_detected:
        concerns.append("Low-light / dark exposure")
    if env.glare_or_overexposure:
        concerns.append("Bright glare / overexposure")
    if env.uneven_illumination:
        concerns.append("Uneven illumination / shadow")
    if env.possible_backlighting:
        concerns.append("Possible backlighting")

    # 3. Contrast & haze (require BOTH RMS and percentile contrast agreement for contrast flag)
    low_contrast = (
        quality.rms_contrast < thresholds.min_rms_contrast
        and quality.percentile_contrast < thresholds.min_percentile_contrast
    )
    if low_contrast:
        concerns.append("Possible low contrast")
    if env.possible_haze_or_fog:
        concerns.append("Possible haze/fog-like degradation")

    # 4. Blur: require multi-metric agreement (Laplacian + Tenengrad OR Laplacian + absent crisp edges).
    possible_blur = (
        not quality.is_low_resolution
        and quality.laplacian_variance < thresholds.min_laplacian_variance
        and (
            quality.tenengrad_sharpness < thresholds.min_tenengrad_sharpness
            or quality.edge_density < 0.01
        )
    )
    if possible_blur:
        concerns.append("Possible blur")

    # 5. Noise / compression artifact proxy
    if quality.noise_estimate > thresholds.max_noise_estimate:
        concerns.append("Elevated image noise / compression proxy")

    # 6. Possible fading & colour deterioration (avoid falsely flagging dark/glare frames)
    hsv = cv2.cvtColor(analysis_bgr, cv2.COLOR_BGR2HSV)
    sat_std = float(np.std(hsv[:, :, 1].astype(np.float64)))
    color_uniformity_score = max(0.0, min(1.0, 1.0 - (sat_std / 128.0)))

    lighting_ok_for_color = not (env.low_light_detected or env.glare_or_overexposure)
    possible_fading = (
        lighting_ok_for_color
        and quality.mean_saturation < thresholds.min_mean_saturation
        and quality.vivid_pixel_ratio < thresholds.min_vivid_pixel_ratio
    )
    possible_color_deterioration = (
        possible_fading and quality.rms_contrast < thresholds.min_rms_contrast * 1.6
    )
    if possible_fading:
        concerns.append("Possible fading / reduced colour saturation")

    # 7. Surface irregularity proxy (block-wise brightness/edge dispersion)
    gray = cv2.cvtColor(analysis_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    h, w = gray.shape[:2]
    grid = 4
    bh, bw = max(1, h // grid), max(1, w // grid)
    block_stds = [
        float(np.std(gray[r * bh : (r + 1) * bh, c * bw : (c + 1) * bw]))
        for r in range(grid)
        for c in range(grid)
        if gray[r * bh : (r + 1) * bh, c * bw : (c + 1) * bw].size > 0
    ]
    mean_bstd = float(np.mean(block_stds)) if block_stds else 0.0
    spread_bstd = float(np.std(block_stds)) if block_stds else 0.0
    irregularity_score = (
        max(0.0, min(1.0, spread_bstd / max(10.0, mean_bstd)))
        if mean_bstd > 0
        else 0.0
    )
    # Only flag potential surface anomaly when paired with low uniformity or high noise + contrast drop
    possible_surface_anomaly = (
        not quality.is_low_resolution
        and irregularity_score >= thresholds.min_surface_irregularity_score
        and (env.uneven_illumination or quality.noise_estimate > thresholds.max_noise_estimate * 0.85)
    )
    if possible_surface_anomaly:
        concerns.append("Potential surface irregularity (requires manual verification)")

    if touches_boundary:
        concerns.append("Possible cropping / partial truncation at image boundary")

    # Determine primary honest label
    if not concerns:
        label = "No basic quality concern detected"
        needs_manual = False
    elif possible_fading:
        label = "Possible fading"
        needs_manual = True
    elif possible_blur:
        label = "Possible blur"
        needs_manual = True
    elif low_contrast:
        label = "Possible low contrast"
        needs_manual = True
    elif touches_boundary or possible_surface_anomaly:
        label = "Requires manual verification"
        needs_manual = True
    else:
        label = concerns[0]
        needs_manual = True

    # Evidence strength reflects ROI clarity/size rather than fabricated model accuracy.
    if quality.is_low_resolution or touches_boundary or quality.pixel_area < 900:
        evidence_strength = "limited"
    elif quality.pixel_area >= 4096 and not quality.was_upscaled_for_analysis:
        evidence_strength = "strong"
    else:
        evidence_strength = "moderate"

    obs = SignConditionObservation(
        condition_label=label,
        possible_fading=possible_fading,
        possible_color_deterioration=possible_color_deterioration,
        possible_surface_anomaly=possible_surface_anomaly,
        possible_truncation=touches_boundary,
        surface_irregularity_score=irregularity_score,
        color_uniformity_score=color_uniformity_score,
        requires_manual_verification=needs_manual,
        model_prediction_used=False,
    )
    return obs, concerns, evidence_strength


def _build_explanation(
    class_name: str,
    quality: ImageQualityMetrics,
    env: EnvironmentalVisibilityMetrics,
    condition: SignConditionObservation,
    concerns: List[str],
    evidence_strength: str,
) -> str:
    """Generate a transparent plain-English explanation grounded in measurements."""
    base = (
        f"Measured properties for '{class_name}' ROI "
        f"({quality.roi_width}x{quality.roi_height} px): "
        f"brightness={quality.mean_brightness:.1f}/255, "
        f"RMS contrast={quality.rms_contrast:.1f}, "
        f"P95-P5 contrast={quality.percentile_contrast:.1f}, "
        f"Laplacian variance={quality.laplacian_variance:.1f}, "
        f"Tenengrad sharpness={quality.tenengrad_sharpness:.1f}, "
        f"saturation={quality.mean_saturation:.1f}/255, "
        f"noise proxy={quality.noise_estimate:.2f}, "
        f"haze index={env.haze_index:.2f}."
    )
    if not concerns:
        return (
            f"{base} No basic image-quality or visibility concern was triggered under "
            f"current thresholds (evidence strength: {evidence_strength}). "
            "No trained physical-damage classifier was run."
        )
    return (
        f"{base} Potential issue(s) flagged: {', '.join(concerns)}. "
        f"Primary label: '{condition.condition_label}' (evidence strength: "
        f"{evidence_strength}). These are heuristic visual indicators only—manual "
        "field verification is recommended before classifying physical damage."
    )


def assess_sign_crop(
    image: Union[np.ndarray, Image.Image, str, Path],
    bbox: Union[BoundingBox, Tuple[int, int, int, int]],
    class_name: str = "Traffic Sign",
    class_id: int = -1,
    inspection_id: str = "manual",
    detection_id: str = "roi_0",
    track_id: Optional[str] = None,
    frame_number: Optional[int] = None,
    timestamp_sec: Optional[float] = None,
    thresholds: Optional[VisibilityThresholds] = None,
    save_crops_dir: Optional[Path] = None,
    source_image_path: Optional[str] = None,
) -> SignVisibilityAssessment:
    """Extract a sign ROI and perform full explainable visibility & condition analysis."""
    cfg = thresholds or load_visibility_thresholds()
    roi = extract_sign_roi(image=image, bbox=bbox, thresholds=cfg)

    quality = measure_image_quality(
        tight_bgr=roi.tight_bgr,
        analysis_bgr=roi.analysis_bgr,
        roi_width=roi.roi_width,
        roi_height=roi.roi_height,
        was_upscaled=roi.was_upscaled,
        thresholds=cfg,
    )
    env = measure_environmental_visibility(
        tight_bgr=roi.tight_bgr,
        context_bgr=roi.context_bgr,
        quality=quality,
        thresholds=cfg,
    )
    condition, concerns, evidence_strength = assess_condition_heuristics(
        analysis_bgr=roi.analysis_bgr,
        quality=quality,
        env=env,
        touches_boundary=roi.touches_boundary,
        thresholds=cfg,
    )
    explanation = _build_explanation(
        class_name=class_name,
        quality=quality,
        env=env,
        condition=condition,
        concerns=concerns,
        evidence_strength=evidence_strength,
    )

    crop_path_str: Optional[str] = None
    ctx_path_str: Optional[str] = None
    if save_crops_dir is not None:
        safe_det = detection_id.replace("/", "_").replace("\\", "_")
        crop_file = save_roi_crop(roi.tight_bgr, Path(save_crops_dir) / f"{safe_det}_crop.png")
        ctx_file = save_roi_crop(roi.context_bgr, Path(save_crops_dir) / f"{safe_det}_context.png")
        crop_path_str = str(crop_file)
        ctx_path_str = str(ctx_file)

    ts_fmt = format_timestamp(timestamp_sec) if timestamp_sec is not None else "N/A"
    return SignVisibilityAssessment(
        inspection_id=inspection_id,
        detection_id=detection_id,
        track_id=track_id,
        class_id=class_id,
        class_name=class_name,
        frame_number=frame_number,
        timestamp_sec=timestamp_sec,
        timestamp_formatted=ts_fmt,
        bbox_original=roi.bbox_original,
        bbox_padded=roi.bbox_padded,
        measured_quality=quality,
        environmental_visibility=env,
        condition_observation=condition,
        visibility_concerns=concerns,
        evidence_strength=evidence_strength,
        assessment_explanation=explanation,
        crop_path=crop_path_str,
        context_crop_path=ctx_path_str,
        source_image_path=source_image_path,
    )


def assess_detection_result(
    image: Union[np.ndarray, Image.Image, str, Path],
    detection_result: DetectionResult,
    inspection_id: str = "image_inspection",
    frame_number: Optional[int] = None,
    timestamp_sec: Optional[float] = None,
    thresholds: Optional[VisibilityThresholds] = None,
    save_crops_dir: Optional[Path] = None,
    app_settings: AppSettings = settings,
) -> List[SignVisibilityAssessment]:
    """Assess every detected sign inside a Module 2 `DetectionResult`."""
    cfg = thresholds or load_visibility_thresholds(app_settings=app_settings)
    assessments: List[SignVisibilityAssessment] = []
    src_path = str(image) if isinstance(image, (str, Path)) else None

    for det in detection_result.detections:
        try:
            assessment = assess_sign_crop(
                image=image,
                bbox=det.bbox,
                class_name=det.class_name,
                class_id=det.class_id,
                inspection_id=inspection_id,
                detection_id=det.detection_id,
                frame_number=frame_number,
                timestamp_sec=timestamp_sec,
                thresholds=cfg,
                save_crops_dir=save_crops_dir,
                source_image_path=src_path,
            )
            assessments.append(assessment)
        except InvalidROIError:
            continue

    return assessments
