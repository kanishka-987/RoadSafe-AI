"""Traffic-sign condition and visibility assessment engine (Module 4).

Uses explainable OpenCV/NumPy image-quality measurements and conservative
multi-metric heuristics. Explicitly distinguishes measured pixel properties
from trained-model predictions (no physical-damage classifier is bundled).
"""

from modules.visibility.analyzer import (
    assess_condition_heuristics,
    assess_detection_result,
    assess_sign_crop,
    measure_environmental_visibility,
    measure_image_quality,
)
from modules.visibility.config_loader import load_visibility_thresholds
from modules.visibility.roi import (
    ExtractedSignROI,
    coerce_to_bgr,
    extract_sign_roi,
    normalize_for_analysis,
    save_roi_crop,
)
from modules.visibility.schemas import (
    EnvironmentalVisibilityMetrics,
    ImageQualityMetrics,
    InvalidROIError,
    SignConditionObservation,
    SignVisibilityAssessment,
    TemporalTrackAssessment,
    VisibilityAssessmentError,
    VisibilityThresholds,
    export_visibility_report_csv,
    export_visibility_report_json,
)
from modules.visibility.temporal import (
    assess_temporal_visibility,
    assess_video_inspection,
)


MODULE_METADATA = {
    "key": "visibility",
    "name": "Visibility & Condition Assessment",
    "phase": "Module 4",
    "status": "Implemented",
    "description": (
        "Explainable ROI quality metrics (brightness, contrast, blur, sharpness, "
        "noise, saturation, illumination, haze), heuristic fading/anomaly flags, "
        "and temporal multi-frame comparison. No trained damage model bundled."
    ),
    "package_path": "modules/visibility/",
}


__all__ = [
    "EnvironmentalVisibilityMetrics",
    "ExtractedSignROI",
    "ImageQualityMetrics",
    "InvalidROIError",
    "MODULE_METADATA",
    "SignConditionObservation",
    "SignVisibilityAssessment",
    "TemporalTrackAssessment",
    "VisibilityAssessmentError",
    "VisibilityThresholds",
    "assess_condition_heuristics",
    "assess_detection_result",
    "assess_sign_crop",
    "assess_temporal_visibility",
    "assess_video_inspection",
    "coerce_to_bgr",
    "export_visibility_report_csv",
    "export_visibility_report_json",
    "extract_sign_roi",
    "load_visibility_thresholds",
    "measure_environmental_visibility",
    "measure_image_quality",
    "normalize_for_analysis",
    "save_roi_crop",
]
