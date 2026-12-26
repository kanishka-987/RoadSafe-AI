"""Traffic-sign obstruction detection and spatial analysis (Module 5).

Combines:
    - Geometric bbox/mask overlap, boundary-edge crossing, and depth-ambiguity checks
    - HSV + Excess Green Index (ExG) foliage intrusion mask with border-crossing check
    - Configurable optional auxiliary object-detector / segmentation wrapper
    - Conservative temporal validation across Module 3 tracked sign observations
"""

from modules.obstruction.analyzer import (
    assess_detection_result_obstructions,
    assess_sign_obstruction,
)
from modules.obstruction.config_loader import load_obstruction_config
from modules.obstruction.detector_adapter import AuxiliaryObstructionDetector
from modules.obstruction.evaluation import (
    ObstructionEvaluationMetrics,
    evaluate_obstruction_predictions,
)
from modules.obstruction.schemas import (
    CandidateObject,
    ObstructionConfig,
    ObstructionError,
    SignObstructionAssessment,
    SpatialRelation,
    TemporalObstructionSummary,
    VegetationAnalysisResult,
    export_obstruction_report_csv,
    export_obstruction_report_json,
)
from modules.obstruction.spatial import (
    analyze_candidate_objects,
    evaluate_spatial_relation,
)
from modules.obstruction.temporal import (
    assess_video_obstructions,
    validate_temporal_obstructions,
)
from modules.obstruction.vegetation import (
    analyze_vegetation_occlusion,
    compute_vegetation_mask,
)
from modules.obstruction.visualizer import (
    render_obstruction_evidence,
    save_obstruction_evidence,
)


MODULE_METADATA = {
    "key": "obstruction",
    "name": "Obstruction Identification",
    "phase": "Module 5",
    "status": "Implemented",
    "description": (
        "Spatial overlap/boundary analysis, HSV+ExG vegetation mask intrusion, "
        "configurable auxiliary detector/segmentation interface, temporal validation, "
        "and annotated obstruction evidence. Custom weights needed for poles/banners."
    ),
    "package_path": "modules/obstruction/",
}


__all__ = [
    "AuxiliaryObstructionDetector",
    "CandidateObject",
    "MODULE_METADATA",
    "ObstructionConfig",
    "ObstructionError",
    "ObstructionEvaluationMetrics",
    "SignObstructionAssessment",
    "SpatialRelation",
    "TemporalObstructionSummary",
    "VegetationAnalysisResult",
    "analyze_candidate_objects",
    "analyze_vegetation_occlusion",
    "assess_detection_result_obstructions",
    "assess_sign_obstruction",
    "assess_video_obstructions",
    "compute_vegetation_mask",
    "evaluate_obstruction_predictions",
    "evaluate_spatial_relation",
    "export_obstruction_report_csv",
    "export_obstruction_report_json",
    "load_obstruction_config",
    "render_obstruction_evidence",
    "save_obstruction_evidence",
    "validate_temporal_obstructions",
]
