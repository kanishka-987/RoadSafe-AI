"""Multi-class Indian traffic-sign detection engine (Module 2).

Public interface for downstream modules:
    - `TrafficSignDetector` / `create_detector`
    - `DetectionResult`, `SignDetection`, `BoundingBox`
    - `load_detection_config`, `DetectionConfig`
    - `draw_detections`, `export_annotated_image`
    - `evaluate_predictions_vs_ground_truth`, `evaluate_yolo_model_on_split`

Note: No pre-trained Indian traffic-sign weights are bundled in the repository.
Live recognition requires placing validated compatible YOLO weights in
`models/weights/` or training via `python -m modules.detection.trainer`.
"""

from modules.detection.config_loader import (
    DetectionConfig,
    ModelRuntimeConfig,
    TrainingHyperparams,
    load_class_alias_map,
    load_detection_config,
)
from modules.detection.detector import (
    TrafficSignDetector,
    create_detector,
    validate_model_compatibility,
)
from modules.detection.evaluation import (
    ClassMetrics,
    EvaluationReport,
    GroundTruthBox,
    compute_iou,
    evaluate_predictions_vs_ground_truth,
    evaluate_yolo_model_on_split,
)
from modules.detection.schemas import (
    BoundingBox,
    DetectionError,
    DetectionResult,
    IncompatibleModelError,
    InvalidImageError,
    ModelNotFoundError,
    SignClassMeta,
    SignDetection,
    clip_bbox,
    export_batch_results_csv,
    export_batch_results_json,
)
from modules.detection.visualizer import (
    draw_detections,
    export_annotated_image,
    image_to_png_bytes,
)


MODULE_METADATA = {
    "key": "detection",
    "name": "Traffic Sign Detection",
    "phase": "Module 2",
    "status": "Implemented",
    "description": (
        "CPU-compatible Ultralytics YOLO detection engine, dataset prep, "
        "leakage audit, training & evaluation pipeline. Requires trained "
        "Indian traffic-sign weights for live recognition."
    ),
    "package_path": "modules/detection/",
}


__all__ = [
    "BoundingBox",
    "ClassMetrics",
    "DetectionConfig",
    "DetectionError",
    "DetectionResult",
    "EvaluationReport",
    "GroundTruthBox",
    "IncompatibleModelError",
    "InvalidImageError",
    "MODULE_METADATA",
    "ModelNotFoundError",
    "ModelRuntimeConfig",
    "SignClassMeta",
    "SignDetection",
    "TrafficSignDetector",
    "TrainingHyperparams",
    "clip_bbox",
    "compute_iou",
    "create_detector",
    "draw_detections",
    "evaluate_predictions_vs_ground_truth",
    "evaluate_yolo_model_on_split",
    "export_annotated_image",
    "export_batch_results_csv",
    "export_batch_results_json",
    "image_to_png_bytes",
    "load_class_alias_map",
    "load_detection_config",
    "validate_model_compatibility",
]
