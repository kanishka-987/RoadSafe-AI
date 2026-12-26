"""Centralised configuration system for RoadSafe AI.

All project paths, supported media formats, processing limits, model defaults,
and runtime parameters are defined here so modules never hardcode them.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple


PROJECT_ROOT_DEFAULT: Path = Path(__file__).resolve().parent.parent


def _parse_dotenv_file(env_path: Path) -> Dict[str, str]:
    """Read key=value pairs from a `.env` file without extra dependencies.

    Ignores blank lines, comments starting with `#`, and strips matching quotes.
    """
    values: Dict[str, str] = {}
    if not env_path.is_file():
        return values

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key:
            values[key] = value
    return values


def _resolve_path(root: Path, raw_value: str) -> Path:
    """Resolve an absolute or project-root-relative path."""
    candidate = Path(raw_value).expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate
    return candidate.resolve()


def _get_env_value(
    key: str,
    default: str,
    env: Mapping[str, str],
    dotenv_values: Mapping[str, str],
) -> str:
    """Look up a config value with precedence: OS env > .env > default."""
    if key in env and env[key] != "":
        return env[key]
    if key in dotenv_values and dotenv_values[key] != "":
        return dotenv_values[key]
    return default


@dataclass(frozen=True)
class AppSettings:
    """Immutable runtime configuration for RoadSafe AI."""

    # Project metadata
    project_name: str = "RoadSafe AI"
    project_subtitle: str = (
        "Intelligent Road Signage and Driver Safety Assessment System"
    )
    project_version: str = "1.1.0"
    current_module: str = (
        "Module 11 – Complete System Integration, Debugging, Optimisation and Final Validation"
    )

    # Root & directories
    project_root: Path = PROJECT_ROOT_DEFAULT
    data_dir: Path = field(default_factory=lambda: PROJECT_ROOT_DEFAULT / "data")
    raw_data_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT_DEFAULT / "data" / "raw"
    )
    processed_data_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT_DEFAULT / "data" / "processed"
    )
    sample_data_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT_DEFAULT / "data" / "sample"
    )
    inventory_data_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT_DEFAULT / "data" / "inventory"
    )
    traffic_signs_data_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT_DEFAULT / "data" / "traffic_signs"
    )

    models_dir: Path = field(default_factory=lambda: PROJECT_ROOT_DEFAULT / "models")
    model_weights_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT_DEFAULT / "models" / "weights"
    )
    model_config_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT_DEFAULT / "models" / "model_config"
    )

    outputs_dir: Path = field(default_factory=lambda: PROJECT_ROOT_DEFAULT / "outputs")
    reports_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT_DEFAULT / "outputs" / "reports"
    )
    evidence_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT_DEFAULT / "outputs" / "evidence"
    )
    evidence_frames_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT_DEFAULT / "outputs" / "evidence" / "frames"
    )
    processed_videos_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT_DEFAULT / "outputs" / "processed_videos"
    )
    detection_outputs_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT_DEFAULT / "outputs" / "detections"
    )
    detection_runs_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT_DEFAULT / "outputs" / "detection_runs"
    )
    visibility_outputs_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT_DEFAULT / "outputs" / "visibility"
    )
    obstruction_outputs_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT_DEFAULT / "outputs" / "obstruction"
    )
    missing_sign_outputs_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT_DEFAULT / "outputs" / "missing_sign"
    )
    distance_outputs_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT_DEFAULT / "outputs" / "distance_assessment"
    )
    risk_outputs_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT_DEFAULT / "outputs" / "risk_assessment"
    )
    inspections_store_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT_DEFAULT / "outputs" / "reports" / "inspections"
    )

    # Supported media formats (lowercase, dot-prefixed)
    supported_image_extensions: Tuple[str, ...] = (
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".webp",
    )
    supported_video_extensions: Tuple[str, ...] = (
        ".mp4",
        ".avi",
        ".mov",
        ".mkv",
        ".webm",
    )
    supported_model_extensions: Tuple[str, ...] = (
        ".pt",
        ".onnx",
    )

    # Upload limits (MB)
    max_image_size_mb: float = 20.0
    max_video_size_mb: float = 200.0

    # Detection & inference defaults (used starting in Module 2)
    default_device: str = "cpu"
    default_confidence_threshold: float = 0.35
    default_iou_threshold: float = 0.45
    default_model_weights_filename: str = "roadsafe_yolov8n.pt"
    default_detection_config_filename: str = "roadsafe_detection.yaml"
    default_visibility_config_filename: str = "visibility_thresholds.yaml"
    default_obstruction_config_filename: str = "obstruction_config.yaml"
    default_missing_sign_rules_filename: str = "missing_sign_rules.yaml"
    default_distance_rules_filename: str = "warning_distance_rules.yaml"
    default_risk_config_filename: str = "risk_framework.yaml"
    default_image_size: int = 640
    max_detections_per_image: int = 100
    small_object_area_ratio: float = 0.01

    # Video processing limits for CPU-bound Windows laptops (8-16 GB RAM)
    max_video_frames: int = 900
    frame_sample_interval: int = 5
    default_video_sample_fps: float = 1.0
    default_video_resize_width: int = 960
    default_video_batch_size: int = 4

    # Logging
    log_level: str = "INFO"

    def __post_init__(self) -> None:
        """Validate configuration invariants immediately upon creation."""
        if not (0.0 < self.default_confidence_threshold <= 1.0):
            raise ValueError(
                "default_confidence_threshold must be in (0.0, 1.0], "
                f"got {self.default_confidence_threshold}."
            )
        if not (0.0 < self.default_iou_threshold <= 1.0):
            raise ValueError(
                "default_iou_threshold must be in (0.0, 1.0], "
                f"got {self.default_iou_threshold}."
            )
        if self.max_image_size_mb <= 0:
            raise ValueError(
                f"max_image_size_mb must be positive, got {self.max_image_size_mb}."
            )
        if self.max_video_size_mb <= 0:
            raise ValueError(
                f"max_video_size_mb must be positive, got {self.max_video_size_mb}."
            )
        if self.max_video_frames <= 0:
            raise ValueError(
                f"max_video_frames must be positive, got {self.max_video_frames}."
            )
        if self.frame_sample_interval <= 0:
            raise ValueError(
                "frame_sample_interval must be positive, "
                f"got {self.frame_sample_interval}."
            )
        if self.default_device not in ("cpu", "cuda", "mps"):
            raise ValueError(
                "default_device must be one of ('cpu', 'cuda', 'mps'), "
                f"got '{self.default_device}'."
            )
        if self.max_detections_per_image <= 0:
            raise ValueError(
                "max_detections_per_image must be positive, "
                f"got {self.max_detections_per_image}."
            )
        if not (0.0 < self.small_object_area_ratio < 1.0):
            raise ValueError(
                "small_object_area_ratio must be in (0.0, 1.0), "
                f"got {self.small_object_area_ratio}."
            )
        if self.log_level not in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
            raise ValueError(f"Unsupported log_level: '{self.log_level}'.")

    @property
    def default_model_weights_path(self) -> Path:
        """Return the expected full path to the default model weights file."""
        return self.model_weights_dir / self.default_model_weights_filename

    @property
    def default_detection_config_path(self) -> Path:
        """Return the path to the YAML detection configuration file."""
        return self.model_config_dir / self.default_detection_config_filename

    @property
    def default_visibility_config_path(self) -> Path:
        """Return the path to the YAML visibility threshold configuration."""
        return self.model_config_dir / self.default_visibility_config_filename

    @property
    def default_obstruction_config_path(self) -> Path:
        """Return the path to the YAML obstruction analysis configuration."""
        return self.model_config_dir / self.default_obstruction_config_filename

    @property
    def default_missing_sign_rules_path(self) -> Path:
        """Return the path to the YAML missing-sign rules configuration."""
        return self.model_config_dir / self.default_missing_sign_rules_filename

    @property
    def default_distance_rules_path(self) -> Path:
        """Return the path to the YAML warning-distance reference configuration."""
        return self.model_config_dir / self.default_distance_rules_filename

    @property
    def default_risk_config_path(self) -> Path:
        """Return the path to the YAML risk prioritisation framework config."""
        return self.model_config_dir / self.default_risk_config_filename

    @property
    def sqlite_db_path(self) -> Path:
        """Return the path to the persistent SQLite inspection history database."""
        return self.reports_dir / "roadsafe_inspections.db"

    @property
    def traffic_signs_dataset_yaml_path(self) -> Path:
        """Return the path to the YOLO dataset manifest YAML."""
        return self.traffic_signs_data_dir / "dataset.yaml"

    @property
    def supported_image_extensions_display(self) -> List[str]:
        """Return image extensions without leading dots for Streamlit widgets."""
        return [ext.lstrip(".") for ext in self.supported_image_extensions]

    @property
    def supported_video_extensions_display(self) -> List[str]:
        """Return video extensions without leading dots for Streamlit widgets."""
        return [ext.lstrip(".") for ext in self.supported_video_extensions]

    def required_directories(self) -> Tuple[Path, ...]:
        """Return all workspace directories that must exist at runtime."""
        return (
            self.data_dir,
            self.raw_data_dir,
            self.processed_data_dir,
            self.sample_data_dir,
            self.inventory_data_dir,
            self.traffic_signs_data_dir,
            self.models_dir,
            self.model_weights_dir,
            self.model_config_dir,
            self.outputs_dir,
            self.reports_dir,
            self.evidence_dir,
            self.evidence_frames_dir,
            self.processed_videos_dir,
            self.detection_outputs_dir,
            self.detection_runs_dir,
            self.visibility_outputs_dir,
            self.obstruction_outputs_dir,
            self.missing_sign_outputs_dir,
            self.distance_outputs_dir,
            self.risk_outputs_dir,
            self.inspections_store_dir,
        )

    def get_path_map(self) -> Dict[str, Path]:
        """Return a named mapping of key project directories."""
        return {
            "Project Root": self.project_root,
            "Raw Data": self.raw_data_dir,
            "Processed Data": self.processed_data_dir,
            "Sample Data": self.sample_data_dir,
            "Sign Inventory": self.inventory_data_dir,
            "Traffic Sign Dataset": self.traffic_signs_data_dir,
            "Model Weights": self.model_weights_dir,
            "Model Config": self.model_config_dir,
            "Reports Output": self.reports_dir,
            "Evidence Output": self.evidence_dir,
            "Evidence Frames": self.evidence_frames_dir,
            "Processed Videos": self.processed_videos_dir,
            "Detection Outputs": self.detection_outputs_dir,
            "Detection Runs": self.detection_runs_dir,
            "Visibility Outputs": self.visibility_outputs_dir,
            "Obstruction Outputs": self.obstruction_outputs_dir,
            "Missing Sign Outputs": self.missing_sign_outputs_dir,
            "Distance Assessment Outputs": self.distance_outputs_dir,
            "Risk Assessment Outputs": self.risk_outputs_dir,
            "Inspection Store": self.inspections_store_dir,
        }

    def to_dict(self) -> Dict[str, object]:
        """Return a serialisable dictionary of key runtime settings."""
        return {
            "project_name": self.project_name,
            "project_version": self.project_version,
            "current_module": self.current_module,
            "project_root": str(self.project_root),
            "default_device": self.default_device,
            "default_confidence_threshold": self.default_confidence_threshold,
            "default_iou_threshold": self.default_iou_threshold,
            "default_model_weights_path": str(self.default_model_weights_path),
            "default_detection_config_path": str(self.default_detection_config_path),
            "traffic_signs_dataset_yaml_path": str(
                self.traffic_signs_dataset_yaml_path
            ),
            "default_image_size": self.default_image_size,
            "max_detections_per_image": self.max_detections_per_image,
            "small_object_area_ratio": self.small_object_area_ratio,
            "max_image_size_mb": self.max_image_size_mb,
            "max_video_size_mb": self.max_video_size_mb,
            "max_video_frames": self.max_video_frames,
            "frame_sample_interval": self.frame_sample_interval,
            "supported_image_extensions": list(self.supported_image_extensions),
            "supported_video_extensions": list(self.supported_video_extensions),
            "log_level": self.log_level,
        }


def load_settings(
    project_root: Optional[Path] = None,
    env: Optional[Mapping[str, str]] = None,
    env_file: Optional[Path] = None,
) -> AppSettings:
    """Build an `AppSettings` instance from defaults, `.env`, and OS env vars."""
    root = (project_root or PROJECT_ROOT_DEFAULT).resolve()
    active_env = os.environ if env is None else env
    dotenv_path = env_file if env_file is not None else (root / ".env")
    dotenv_values = _parse_dotenv_file(dotenv_path)

    data_dir = _resolve_path(
        root, _get_env_value("ROADSAFE_DATA_DIR", "data", active_env, dotenv_values)
    )
    models_dir = _resolve_path(
        root, _get_env_value("ROADSAFE_MODELS_DIR", "models", active_env, dotenv_values)
    )
    outputs_dir = _resolve_path(
        root,
        _get_env_value("ROADSAFE_OUTPUTS_DIR", "outputs", active_env, dotenv_values),
    )

    return AppSettings(
        project_root=root,
        data_dir=data_dir,
        raw_data_dir=data_dir / "raw",
        processed_data_dir=data_dir / "processed",
        sample_data_dir=data_dir / "sample",
        inventory_data_dir=data_dir / "inventory",
        traffic_signs_data_dir=data_dir / "traffic_signs",
        models_dir=models_dir,
        model_weights_dir=models_dir / "weights",
        model_config_dir=models_dir / "model_config",
        outputs_dir=outputs_dir,
        reports_dir=outputs_dir / "reports",
        evidence_dir=outputs_dir / "evidence",
        evidence_frames_dir=outputs_dir / "evidence" / "frames",
        processed_videos_dir=outputs_dir / "processed_videos",
        detection_outputs_dir=outputs_dir / "detections",
        detection_runs_dir=outputs_dir / "detection_runs",
        visibility_outputs_dir=outputs_dir / "visibility",
        obstruction_outputs_dir=outputs_dir / "obstruction",
        missing_sign_outputs_dir=outputs_dir / "missing_sign",
        distance_outputs_dir=outputs_dir / "distance_assessment",
        risk_outputs_dir=outputs_dir / "risk_assessment",
        inspections_store_dir=outputs_dir / "reports" / "inspections",
        default_device=_get_env_value(
            "ROADSAFE_DEVICE", "cpu", active_env, dotenv_values
        ).lower(),
        default_confidence_threshold=float(
            _get_env_value(
                "ROADSAFE_CONFIDENCE_THRESHOLD", "0.35", active_env, dotenv_values
            )
        ),
        default_iou_threshold=float(
            _get_env_value("ROADSAFE_IOU_THRESHOLD", "0.45", active_env, dotenv_values)
        ),
        default_model_weights_filename=_get_env_value(
            "ROADSAFE_MODEL_WEIGHTS_FILENAME",
            "roadsafe_yolov8n.pt",
            active_env,
            dotenv_values,
        ),
        default_detection_config_filename=_get_env_value(
            "ROADSAFE_DETECTION_CONFIG_FILENAME",
            "roadsafe_detection.yaml",
            active_env,
            dotenv_values,
        ),
        default_image_size=int(
            _get_env_value(
                "ROADSAFE_IMAGE_SIZE", "640", active_env, dotenv_values
            )
        ),
        max_detections_per_image=int(
            _get_env_value(
                "ROADSAFE_MAX_DETECTIONS", "100", active_env, dotenv_values
            )
        ),
        small_object_area_ratio=float(
            _get_env_value(
                "ROADSAFE_SMALL_OBJECT_AREA_RATIO", "0.01", active_env, dotenv_values
            )
        ),
        max_image_size_mb=float(
            _get_env_value("ROADSAFE_MAX_IMAGE_SIZE_MB", "20", active_env, dotenv_values)
        ),
        max_video_size_mb=float(
            _get_env_value(
                "ROADSAFE_MAX_VIDEO_SIZE_MB", "200", active_env, dotenv_values
            )
        ),
        max_video_frames=int(
            _get_env_value("ROADSAFE_MAX_VIDEO_FRAMES", "900", active_env, dotenv_values)
        ),
        frame_sample_interval=int(
            _get_env_value(
                "ROADSAFE_FRAME_SAMPLE_INTERVAL", "5", active_env, dotenv_values
            )
        ),
        log_level=_get_env_value(
            "ROADSAFE_LOG_LEVEL", "INFO", active_env, dotenv_values
        ).upper(),
    )


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    """Return the cached singleton `AppSettings` instance."""
    return load_settings()


settings: AppSettings = get_settings()
