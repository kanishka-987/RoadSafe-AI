"""YAML configuration loader for the RoadSafe AI detection module.

Uses `PyYAML` when available and falls back to Ultralytics' bundled `YAML`
helper so zero extra packages are required beyond `requirements.txt`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from config.settings import AppSettings, settings
from modules.detection.schemas import SignClassMeta


def _parse_yaml_scalar(raw: str) -> Any:
    """Parse a plain or quoted YAML scalar into Python primitive types."""
    val = raw.strip()
    if not val or val in ("null", "Null", "NULL", "~"):
        return None
    if val in ("true", "True", "TRUE"):
        return True
    if val in ("false", "False", "FALSE"):
        return False
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        return val[1:-1]
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        return [_parse_yaml_scalar(p) for p in inner.split(",")] if inner else []
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        pass
    return val


def _strip_yaml_comment(line: str) -> str:
    """Strip inline `#` comment only when outside single/double quotes."""
    in_quote: Optional[str] = None
    for idx, ch in enumerate(line):
        if ch in ('"', "'") and (idx == 0 or line[idx - 1] != "\\"):
            if in_quote is None:
                in_quote = ch
            elif in_quote == ch:
                in_quote = None
        elif ch == "#" and in_quote is None:
            return line[:idx]
    return line


def _parse_simple_yaml(text: str) -> Dict[str, Any]:
    """Fast stdlib-only parser for RoadSafe AI block-YAML configs (avoids 30s torch import)."""
    tokens: List[Tuple[int, str]] = []
    for raw_line in text.splitlines():
        cleaned = _strip_yaml_comment(raw_line).rstrip()
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        tokens.append((indent, cleaned.lstrip(" ")))

    def _parse_block(idx: int, min_indent: int) -> Tuple[Any, int]:
        if idx >= len(tokens):
            return {}, idx
        is_list = tokens[idx][1].startswith("- ")
        if is_list:
            out_list: List[Any] = []
            list_indent = tokens[idx][0]
            while idx < len(tokens) and tokens[idx][0] == list_indent and tokens[idx][1].startswith("- "):
                item_text = tokens[idx][1][2:].strip()
                if ":" in item_text and not item_text.startswith(('"', "'", "[")):
                    k, v = item_text.split(":", 1)
                    item_dict: Dict[str, Any] = {_parse_yaml_scalar(k): _parse_yaml_scalar(v) if v.strip() else None}
                    idx += 1
                    while idx < len(tokens) and tokens[idx][0] > list_indent:
                        sub_k_raw, sub_v_raw = tokens[idx][1].split(":", 1)
                        sub_k = _parse_yaml_scalar(sub_k_raw)
                        if sub_v_raw.strip():
                            item_dict[sub_k] = _parse_yaml_scalar(sub_v_raw)
                            idx += 1
                        else:
                            sub_val, idx = _parse_block(idx + 1, tokens[idx][0] + 1)
                            item_dict[sub_k] = sub_val
                    out_list.append(item_dict)
                else:
                    out_list.append(_parse_yaml_scalar(item_text))
                    idx += 1
            return out_list, idx

        out_dict: Dict[str, Any] = {}
        map_indent = tokens[idx][0]
        while idx < len(tokens) and tokens[idx][0] >= min_indent and tokens[idx][0] == map_indent:
            line = tokens[idx][1]
            if line.startswith("- ") or ":" not in line:
                break
            k_raw, v_raw = line.split(":", 1)
            key = _parse_yaml_scalar(k_raw)
            if v_raw.strip():
                out_dict[key] = _parse_yaml_scalar(v_raw)
                idx += 1
            else:
                if idx + 1 < len(tokens) and tokens[idx + 1][0] > map_indent:
                    child, idx = _parse_block(idx + 1, map_indent + 1)
                    out_dict[key] = child
                else:
                    out_dict[key] = None
                    idx += 1
        return out_dict, idx

    parsed, pos = _parse_block(0, 0)
    if pos != len(tokens) or not isinstance(parsed, dict):
        raise ValueError("Unsupported YAML structure; fallback required.")
    return parsed


def read_yaml_file(path: Path) -> Dict[str, Any]:
    """Read a YAML mapping from disk without triggering heavy ML imports."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"YAML configuration file not found: '{path}'.")

    try:
        import yaml  # type: ignore

        content = yaml.safe_load(path.read_text(encoding="utf-8"))
        if content is None:
            return {}
        if not isinstance(content, dict):
            raise ValueError(f"Expected YAML mapping in '{path}'.")
        return content
    except ModuleNotFoundError:
        try:
            return _parse_simple_yaml(path.read_text(encoding="utf-8"))
        except Exception:
            from ultralytics.utils import YAML

            return YAML.load(path)


def write_yaml_file(path: Path, data: Dict[str, Any], header: str = "") -> Path:
    """Write a Python mapping as YAML to disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    try:
        import yaml  # type: ignore

        text = header + yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
        path.write_text(text, encoding="utf-8")
    except ModuleNotFoundError:
        from ultralytics.utils import YAML

        YAML.save(path, data, header=header)
    return path


def _resolve_project_path(root: Path, raw: str) -> Path:
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate
    return candidate.resolve()


@dataclass(frozen=True)
class ModelRuntimeConfig:
    """Runtime inference parameters loaded from the detection YAML config."""

    weights_path: Path
    base_pretrained_architecture: str = "yolov8n.pt"
    task: str = "detect"
    device: str = "cpu"
    imgsz: int = 640
    confidence_threshold: float = 0.35
    iou_threshold: float = 0.45
    agnostic_nms: bool = False
    max_detections: int = 100
    small_object_area_ratio: float = 0.01
    allow_custom_classes: bool = False


@dataclass(frozen=True)
class TrainingHyperparams:
    """Reproducible training hyperparameters loaded from the detection YAML."""

    dataset_yaml: Path
    runs_dir: Path
    epochs: int = 50
    batch: int = 8
    imgsz: int = 640
    patience: int = 15
    workers: int = 0
    seed: int = 42
    optimizer: str = "auto"
    lr0: float = 0.01
    device: str = "cpu"


@dataclass(frozen=True)
class DetectionConfig:
    """Complete detection profile (runtime, training, active & extended classes)."""

    config_path: Path
    model: ModelRuntimeConfig
    training: TrainingHyperparams
    classes: Tuple[SignClassMeta, ...]
    extended_classes: Tuple[Dict[str, str], ...] = field(default_factory=tuple)

    @property
    def num_classes(self) -> int:
        return len(self.classes)

    def class_by_id(self, class_id: int) -> Optional[SignClassMeta]:
        for item in self.classes:
            if item.class_id == class_id:
                return item
        return None

    def class_by_code(self, code: str) -> Optional[SignClassMeta]:
        normalized = code.strip().lower()
        for item in self.classes:
            if item.code.lower() == normalized:
                return item
        return None

    def class_names_map(self) -> Dict[int, str]:
        return {item.class_id: item.code for item in self.classes}

    def display_names_map(self) -> Dict[int, str]:
        return {item.class_id: item.name for item in self.classes}

    def code_to_id_map(self) -> Dict[str, int]:
        return {item.code.lower(): item.class_id for item in self.classes}

    def validate(self) -> List[str]:
        """Validate internal consistency of the detection configuration."""
        issues: List[str] = []
        if not self.classes:
            issues.append("No active detection classes defined in 'classes'.")
        ids = [c.class_id for c in self.classes]
        if len(ids) != len(set(ids)):
            issues.append("Duplicate class_id values found in detection config.")
        if ids and sorted(ids) != list(range(len(ids))):
            issues.append(
                f"Active class IDs should be contiguous 0..{len(ids)-1}; got {sorted(ids)}."
            )
        codes = [c.code.lower() for c in self.classes]
        if len(codes) != len(set(codes)):
            issues.append("Duplicate class codes found in detection config.")
        if not (0.0 < self.model.confidence_threshold <= 1.0):
            issues.append("model.confidence_threshold must be in (0.0, 1.0].")
        if not (0.0 < self.model.iou_threshold <= 1.0):
            issues.append("model.iou_threshold must be in (0.0, 1.0].")
        if self.model.imgsz < 32:
            issues.append("model.imgsz must be >= 32.")
        return issues


def load_detection_config(
    config_path: Optional[Path] = None,
    app_settings: AppSettings = settings,
) -> DetectionConfig:
    """Load and validate the YAML detection configuration profile."""
    resolved_path = (
        Path(config_path)
        if config_path is not None
        else app_settings.default_detection_config_path
    )
    raw = read_yaml_file(resolved_path)

    model_raw = raw.get("model", {}) or {}
    train_raw = raw.get("training", {}) or {}
    classes_raw = raw.get("classes", {}) or {}
    extended_raw = raw.get("extended_classes", []) or []

    model_cfg = ModelRuntimeConfig(
        weights_path=_resolve_project_path(
            app_settings.project_root,
            str(model_raw.get("weights_path", app_settings.default_model_weights_path)),
        ),
        base_pretrained_architecture=str(
            model_raw.get("base_pretrained_architecture", "yolov8n.pt")
        ),
        task=str(model_raw.get("task", "detect")),
        device=str(model_raw.get("device", app_settings.default_device)).lower(),
        imgsz=int(model_raw.get("imgsz", app_settings.default_image_size)),
        confidence_threshold=float(
            model_raw.get(
                "confidence_threshold", app_settings.default_confidence_threshold
            )
        ),
        iou_threshold=float(
            model_raw.get("iou_threshold", app_settings.default_iou_threshold)
        ),
        agnostic_nms=bool(model_raw.get("agnostic_nms", False)),
        max_detections=int(
            model_raw.get("max_detections", app_settings.max_detections_per_image)
        ),
        small_object_area_ratio=float(
            model_raw.get(
                "small_object_area_ratio", app_settings.small_object_area_ratio
            )
        ),
        allow_custom_classes=bool(model_raw.get("allow_custom_classes", False)),
    )

    train_cfg = TrainingHyperparams(
        dataset_yaml=_resolve_project_path(
            app_settings.project_root,
            str(
                train_raw.get(
                    "dataset_yaml", app_settings.traffic_signs_dataset_yaml_path
                )
            ),
        ),
        runs_dir=_resolve_project_path(
            app_settings.project_root,
            str(train_raw.get("runs_dir", app_settings.detection_runs_dir)),
        ),
        epochs=int(train_raw.get("epochs", 50)),
        batch=int(train_raw.get("batch", 8)),
        imgsz=int(train_raw.get("imgsz", app_settings.default_image_size)),
        patience=int(train_raw.get("patience", 15)),
        workers=int(train_raw.get("workers", 0)),
        seed=int(train_raw.get("seed", 42)),
        optimizer=str(train_raw.get("optimizer", "auto")),
        lr0=float(train_raw.get("lr0", 0.01)),
        device=str(train_raw.get("device", app_settings.default_device)).lower(),
    )

    parsed_classes: List[SignClassMeta] = []
    if isinstance(classes_raw, dict):
        for raw_id, meta in sorted(
            classes_raw.items(), key=lambda kv: int(kv[0])
        ):
            if isinstance(meta, str):
                parsed_classes.append(
                    SignClassMeta(
                        class_id=int(raw_id),
                        code=meta.strip().lower(),
                        name=meta.replace("_", " ").title(),
                        group="General",
                        irc_reference="Unmapped",
                    )
                )
            elif isinstance(meta, dict):
                code = str(meta.get("code", f"class_{raw_id}")).strip().lower()
                parsed_classes.append(
                    SignClassMeta(
                        class_id=int(raw_id),
                        code=code,
                        name=str(meta.get("name", code.replace("_", " ").title())),
                        group=str(meta.get("group", "General")),
                        irc_reference=str(meta.get("irc_reference", "Unmapped")),
                        priority=str(meta.get("priority", "High")),
                    )
                )

    extended_list: List[Dict[str, str]] = []
    for entry in extended_raw:
        if isinstance(entry, dict) and entry.get("code"):
            extended_list.append({k: str(v) for k, v in entry.items()})

    cfg = DetectionConfig(
        config_path=resolved_path,
        model=model_cfg,
        training=train_cfg,
        classes=tuple(parsed_classes),
        extended_classes=tuple(extended_list),
    )
    issues = cfg.validate()
    if issues:
        raise ValueError(
            f"Invalid detection configuration '{resolved_path}': "
            + "; ".join(issues)
        )
    return cfg


def load_class_alias_map(mapping_path: Path) -> Dict[str, str]:
    """Load lowercase source-label -> canonical-code alias mapping from YAML."""
    raw = read_yaml_file(mapping_path)
    aliases = raw.get("aliases", raw)
    if not isinstance(aliases, dict):
        raise ValueError(f"Expected mapping under 'aliases' in '{mapping_path}'.")
    return {
        str(src).strip().lower(): str(dst).strip().lower()
        for src, dst in aliases.items()
        if str(src).strip() and str(dst).strip()
    }
