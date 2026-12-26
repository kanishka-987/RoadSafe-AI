"""Reproducible CPU-compatible YOLO training pipeline for RoadSafe AI.

Safeguards:
- Validates `dataset.yaml`, split availability, and zero cross-split leakage
  before training starts.
- Saves each run in a timestamped folder under `outputs/detection_runs/`.
- Separates validation metrics (training selection) from held-out test metrics.
- Never automatically overwrites existing best weights in `models/weights/`.

CLI usage:
    python -m modules.detection.trainer --epochs 50 --batch 8 --imgsz 640
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from config.settings import AppSettings, settings
from modules.detection.config_loader import load_detection_config
from modules.detection.dataset_prep import validate_yolo_dataset
from modules.detection.evaluation import evaluate_yolo_model_on_split
from modules.detection.schemas import utc_timestamp_iso


def promote_best_weights(
    best_weights_path: Path,
    target_path: Path,
    overwrite: bool = False,
) -> Path:
    """Copy trained `best.pt` into `models/weights/` without silent overwriting."""
    best_weights_path = Path(best_weights_path)
    target_path = Path(target_path)

    if not best_weights_path.is_file():
        raise FileNotFoundError(f"Trained weights not found: '{best_weights_path}'.")
    if target_path.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing weights at '{target_path}'. "
            "Pass --overwrite-weights explicitly or choose a versioned filename."
        )

    target_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_weights_path, target_path)
    return target_path


def train_traffic_sign_detector(
    config_path: Optional[Path] = None,
    dataset_yaml: Optional[Path] = None,
    model_architecture: Optional[str] = None,
    epochs: Optional[int] = None,
    batch: Optional[int] = None,
    imgsz: Optional[int] = None,
    patience: Optional[int] = None,
    seed: Optional[int] = None,
    device: Optional[str] = None,
    run_name: Optional[str] = None,
    evaluate_test_split: bool = True,
    promote_to: Optional[Path] = None,
    overwrite_weights: bool = False,
    app_settings: AppSettings = settings,
) -> Dict[str, Any]:
    """Validate dataset, train lightweight YOLO model, and evaluate separately."""
    cfg = load_detection_config(config_path=config_path, app_settings=app_settings)
    resolved_yaml = Path(dataset_yaml or cfg.training.dataset_yaml)
    resolved_arch = model_architecture or cfg.model.base_pretrained_architecture
    resolved_epochs = cfg.training.epochs if epochs is None else int(epochs)
    resolved_batch = cfg.training.batch if batch is None else int(batch)
    resolved_imgsz = cfg.training.imgsz if imgsz is None else int(imgsz)
    resolved_patience = cfg.training.patience if patience is None else int(patience)
    resolved_seed = cfg.training.seed if seed is None else int(seed)
    resolved_device = (device or cfg.training.device).lower()

    # Step 1: Validate dataset and refuse to train on empty or leaking splits.
    dataset_report = validate_yolo_dataset(
        dataset_yaml=resolved_yaml,
        small_object_threshold=cfg.model.small_object_area_ratio,
        app_settings=app_settings,
    )
    if dataset_report.has_leakage:
        raise ValueError(
            f"Aborting training: detected {len(dataset_report.leakage_pairs)} "
            "cross-split leakage conflict(s). Resolve leakage before training."
        )
    if dataset_report.split_image_counts.get("train", 0) == 0:
        raise ValueError(
            f"Aborting training: no training images found for '{resolved_yaml}'. "
            "Prepare labelled splits via `python -m modules.detection.dataset_prep`."
        )
    if dataset_report.split_image_counts.get("val", 0) == 0:
        raise ValueError(
            "Aborting training: validation split is empty. "
            "Keep a separate held-out validation split."
        )
    if dataset_report.invalid_lines:
        raise ValueError(
            f"Aborting training: dataset has {len(dataset_report.invalid_lines)} "
            "invalid image/annotation issue(s)."
        )

    runs_dir = cfg.training.runs_dir
    runs_dir.mkdir(parents=True, exist_ok=True)
    timestamp_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    resolved_run_name = run_name or f"roadsafe_yolo_{timestamp_tag}"

    from ultralytics import YOLO

    model = YOLO(resolved_arch)
    model.train(
        data=str(resolved_yaml),
        epochs=resolved_epochs,
        batch=resolved_batch,
        imgsz=resolved_imgsz,
        patience=resolved_patience,
        workers=cfg.training.workers,
        seed=resolved_seed,
        optimizer=cfg.training.optimizer,
        lr0=cfg.training.lr0,
        device=resolved_device,
        project=str(runs_dir),
        name=resolved_run_name,
        exist_ok=False,
    )

    run_dir = runs_dir / resolved_run_name
    best_weights = run_dir / "weights" / "best.pt"

    # Step 2: Explicitly separate validation metrics from held-out test metrics.
    val_report = evaluate_yolo_model_on_split(
        weights_path=best_weights,
        dataset_yaml=resolved_yaml,
        split="val",
        imgsz=resolved_imgsz,
        device=resolved_device,
    )

    test_report_dict: Optional[Dict[str, Any]] = None
    if evaluate_test_split and dataset_report.split_image_counts.get("test", 0) > 0:
        test_report = evaluate_yolo_model_on_split(
            weights_path=best_weights,
            dataset_yaml=resolved_yaml,
            split="test",
            imgsz=resolved_imgsz,
            device=resolved_device,
        )
        test_report.export_json(run_dir / "test_metrics.json")
        test_report_dict = test_report.to_dict()

    val_report.export_json(run_dir / "val_metrics.json")

    promoted_path: Optional[str] = None
    if promote_to is not None:
        copied = promote_best_weights(
            best_weights_path=best_weights,
            target_path=promote_to,
            overwrite=overwrite_weights,
        )
        promoted_path = str(copied)

    summary = {
        "completed_at": utc_timestamp_iso(),
        "run_dir": str(run_dir),
        "best_weights": str(best_weights),
        "promoted_weights": promoted_path,
        "hyperparameters": {
            "model_architecture": resolved_arch,
            "epochs": resolved_epochs,
            "batch": resolved_batch,
            "imgsz": resolved_imgsz,
            "patience": resolved_patience,
            "seed": resolved_seed,
            "device": resolved_device,
        },
        "dataset_summary": dataset_report.to_dict(),
        "validation_metrics": val_report.to_dict(),
        "test_metrics": test_report_dict,
    }
    (run_dir / "run_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and evaluate a lightweight CPU-compatible RoadSafe AI YOLO detector."
    )
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--dataset-yaml", type=Path, default=None)
    parser.add_argument("--model", type=str, default=None, help="Pretrained base checkpoint (e.g., yolov8n.pt)")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--skip-test-eval", action="store_true")
    parser.add_argument("--promote-to", type=Path, default=None)
    parser.add_argument("--overwrite-weights", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    summary = train_traffic_sign_detector(
        config_path=args.config,
        dataset_yaml=args.dataset_yaml,
        model_architecture=args.model,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        patience=args.patience,
        seed=args.seed,
        device=args.device,
        run_name=args.run_name,
        evaluate_test_split=not args.skip_test_eval,
        promote_to=args.promote_to,
        overwrite_weights=args.overwrite_weights,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
