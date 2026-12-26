"""Comprehensive tests for Module 2 traffic-sign detection engine."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from typing import Any, List, Sequence

import numpy as np
import pytest
from PIL import Image

from config.settings import AppSettings
from modules.detection import (
    BoundingBox,
    GroundTruthBox,
    IncompatibleModelError,
    InvalidImageError,
    ModelNotFoundError,
    TrafficSignDetector,
    clip_bbox,
    compute_iou,
    draw_detections,
    evaluate_predictions_vs_ground_truth,
    export_annotated_image,
    export_batch_results_csv,
    export_batch_results_json,
    load_class_alias_map,
    load_detection_config,
    validate_model_compatibility,
)
from modules.detection.dataset_prep import (
    convert_coco_json_to_yolo,
    convert_voc_xml_to_yolo,
    ensure_dataset_structure,
    remap_yolo_label_file,
    split_dataset_leakage_free,
    validate_yolo_dataset,
)
from modules.detection.trainer import promote_best_weights, train_traffic_sign_detector


class _FakeBoxes:
    """Minimal Ultralytics `Boxes` interface double for unit testing."""

    def __init__(self, xyxy: List[List[float]], conf: List[float], cls_ids: List[int]) -> None:
        self.xyxy = np.asarray(xyxy, dtype=np.float32)
        self.conf = np.asarray(conf, dtype=np.float32)
        self.cls = np.asarray(cls_ids, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.xyxy)


class _FakeResult:
    def __init__(self, boxes: _FakeBoxes) -> None:
        self.boxes = boxes


class _FakeYOLOModel:
    """Minimal Ultralytics `YOLO` model double for deterministic pipeline tests."""

    def __init__(
        self,
        names: dict,
        boxes_xyxy: List[List[float]] | None = None,
        confs: List[float] | None = None,
        cls_ids: List[int] | None = None,
        task: str = "detect",
    ) -> None:
        self.names = names
        self.task = task
        self._xyxy = boxes_xyxy or []
        self._confs = confs or []
        self._cls = cls_ids or []
        self.last_predict_kwargs: dict = {}

    def predict(self, **kwargs: Any) -> List[_FakeResult]:
        self.last_predict_kwargs = kwargs
        return [_FakeResult(_FakeBoxes(self._xyxy, self._confs, self._cls))]


def _make_dummy_weights(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"FAKE_PT_HEADER_FOR_UNIT_TEST_ONLY")
    return path


def _make_image_bytes(width: int = 200, height: int = 120) -> bytes:
    img = Image.new("RGB", (width, height), color=(120, 140, 160))
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_detection_config_loads_and_supports_extensibility() -> None:
    cfg = load_detection_config()
    assert 8 <= cfg.num_classes <= 12
    assert len(cfg.classes) + len(cfg.extended_classes) >= 24
    assert cfg.validate() == []
    assert cfg.class_by_code("sharp_curve") is not None
    assert cfg.class_by_code("no_entry") is not None
    assert cfg.model.device == "cpu"


def test_class_alias_mapping_loads() -> None:
    mapping_path = (
        Path(__file__).resolve().parent.parent
        / "models"
        / "model_config"
        / "class_mapping.example.yaml"
    )
    aliases = load_class_alias_map(mapping_path)
    assert aliases["warning--curve-left--g1"] == "sharp_curve"
    assert aliases["speed 60"] == "speed_limit"
    assert aliases["regulatory--no-entry--g1"] == "no_entry"


def test_missing_weights_raises_model_not_found(isolated_settings: AppSettings) -> None:
    cfg = load_detection_config()
    detector = TrafficSignDetector(
        weights_path=isolated_settings.model_weights_dir / "absent.pt",
        config_path=cfg.config_path,
        app_settings=isolated_settings,
    )
    status = detector.get_status()
    assert status["weights_exists"] is False
    assert status["model_loaded"] is False
    assert status["device"] == "cpu"

    with pytest.raises(ModelNotFoundError):
        detector.load_model()


def test_generic_coco_model_is_rejected(isolated_settings: AppSettings) -> None:
    cfg = load_detection_config()
    coco_names = {
        0: "person",
        1: "bicycle",
        2: "car",
        3: "motorcycle",
        4: "airplane",
        5: "bus",
        6: "dog",
    }
    ok, msg, _ = validate_model_compatibility(coco_names, cfg, model_task="detect")
    assert ok is False
    assert "COCO" in msg

    weights = _make_dummy_weights(isolated_settings.model_weights_dir / "yolov8n_coco.pt")
    detector = TrafficSignDetector(
        weights_path=weights,
        config_path=cfg.config_path,
        app_settings=isolated_settings,
        model_loader=lambda _p: _FakeYOLOModel(names=coco_names),
    )
    with pytest.raises(IncompatibleModelError, match="COCO"):
        detector.load_model()


def test_non_detect_task_and_empty_weights_rejected(isolated_settings: AppSettings) -> None:
    cfg = load_detection_config()
    empty_pt = isolated_settings.model_weights_dir / "empty.pt"
    empty_pt.parent.mkdir(parents=True, exist_ok=True)
    empty_pt.write_bytes(b"")

    detector_empty = TrafficSignDetector(
        weights_path=empty_pt, config_path=cfg.config_path, app_settings=isolated_settings
    )
    with pytest.raises(IncompatibleModelError, match="empty"):
        detector_empty.load_model()

    valid_file = _make_dummy_weights(isolated_settings.model_weights_dir / "cls.pt")
    detector_cls = TrafficSignDetector(
        weights_path=valid_file,
        config_path=cfg.config_path,
        app_settings=isolated_settings,
        model_loader=lambda _p: _FakeYOLOModel(names=cfg.class_names_map(), task="classify"),
    )
    with pytest.raises(IncompatibleModelError, match="task"):
        detector_cls.load_model()


def test_single_and_batch_inference_clamping_filtering_and_exports(
    tmp_path: Path, isolated_settings: AppSettings
) -> None:
    cfg = load_detection_config()
    weights = _make_dummy_weights(isolated_settings.model_weights_dir / "signs.pt")
    # Include: valid box, out-of-bounds box, low-confidence box, small object, degenerate box
    fake_model = _FakeYOLOModel(
        names=cfg.class_names_map(),
        boxes_xyxy=[
            [10, 15, 70, 75],       # valid high conf (60x60=3600 / 24000 = 0.15)
            [-12, -5, 250, 140],    # clamped to [0,0,200,120]
            [20, 20, 50, 50],       # filtered out by conf=0.40
            [100, 50, 110, 60],     # small object (10x10=100 / 24000 = 0.00416 < 0.01)
            [50, 50, 50, 80],       # degenerate width -> discarded with warning
        ],
        confs=[0.91, 0.72, 0.25, 0.64, 0.88],
        cls_ids=[10, 0, 6, 9, 7],   # no_entry, sharp_curve, pedestrian, speed_limit, school
    )
    detector = TrafficSignDetector(
        weights_path=weights,
        config_path=cfg.config_path,
        device="cpu",
        confidence_threshold=0.40,
        iou_threshold=0.45,
        image_size=640,
        app_settings=isolated_settings,
        model_loader=lambda _p: fake_model,
    )

    img_bytes = _make_image_bytes(200, 120)
    result = detector.detect_image(img_bytes, image_id="frame_001.png")

    assert fake_model.last_predict_kwargs["device"] == "cpu"
    assert fake_model.last_predict_kwargs["iou"] == pytest.approx(0.45)
    assert result.count == 3  # low-conf & degenerate removed
    assert result.small_object_count() == 1
    assert result.detections[0].class_name == "No Entry"
    assert result.detections[0].confidence == pytest.approx(0.91)
    assert result.detections[1].bbox.as_xyxy() == (0, 0, 200, 120)
    assert result.detections[2].bbox.is_small_object is True
    assert any("degenerate" in w.lower() for w in result.warnings)

    # Confidence post-filter helper
    strict = result.filter_by_confidence(0.80)
    assert strict.count == 1

    # Exports
    json_path = result.export_json(tmp_path / "out.json")
    csv_path = result.export_csv(tmp_path / "out.csv")
    assert json.loads(json_path.read_text(encoding="utf-8"))["detection_count"] == 3
    assert "No Entry" in csv_path.read_text(encoding="utf-8")

    annotated = draw_detections(img_bytes, result)
    assert annotated.size == (200, 120)
    saved_img = export_annotated_image(img_bytes, result, tmp_path / "annotated.png")
    assert saved_img.is_file()

    # Batch inference + batch export
    batch = detector.detect_batch(
        [img_bytes, np.zeros((120, 200, 3), dtype=np.uint8)],
        image_ids=["img_a.png", "img_b.png"],
    )
    assert len(batch) == 2
    batch_json = export_batch_results_json(batch, tmp_path / "batch.json")
    batch_csv = export_batch_results_csv(batch, tmp_path / "batch.csv")
    assert json.loads(batch_json.read_text(encoding="utf-8"))["image_count"] == 2
    assert batch_csv.is_file()


def test_invalid_and_empty_image_inputs_fail_safely(isolated_settings: AppSettings) -> None:
    cfg = load_detection_config()
    weights = _make_dummy_weights(isolated_settings.model_weights_dir / "signs.pt")
    detector = TrafficSignDetector(
        weights_path=weights,
        config_path=cfg.config_path,
        app_settings=isolated_settings,
        model_loader=lambda _p: _FakeYOLOModel(names=cfg.class_names_map()),
    )

    with pytest.raises(InvalidImageError):
        detector.detect_image(b"")
    with pytest.raises(InvalidImageError):
        detector.detect_image(b"not an image")
    with pytest.raises(InvalidImageError):
        detector.detect_image(np.array([], dtype=np.uint8))
    with pytest.raises(InvalidImageError):
        detector.detect_image(isolated_settings.project_root / "missing.jpg")


def test_bbox_clipping_and_iou_and_evaluation() -> None:
    assert clip_bbox(10, 10, 10, 50, 100, 100) is None
    clipped = clip_bbox(-5, 2, 120, 99, 100, 100)
    assert clipped is not None
    assert clipped.as_xyxy() == (0, 2, 100, 99)

    gt_big = GroundTruthBox(
        image_id="img1",
        class_id=10,
        class_name="No Entry",
        bbox=BoundingBox(10, 10, 60, 60, 200, 200),
    )
    gt_small = GroundTruthBox(
        image_id="img1",
        class_id=9,
        class_name="Speed Limit",
        bbox=BoundingBox(100, 100, 112, 112, 200, 200),  # 144/40000 = 0.0036 < 0.01
    )
    assert gt_small.bbox.is_small_object is True
    assert compute_iou(gt_big.bbox, gt_big.bbox) == pytest.approx(1.0)
    assert compute_iou(gt_big.bbox, gt_small.bbox) == pytest.approx(0.0)

    empty_eval = evaluate_predictions_vs_ground_truth([], [])
    assert empty_eval.precision is None
    assert empty_eval.map50 is None


def test_dataset_converters_leakage_free_split_and_validation(tmp_path: Path) -> None:
    cfg = load_detection_config()
    code_to_id = cfg.code_to_id_map()
    aliases = {"stop_or_no_entry": "no_entry"}

    # VOC XML conversion
    voc_xml = tmp_path / "sample.xml"
    voc_xml.write_text(
        """<annotation>
          <size><width>100</width><height>100</height></size>
          <object><name>sharp_curve</name><bndbox><xmin>10</xmin><ymin>20</ymin><xmax>50</xmax><ymax>60</ymax></bndbox></object>
          <object><name>unknown_sign</name><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>10</xmax><ymax>10</ymax></bndbox></object>
        </annotation>""",
        encoding="utf-8",
    )
    voc_lines, voc_unmapped = convert_voc_xml_to_yolo(voc_xml, code_to_id, aliases)
    assert len(voc_lines) == 1
    assert voc_lines[0].startswith("0 ")
    assert voc_unmapped["unknown_sign"] == 1

    # COCO JSON conversion
    coco_json = tmp_path / "coco.json"
    coco_json.write_text(
        json.dumps(
            {
                "images": [{"id": 1, "file_name": "road1.jpg", "width": 200, "height": 100}],
                "categories": [{"id": 5, "name": "stop_or_no_entry"}],
                "annotations": [{"id": 1, "image_id": 1, "category_id": 5, "bbox": [20, 10, 40, 20]}],
            }
        ),
        encoding="utf-8",
    )
    n_files, n_boxes, _ = convert_coco_json_to_yolo(
        coco_json, tmp_path / "coco_labels", code_to_id, aliases
    )
    assert (n_files, n_boxes) == (1, 1)

    # YOLO label remapping
    src_lbl = tmp_path / "src.txt"
    src_lbl.write_text("7 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    mapped, unmapped_y, errs = remap_yolo_label_file(
        src_lbl, {7: "stop_or_no_entry"}, code_to_id, aliases
    )
    assert len(mapped) == 1 and mapped[0].startswith("10 ")
    assert not unmapped_y and not errs

    # Create 6 distinct images + 1 exact duplicate to verify dedup & zero leakage
    src_imgs = tmp_path / "raw_imgs"
    src_lbls = tmp_path / "raw_lbls"
    src_imgs.mkdir()
    src_lbls.mkdir()
    for i in range(6):
        img = Image.new("RGB", (64, 64), color=(i * 40, 50, 100))
        img.save(src_imgs / f"seq{i}_img.png")
        (src_lbls / f"seq{i}_img.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    # Duplicate content of image 0 under a different filename
    (src_imgs / "duplicate_copy.png").write_bytes((src_imgs / "seq0_img.png").read_bytes())

    ds_root = tmp_path / "traffic_signs"
    manifest = ensure_dataset_structure(dataset_root=ds_root, detection_config=cfg)
    split_report = split_dataset_leakage_free(
        images_dir=src_imgs,
        labels_dir=src_lbls,
        dataset_root=ds_root,
        train_ratio=0.66,
        val_ratio=0.17,
        test_ratio=0.17,
        seed=42,
    )
    assert split_report.duplicate_hashes_removed == 1
    assert split_report.total_images == 6

    val_report = validate_yolo_dataset(dataset_yaml=manifest)
    assert val_report.has_leakage is False
    assert val_report.total_images == 6
    assert val_report.total_boxes == 6

    # Intentionally inject cross-split duplicate to prove leakage detector catches it
    leaked_src = next((ds_root / "train" / "images").iterdir())
    (ds_root / "test" / "images" / "leaked_clone.png").write_bytes(leaked_src.read_bytes())
    leaked_report = validate_yolo_dataset(dataset_yaml=manifest)
    assert leaked_report.has_leakage is True


def test_trainer_safeguards_empty_dataset_and_no_silent_overwrite(
    tmp_path: Path, isolated_settings: AppSettings
) -> None:
    cfg = load_detection_config()
    empty_ds = tmp_path / "empty_ds"
    manifest = ensure_dataset_structure(dataset_root=empty_ds, detection_config=cfg)
    with pytest.raises(ValueError, match="no training images"):
        train_traffic_sign_detector(
            config_path=cfg.config_path,
            dataset_yaml=manifest,
            epochs=1,
            app_settings=isolated_settings,
        )

    best_src = tmp_path / "best.pt"
    best_src.write_bytes(b"NEW_WEIGHTS")
    existing_dst = tmp_path / "weights" / "roadsafe_yolov8n.pt"
    existing_dst.parent.mkdir(parents=True)
    existing_dst.write_bytes(b"EXISTING_BEST")

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        promote_best_weights(best_src, existing_dst, overwrite=False)
    assert existing_dst.read_bytes() == b"EXISTING_BEST"

    promote_best_weights(best_src, existing_dst, overwrite=True)
    assert existing_dst.read_bytes() == b"NEW_WEIGHTS"
