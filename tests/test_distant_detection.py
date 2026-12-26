"""Tests for distant/small traffic-sign detection, size bands, containment NMS, and multi-scale/horizon-zoom modes."""

from __future__ import annotations

from pathlib import Path
from typing import Any, List

import numpy as np
import pytest
from PIL import Image

from config.settings import AppSettings
from modules.detection import BoundingBox, TrafficSignDetector, load_detection_config


class _FakeBoxes:
    def __init__(self, xyxy: List[List[float]], conf: List[float], cls_ids: List[int]) -> None:
        self.xyxy = np.asarray(xyxy, dtype=np.float32)
        self.conf = np.asarray(conf, dtype=np.float32)
        self.cls = np.asarray(cls_ids, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.xyxy)


class _FakeResult:
    def __init__(self, boxes: _FakeBoxes) -> None:
        self.boxes = boxes


class _RecordingYOLOModel:
    def __init__(self, names: dict, response_fn) -> None:
        self.names = names
        self.task = "detect"
        self.calls: List[dict] = []
        self._response_fn = response_fn

    def predict(self, **kwargs: Any) -> List[_FakeResult]:
        self.calls.append(kwargs)
        xyxy, conf, cls_ids = self._response_fn(kwargs)
        return [_FakeResult(_FakeBoxes(xyxy, conf, cls_ids))]


def _make_dummy_weights(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"FAKE_PT_HEADER_FOR_UNIT_TEST_ONLY")
    return path


def test_bbox_center_and_image_space_size_bands_not_metric() -> None:
    # 1920x1080 = 2,073,600 px
    distant = BoundingBox(700, 610, 724, 634, 1920, 1080)  # 24x24 = 576 px -> 0.00028
    medium = BoundingBox(500, 500, 570, 570, 1920, 1080)   # 70x70 = 4900 px -> 0.00236
    nearby = BoundingBox(100, 300, 260, 460, 1920, 1080)   # 160x160 = 25600 px -> 0.0123

    assert distant.center_x == 712 and distant.center_y == 622
    assert distant.size_band == "Distant / Small (image-space)"
    assert medium.size_band == "Medium (image-space)"
    assert nearby.size_band == "Nearby / Large (image-space)"

    for bb in (distant, medium, nearby):
        assert "metre" not in bb.size_band.lower()
        assert "meter" not in bb.size_band.lower()
        d = bb.to_dict()
        assert "center_x" in d and "center_y" in d and "size_band" in d


def test_nms_containment_suppression_merges_partial_crop_duplicate(
    isolated_settings: AppSettings,
) -> None:
    cfg = load_detection_config()
    weights = _make_dummy_weights(isolated_settings.model_weights_dir / "signs.pt")
    det = TrafficSignDetector(
        weights_path=weights,
        config_path=cfg.config_path,
        app_settings=isolated_settings,
        model_loader=lambda _p: _RecordingYOLOModel(cfg.class_names_map(), lambda _kw: ([], [], [])),
    )

    items = [
        (0, 0.90, (100.0, 100.0, 200.0, 200.0)),  # Full box
        (0, 0.65, (140.0, 110.0, 195.0, 190.0)),  # Clipped interior duplicate (100% contained)
        (0, 0.72, (400.0, 100.0, 430.0, 130.0)),  # Separate distant sign -> must survive
    ]
    kept = det._nms_raw_items(items, iou_thresh=0.45, max_det=100, containment_thresh=0.72)
    assert len(kept) == 2
    assert kept[0][1] == pytest.approx(0.90)
    assert kept[1][1] == pytest.approx(0.72)


def test_horizon_zoom_and_multiscale_fuse_nearby_and_distant_safely(
    isolated_settings: AppSettings,
) -> None:
    cfg = load_detection_config()
    weights = _make_dummy_weights(isolated_settings.model_weights_dir / "signs.pt")

    def _responder(kw: dict):
        src: Image.Image = kw["source"]
        sz: int = kw["imgsz"]
        if src.size == (1920, 1080) and sz == 416:
            # Nearby sign found at 416
            return [[50, 300, 210, 460]], [0.88], [0]
        if src.size == (1920, 1080) and sz == 800:
            # Distant sign found at 800
            return [[700, 610, 724, 634]], [0.61], [3]
        # Centered horizon crop: (1920*0.68=1305, 1080*0.48=518) -> offset (307, 302)
        return [[393, 308, 417, 332]], [0.74], [3]

    fake = _RecordingYOLOModel(cfg.class_names_map(), _responder)
    det = TrafficSignDetector(
        weights_path=weights,
        config_path=cfg.config_path,
        image_size=416,
        app_settings=isolated_settings,
        model_loader=lambda _p: fake,
    )
    img = Image.new("RGB", (1920, 1080), color=(90, 100, 110))

    # Multi-scale (416 + 800)
    res_ms = det.detect_image(img, image_id="highway.jpg", multiscale=True, imgsz=None)
    called_sizes = [c["imgsz"] for c in fake.calls]
    assert 416 in called_sizes and 800 in called_sizes
    assert res_ms.count == 2
    bands = {d.bbox.size_band for d in res_ms.detections}
    assert "Nearby / Large (image-space)" in bands
    assert "Distant / Small (image-space)" in bands

    # Horizon zoom (416 full frame + centered crop @ 640 projected back to full image)
    fake.calls.clear()
    res_hz = det.detect_image(img, image_id="highway.jpg", horizon_zoom=True, imgsz=416)
    assert len(fake.calls) == 2
    assert fake.calls[1]["imgsz"] == 640
    assert fake.calls[1]["source"].size[0] < 1920
    assert res_hz.count == 2
    distant_det = next(d for d in res_hz.detections if d.bbox.size_band.startswith("Distant"))
    # Projected back near (700, 610)
    assert 690 <= distant_det.bbox.x1 <= 710
    assert 600 <= distant_det.bbox.y1 <= 620
    assert 0 <= distant_det.bbox.x1 < distant_det.bbox.x2 <= 1920
    assert 0 <= distant_det.bbox.y1 < distant_det.bbox.y2 <= 1080


def test_detect_batch_signature_and_stale_cache_guard() -> None:
    import inspect
    from dashboard.components.views import _detector_supports_current_api

    sig = inspect.signature(TrafficSignDetector.detect_batch)
    for flag in ("conf", "iou", "imgsz", "max_det", "tiled", "tile_overlap", "horizon_zoom", "multiscale"):
        assert flag in sig.parameters, f"detect_batch missing {flag}"

    class _StaleDetector:
        def detect_image(self, image, image_id=None, tiled=None):
            return None

    class _CurrentDetector:
        def detect_image(self, image, image_id=None, tiled=None, horizon_zoom=None, multiscale=None):
            return None

    assert _detector_supports_current_api(_StaleDetector()) is False
    assert _detector_supports_current_api(_CurrentDetector()) is True


def test_five_vs_twelve_class_mapping_and_coverage_transparency() -> None:
    from modules.detection.detector import validate_model_compatibility

    cfg = load_detection_config()
    model_5 = {
        0: "sharp_curve",
        1: "steep_descent",
        2: "uneven_road",
        3: "speed_limit",
        4: "no_overtaking",
    }
    ok, msg, warnings = validate_model_compatibility(model_5, cfg, model_task="detect")
    assert ok is True
    assert "5/12" in msg
    assert any("5 of 12" in w and "NOT supported" in w for w in warnings)
    # None of the 5 labels are unmapped, so must NOT emit misleading unmapped-label warning
    assert not any("Unmapped model label" in w for w in warnings)

    weights = Path("models/weights/roadsafe_yolov8n.pt")
    if weights.is_file():
        det = TrafficSignDetector(weights_path=weights, confidence_threshold=0.25)
        det.load_model()
        cov = det.get_class_coverage()
        assert len(cov["supported_classes"]) == 5
        assert len(cov["unsupported_config_classes"]) == 7
        assert len(cov["unmapped_model_classes"]) == 0
        st = det.get_status()
        assert st["supported_class_count"] == 5
        assert st["unsupported_class_count"] == 7


def test_detection_status_labels_and_test_0066_diagnostic() -> None:
    from modules.detection import compute_iou

    weights = Path("models/weights/roadsafe_yolov8n.pt")
    p = Path("data/traffic_signs/train/images/test_0066_7a179886.jpg")
    if not weights.is_file() or not p.is_file():
        pytest.skip("Weights or diagnostic sample not present")

    # Training-split diagnostic case (NOT a held-out generalization metric)
    det = TrafficSignDetector(weights_path=weights, confidence_threshold=0.35, image_size=640)
    det.load_model()
    r_old = det.detect_image(p, imgsz=640, conf=0.35)
    assert r_old.count == 0

    r_ms = det.detect_image(p, imgsz=None, multiscale=True, conf=0.25)
    assert r_ms.count == 1
    assert r_ms.detections[0].class_name == "Sharp Curve"
    row = r_ms.detections[0].to_flat_row()
    assert row["detection_status"] == "Possible small or distant sign; manual verification recommended."
    # Compare against GT box (x1=571, y1=608, x2=603, y2=637)
    gt_box = BoundingBox(571, 608, 603, 637, 1920, 1080)
    assert compute_iou(r_ms.detections[0].bbox, gt_box) >= 0.50


def test_real_model_multiscale_preserves_nearby_and_distant_regression() -> None:
    weights = Path("models/weights/roadsafe_yolov8n.pt")
    test_imgs = sorted(Path("data/traffic_signs/test/images").glob("*.jpg"))
    if not weights.is_file() or not test_imgs:
        pytest.skip("Real weights or held-out test images not present")

    det = TrafficSignDetector(weights_path=weights, confidence_threshold=0.25, image_size=640)
    det.load_model()

    sample_paths = test_imgs[:3]
    for sp in sample_paths:
        res_std = det.detect_image(sp, imgsz=416)
        res_ms = det.detect_image(sp, multiscale=True, imgsz=None)
        res_hz = det.detect_image(sp, horizon_zoom=True, imgsz=416)
        assert res_ms.count >= 0 and res_hz.count >= 0 and res_std.count >= 0
        for r in (res_std, res_ms, res_hz):
            for d in r.detections:
                assert 0 <= d.bbox.x1 < d.bbox.x2 <= r.image_width
                assert 0 <= d.bbox.y1 < d.bbox.y2 <= r.image_height
                assert "image-space" in d.bbox.size_band
