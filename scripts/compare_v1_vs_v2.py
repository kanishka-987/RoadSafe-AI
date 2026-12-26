"""Rigorous before-and-after evaluation: YOLOv8n v1 vs v2 (plus imgsz & tiled boost).

Evaluates strictly on:
  1. Untouched real held-out test set (`data/traffic_signs/test`, 47 imgs, 53 boxes)
  2. Separate semi-synthetic foliage-occluded test set (`data/traffic_signs_v2/test_occluded_eval`, 39 imgs)
  3. Sample videos (`obstruction_tree_branches.mp4` & `obstruction_clear_unobstructed.mp4`)

Saves machine-readable results to `outputs/validation/v1_vs_v2_comparison.json`.
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np

from modules.detection import BoundingBox, TrafficSignDetector, compute_iou
from modules.detection.evaluation import evaluate_yolo_model_on_split


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_NAMES = {
    0: "sharp_curve",
    1: "steep_descent",
    2: "uneven_road",
    3: "speed_limit",
    4: "no_overtaking",
}


def _eval_detector_on_dir(
    detector: TrafficSignDetector,
    img_dir: Path,
    lbl_dir: Path,
    conf: float = 0.25,
    imgsz: int = 640,
    tiled: bool = False,
) -> Dict:
    imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS)
    tp, fp, fn = Counter(), Counter(), Counter()
    small_gt = small_tp = 0
    ms_list: List[float] = []

    for ip in imgs:
        bgr = cv2.imread(str(ip))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        gts = []
        lp = lbl_dir / f"{ip.stem}.txt"
        if lp.is_file():
            for line in lp.read_text(encoding="utf-8").splitlines():
                ps = line.split()
                if len(ps) == 5:
                    cid = int(ps[0])
                    xc, yc, bw, bh = map(float, ps[1:])
                    x1, y1 = max(0, int((xc - bw / 2) * w)), max(0, int((yc - bh / 2) * h))
                    x2, y2 = min(w, int((xc + bw / 2) * w)), min(h, int((yc + bh / 2) * h))
                    if x2 > x1 and y2 > y1:
                        is_sm = (bw * bh) < 0.01
                        if is_sm:
                            small_gt += 1
                        gts.append({"cid": cid, "box": BoundingBox(x1, y1, x2, y2, w, h), "small": is_sm, "m": False})

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t0 = time.perf_counter()
        res = detector.detect_image(rgb, image_id=ip.name, conf=conf, imgsz=imgsz, tiled=tiled)
        ms_list.append((time.perf_counter() - t0) * 1000.0)

        for d in res.detections:
            best_i, best_g = 0.0, -1
            for gi, g in enumerate(gts):
                if g["m"] or g["cid"] != d.class_id:
                    continue
                ov = compute_iou(d.bbox, g["box"])
                if ov > best_i:
                    best_i, best_g = ov, gi
            if best_g >= 0 and best_i >= 0.50:
                gts[best_g]["m"] = True
                tp[d.class_id] += 1
                if gts[best_g]["small"]:
                    small_tp += 1
            else:
                fp[d.class_id] += 1
        for g in gts:
            if not g["m"]:
                fn[g["cid"]] += 1

    tot_tp, tot_fp, tot_fn = sum(tp.values()), sum(fp.values()), sum(fn.values())
    p = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) else 0.0
    r = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    per_cls = {}
    for cid, cname in CLASS_NAMES.items():
        t, f_p, f_n = tp[cid], fp[cid], fn[cid]
        cp = t / (t + f_p) if (t + f_p) else 0.0
        cr = t / (t + f_n) if (t + f_n) else 0.0
        cf1 = 2 * cp * cr / (cp + cr) if (cp + cr) else 0.0
        per_cls[cname] = {"tp": t, "fp": f_p, "fn": f_n, "precision": round(cp, 4), "recall": round(cr, 4), "f1": round(cf1, 4)}

    return {
        "images": len(imgs),
        "tp": tot_tp,
        "fp": tot_fp,
        "fn": tot_fn,
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
        "small_object_tp": small_tp,
        "small_object_gt": small_gt,
        "small_object_recall": round(small_tp / max(1, small_gt), 4),
        "avg_latency_ms": round(float(np.mean(ms_list)), 1) if ms_list else 0.0,
        "per_class": per_cls,
    }


def _eval_video_frames(
    detector: TrafficSignDetector,
    video_path: Path,
    imgsz: int,
    tiled: bool,
    conf: float = 0.25,
) -> Dict:
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idxs = [int(total * f) for f in (0.20, 0.35, 0.50, 0.65, 0.80, 0.90)]
    hits = 0
    best_conf = 0.0
    for fidx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, frame = cap.read()
        if not ok:
            continue
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = detector.detect_image(rgb, conf=conf, imgsz=imgsz, tiled=tiled)
        if res.count > 0:
            hits += 1
            best_conf = max(best_conf, max(d.confidence for d in res.detections))
    cap.release()
    return {"frames_checked": len(idxs), "frames_with_detection": hits, "max_confidence": round(best_conf, 3)}


def main() -> int:
    v1_w = Path("models/weights/roadsafe_yolov8n_v1_baseline.pt")
    v2_w = Path("outputs/detection_runs/roadsafe_ie_yolov8n_v2_occluded/weights/best.pt")
    assert v1_w.is_file(), f"Missing baseline weights: {v1_w}"
    assert v2_w.is_file(), f"Missing v2 weights: {v2_w}"

    real_img_dir = Path("data/traffic_signs/test/images")
    real_lbl_dir = Path("data/traffic_signs/test/labels")
    occ_img_dir = Path("data/traffic_signs_v2/test_occluded_eval/images")
    occ_lbl_dir = Path("data/traffic_signs_v2/test_occluded_eval/labels")
    obs_vid = Path("data/sample/obstruction_analysis/obstruction_tree_branches.mp4")
    clr_vid = Path("data/sample/obstruction_analysis/obstruction_clear_unobstructed.mp4")

    det_v1 = TrafficSignDetector(weights_path=v1_w, confidence_threshold=0.25, image_size=640)
    det_v1.load_model()
    det_v2 = TrafficSignDetector(weights_path=v2_w, confidence_threshold=0.25, image_size=640)
    det_v2.load_model()

    # Ultralytics AP comparison on untouched real held-out test split
    ds_yaml = Path("data/traffic_signs/dataset.yaml")
    map_v1_416 = evaluate_yolo_model_on_split(v1_w, ds_yaml, split="test", imgsz=416, device="cpu").to_dict()
    map_v2_640 = evaluate_yolo_model_on_split(v2_w, ds_yaml, split="test", imgsz=640, device="cpu").to_dict()

    configs = [
        ("v1_baseline_416", det_v1, 416, False),
        ("v1_baseline_640", det_v1, 640, False),
        ("v2_occluded_640", det_v2, 640, False),
        ("v2_occluded_640_tiled", det_v2, 640, True),
    ]

    results: Dict[str, Dict] = {}
    for label, det, sz, tiled in configs:
        print(f"Evaluating {label}...")
        results[label] = {
            "real_test_conf_025": _eval_detector_on_dir(det, real_img_dir, real_lbl_dir, conf=0.25, imgsz=sz, tiled=tiled),
            "occluded_test_conf_025": _eval_detector_on_dir(det, occ_img_dir, occ_lbl_dir, conf=0.25, imgsz=sz, tiled=tiled),
            "video_tree_branches": _eval_video_frames(det, obs_vid, imgsz=sz, tiled=tiled, conf=0.25),
            "video_clear_control": _eval_video_frames(det, clr_vid, imgsz=sz, tiled=tiled, conf=0.25),
        }

    payload = {
        "ultralytics_map_v1_test_416": map_v1_416,
        "ultralytics_map_v2_test_640": map_v2_640,
        "comparisons": results,
    }
    out_path = Path("outputs/validation/v1_vs_v2_comparison.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
