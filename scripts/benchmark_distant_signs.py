"""Comprehensive before-and-after distant/medium/nearby sign detection benchmark.

Buckets (image-space area_ratio on real 1920x1080 held-out test split, NOT metres):
  - distant : area_ratio < 0.0015  (26 GT boxes, ~18x16 px to ~55x55 px)
  - medium  : 0.0015 <= area_ratio < 0.0040  (19 GT boxes)
  - nearby  : area_ratio >= 0.0040  (8 GT boxes, up to 206x199 px)

Saves results to `outputs/validation/distant_sign_benchmark.json`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np

from modules.detection import BoundingBox, TrafficSignDetector, compute_iou


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _bucket_of(area_ratio: float) -> str:
    if area_ratio < 0.0015:
        return "distant"
    if area_ratio < 0.0040:
        return "medium"
    return "nearby"


def _eval_config(
    det: TrafficSignDetector,
    img_dir: Path,
    lbl_dir: Path,
    imgsz: int,
    conf: float = 0.25,
    horizon_zoom: bool = False,
    tiled: bool = False,
) -> Dict:
    imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS)
    b_gt = {"distant": 0, "medium": 0, "nearby": 0}
    b_tp = {"distant": 0, "medium": 0, "nearby": 0}
    b_fp = {"distant": 0, "medium": 0, "nearby": 0}
    ms_list: List[float] = []

    for ip in imgs:
        bgr = cv2.imread(str(ip))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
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
                        bk = _bucket_of(bw * bh)
                        b_gt[bk] += 1
                        gts.append({"cid": cid, "box": BoundingBox(x1, y1, x2, y2, w, h), "bucket": bk, "m": False})

        t0 = time.perf_counter()
        res = det.detect_image(rgb, image_id=ip.name, conf=conf, imgsz=imgsz, horizon_zoom=horizon_zoom, tiled=tiled)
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
                b_tp[gts[best_g]["bucket"]] += 1
            else:
                b_fp[_bucket_of(d.bbox.area_ratio)] += 1

    tp = sum(b_tp.values())
    fp = sum(b_fp.values())
    fn = sum(b_gt.values()) - tp
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
        "avg_ms": round(float(np.mean(ms_list)), 1),
        "buckets": {
            bk: {
                "gt": b_gt[bk],
                "tp": b_tp[bk],
                "fp": b_fp[bk],
                "fn": b_gt[bk] - b_tp[bk],
                "recall": round(b_tp[bk] / max(1, b_gt[bk]), 4),
            }
            for bk in ("distant", "medium", "nearby")
        },
    }


def _eval_video(det: TrafficSignDetector, vpath: Path, imgsz: int, horizon_zoom: bool, tiled: bool) -> Dict:
    cap = cv2.VideoCapture(str(vpath))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idxs = [int(total * f) for f in (0.15, 0.30, 0.45, 0.60, 0.75, 0.90)]
    hits = 0
    total_dets = 0
    for fidx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, frame = cap.read()
        if not ok:
            continue
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = det.detect_image(rgb, conf=0.25, imgsz=imgsz, horizon_zoom=horizon_zoom, tiled=tiled)
        if res.count > 0:
            hits += 1
            total_dets += res.count
    cap.release()
    return {"frames_checked": len(idxs), "frames_with_detection": hits, "total_detections": total_dets}


def main() -> int:
    img_dir = Path("data/traffic_signs/test/images")
    lbl_dir = Path("data/traffic_signs/test/labels")
    vid_dist = Path("data/sample/traffic_sign_detection/sign_detection_small_distant.mp4")
    vid_multi = Path("data/sample/traffic_sign_detection/sign_detection_multiple_signs.mp4")

    det_v1 = TrafficSignDetector(weights_path=Path("models/weights/roadsafe_yolov8n_v1_baseline.pt"), confidence_threshold=0.25, image_size=640)
    det_v1.load_model()
    det_v2 = TrafficSignDetector(weights_path=Path("models/weights/roadsafe_yolov8n.pt"), confidence_threshold=0.25, image_size=640)
    det_v2.load_model()

    matrix = [
        ("v1_416_standard", det_v1, 416, False, False),
        ("v2_640_standard", det_v2, 640, False, False),
        ("v2_640_horizon_zoom", det_v2, 640, True, False),
        ("v2_800_standard", det_v2, 800, False, False),
        ("v2_960_standard", det_v2, 960, False, False),
        ("v2_640_smart_tiled", det_v2, 640, False, True),
    ]

    results = {}
    for name, det, sz, hz, tl in matrix:
        print(f"Benchmarking {name}...")
        res = _eval_config(det, img_dir, lbl_dir, imgsz=sz, conf=0.25, horizon_zoom=hz, tiled=tl)
        res["video_small_distant"] = _eval_video(det, vid_dist, sz, hz, tl)
        res["video_multiple_signs"] = _eval_video(det, vid_multi, sz, hz, tl)
        results[name] = res
        bk = res["buckets"]
        print(
            f"  P={res['precision']:.3f} R={res['recall']:.3f} F1={res['f1']:.3f} "
            f"| dist={bk['distant']['tp']}/{bk['distant']['gt']} ({bk['distant']['recall']:.2f}) "
            f"med={bk['medium']['tp']}/{bk['medium']['gt']} ({bk['medium']['recall']:.2f}) "
            f"near={bk['nearby']['tp']}/{bk['nearby']['gt']} ({bk['nearby']['recall']:.2f}) "
            f"| FP={res['fp']} | {res['avg_ms']}ms"
        )

    out_p = Path("outputs/validation/distant_sign_benchmark.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
