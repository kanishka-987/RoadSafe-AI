"""Controlled confidence-threshold & preprocessing evaluation on held-out test split."""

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
from PIL import Image

from modules.detection import BoundingBox, TrafficSignDetector, compute_iou

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _bucket(ar: float) -> str:
    return "distant" if ar < 0.0015 else ("medium" if ar < 0.0040 else "nearby")


def _gentle_clahe(pil_img: Image.Image) -> Image.Image:
    rgb = np.asarray(pil_img)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    l2 = clahe.apply(l)
    merged = cv2.cvtColor(cv2.merge((l2, a, b)), cv2.COLOR_LAB2RGB)
    return Image.fromarray(merged)


def _eval(
    det: TrafficSignDetector,
    imgs: List[Path],
    lbl_dir: Path,
    conf: float,
    imgsz: int | None,
    multiscale: bool = False,
    horizon_zoom: bool = False,
    tiled: bool = False,
    use_clahe: bool = False,
) -> Dict:
    b_gt = {"distant": 0, "medium": 0, "nearby": 0}
    b_tp = {"distant": 0, "medium": 0, "nearby": 0}
    b_fp = {"distant": 0, "medium": 0, "nearby": 0}
    ms_list: List[float] = []

    for ip in imgs:
        pil_img = Image.open(ip).convert("RGB")
        if use_clahe:
            pil_img = _gentle_clahe(pil_img)
        w, h = pil_img.size
        gts = []
        lp = lbl_dir / f"{ip.stem}.txt"
        if lp.is_file():
            for ln in lp.read_text(encoding="utf-8").splitlines():
                ps = ln.split()
                if len(ps) == 5:
                    cid = int(ps[0])
                    xc, yc, bw, bh = map(float, ps[1:])
                    x1, y1 = max(0, int((xc - bw / 2) * w)), max(0, int((yc - bh / 2) * h))
                    x2, y2 = min(w, int((xc + bw / 2) * w)), min(h, int((yc + bh / 2) * h))
                    if x2 > x1 and y2 > y1:
                        bk = _bucket(bw * bh)
                        b_gt[bk] += 1
                        gts.append({"cid": cid, "box": BoundingBox(x1, y1, x2, y2, w, h), "bk": bk, "m": False})

        t0 = time.perf_counter()
        res = det.detect_image(
            pil_img, image_id=ip.name, conf=conf, imgsz=imgsz,
            multiscale=multiscale, horizon_zoom=horizon_zoom, tiled=tiled,
        )
        ms_list.append((time.perf_counter() - t0) * 1000.0)

        for d in res.detections:
            bi, bg = 0.0, -1
            for gi, g in enumerate(gts):
                if g["m"] or g["cid"] != d.class_id:
                    continue
                ov = compute_iou(d.bbox, g["box"])
                if ov > bi:
                    bi, bg = ov, gi
            if bg >= 0 and bi >= 0.50:
                gts[bg]["m"] = True
                b_tp[gts[bg]["bk"]] += 1
            else:
                b_fp[_bucket(d.bbox.area_ratio)] += 1

    tp, fp = sum(b_tp.values()), sum(b_fp.values())
    fn = sum(b_gt.values()) - tp
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4),
        "avg_ms": round(float(np.mean(ms_list)), 1),
        "buckets": {
            bk: {"gt": b_gt[bk], "tp": b_tp[bk], "fp": b_fp[bk], "recall": round(b_tp[bk] / max(1, b_gt[bk]), 4)}
            for bk in ("distant", "medium", "nearby")
        },
    }


def main() -> int:
    img_dir = Path("data/traffic_signs/test/images")
    lbl_dir = Path("data/traffic_signs/test/labels")
    imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS)

    det = TrafficSignDetector(weights_path=Path("models/weights/roadsafe_yolov8n.pt"), confidence_threshold=0.25, image_size=640)
    det.load_model()

    # Run once with base thresholds to keep wall-clock short & crisp
    matrix = [
        ("std_640_c35", dict(conf=0.35, imgsz=640)),
        ("std_640_c30", dict(conf=0.30, imgsz=640)),
        ("std_640_c25", dict(conf=0.25, imgsz=640)),
        ("ms_416_800_c35", dict(conf=0.35, imgsz=None, multiscale=True)),
        ("ms_416_800_c30", dict(conf=0.30, imgsz=None, multiscale=True)),
        ("ms_416_800_c25", dict(conf=0.25, imgsz=None, multiscale=True)),
        ("ms_416_800_c25_clahe", dict(conf=0.25, imgsz=None, multiscale=True, use_clahe=True)),
        ("hz_416_c30", dict(conf=0.30, imgsz=416, horizon_zoom=True)),
        ("hz_416_c25", dict(conf=0.25, imgsz=416, horizon_zoom=True)),
        ("tiled_640_c30", dict(conf=0.30, imgsz=640, tiled=True)),
        ("tiled_640_c25", dict(conf=0.25, imgsz=640, tiled=True)),
    ]

    results = {}
    for name, kw in matrix:
        r = _eval(det, imgs, lbl_dir, **kw)
        results[name] = r
        bk = r["buckets"]
        print(
            f"{name:22s} P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.3f} "
            f"| D={bk['distant']['tp']}/{bk['distant']['gt']}({bk['distant']['recall']:.2f}) "
            f"M={bk['medium']['tp']}/{bk['medium']['gt']}({bk['medium']['recall']:.2f}) "
            f"N={bk['nearby']['tp']}/{bk['nearby']['gt']}({bk['nearby']['recall']:.2f}) "
            f"| FP={r['fp']:2d} | {r['avg_ms']:5.1f}ms"
        )

    out_p = Path("outputs/validation/conf_clahe_sweep.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
