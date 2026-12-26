"""Benchmark multi-scale fusion (416/640/800) and centered horizon zoom on real test split."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
from PIL import Image

from modules.detection import BoundingBox, TrafficSignDetector, compute_iou
from modules.detection.detector import _extract_raw_detections

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _bucket(ar: float) -> str:
    if ar < 0.0015:
        return "distant"
    if ar < 0.0040:
        return "medium"
    return "nearby"


def _compute_ap(scores: List[float], matches: List[int], total_gt: int) -> float:
    if total_gt == 0 or not scores:
        return 0.0
    order = np.argsort(-np.asarray(scores))
    tp = np.cumsum(np.asarray(matches)[order])
    fp = np.cumsum(1 - np.asarray(matches)[order])
    rec = tp / float(total_gt)
    prec = tp / np.maximum(tp + fp, 1e-9)
    # All-point interpolation (VOC/COCO style)
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([1.0], prec, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def _eval_fn(
    det_nms: TrafficSignDetector,
    label: str,
    imgs: List[Path],
    lbl_dir: Path,
    predict_fn: Callable[[np.ndarray], list],
    conf: float = 0.25,
) -> Dict:
    b_gt = {"distant": 0, "medium": 0, "nearby": 0}
    b_tp = {"distant": 0, "medium": 0, "nearby": 0}
    b_fp = {"distant": 0, "medium": 0, "nearby": 0}
    ms: List[float] = []

    # Per-class GT counts & preds for mAP@50 and mAP@50-95
    cls_gt_counts: Dict[int, int] = {}
    all_preds_by_cls: Dict[int, List[tuple]] = {}
    all_gts_by_img: Dict[str, List[dict]] = {}

    for ip in imgs:
        pil_img = Image.open(ip).convert("RGB")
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
                        cls_gt_counts[cid] = cls_gt_counts.get(cid, 0) + 1
                        gts.append({"cid": cid, "box": BoundingBox(x1, y1, x2, y2, w, h), "bk": bk, "m": False})
        all_gts_by_img[ip.name] = gts

        t0 = time.perf_counter()
        raw_items = predict_fn(pil_img)
        ms.append((time.perf_counter() - t0) * 1000.0)
        kept = det_nms._nms_raw_items(raw_items, iou_thresh=0.50, max_det=100, containment_thresh=0.72)

        for cid, sc, (x1, y1, x2, y2) in kept:
            if sc < conf:
                continue
            x1 = max(0, min(int(round(x1)), w - 1))
            y1 = max(0, min(int(round(y1)), h - 1))
            x2 = max(x1 + 1, min(int(round(x2)), w))
            y2 = max(y1 + 1, min(int(round(y2)), h))
            bb = BoundingBox(x1, y1, x2, y2, w, h)
            all_preds_by_cls.setdefault(cid, []).append((ip.name, float(sc), bb))

            bi, bg = 0.0, -1
            for gi, g in enumerate(gts):
                if g["m"] or g["cid"] != cid:
                    continue
                ov = compute_iou(bb, g["box"])
                if ov > bi:
                    bi, bg = ov, gi
            if bg >= 0 and bi >= 0.50:
                gts[bg]["m"] = True
                b_tp[gts[bg]["bk"]] += 1
            else:
                b_fp[_bucket(bb.area_ratio)] += 1

    # Compute honest mAP@50 and mAP@50-95 across classes present in GT
    ap50_list, ap5095_list = [], []
    iou_thrs = np.linspace(0.50, 0.95, 10)
    for cid, gt_n in sorted(cls_gt_counts.items()):
        preds = sorted(all_preds_by_cls.get(cid, []), key=lambda t: t[1], reverse=True)
        scores = [p[1] for p in preds]
        thr_aps = []
        for thr in iou_thrs:
            matched = set()
            flags = []
            for img_name, _sc, bb in preds:
                gts_c = [(gi, g["box"]) for gi, g in enumerate(all_gts_by_img[img_name]) if g["cid"] == cid]
                best_i, best_gi = 0.0, -1
                for gi, gb in gts_c:
                    if (img_name, gi) in matched:
                        continue
                    ov = compute_iou(bb, gb)
                    if ov > best_i:
                        best_i, best_gi = ov, gi
                if best_gi >= 0 and best_i >= thr:
                    matched.add((img_name, best_gi))
                    flags.append(1)
                else:
                    flags.append(0)
            thr_aps.append(_compute_ap(scores, flags, gt_n))
        ap50_list.append(thr_aps[0])
        ap5095_list.append(float(np.mean(thr_aps)))

    tp, fp = sum(b_tp.values()), sum(b_fp.values())
    fn = sum(b_gt.values()) - tp
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    map50 = float(np.mean(ap50_list)) if ap50_list else 0.0
    map5095 = float(np.mean(ap5095_list)) if ap5095_list else 0.0
    out = {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
        "map50": round(map50, 4),
        "map50_95": round(map5095, 4),
        "avg_ms": round(float(np.mean(ms)), 1),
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
    print(
        f"{label:26s} P={p:.3f} R={r:.3f} F1={f1:.3f} mAP50={map50:.3f} mAP50-95={map5095:.3f} "
        f"| D={b_tp['distant']}/{b_gt['distant']}({b_tp['distant']/26:.2f}) "
        f"M={b_tp['medium']}/{b_gt['medium']}({b_tp['medium']/19:.2f}) "
        f"N={b_tp['nearby']}/{b_gt['nearby']}({b_tp['nearby']/8:.2f}) "
        f"| FP={fp:2d} | {out['avg_ms']:5.1f}ms"
    )
    return out


def _eval_video(det_nms: TrafficSignDetector, predict_fn: Callable[[np.ndarray], list], vpath: Path, conf: float = 0.25) -> Dict:
    cap = cv2.VideoCapture(str(vpath))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idxs = [int(total * f) for f in (0.15, 0.30, 0.45, 0.60, 0.75, 0.90)]
    hits, total_dets = 0, 0
    for fidx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, frame = cap.read()
        if not ok:
            continue
        pil_frame = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        kept = det_nms._nms_raw_items(predict_fn(pil_frame), iou_thresh=0.50, max_det=100, containment_thresh=0.72)
        kept = [k for k in kept if k[1] >= conf]
        if kept:
            hits += 1
            total_dets += len(kept)
    cap.release()
    return {"frames_checked": len(idxs), "frames_with_detection": hits, "total_detections": total_dets}


def main() -> int:
    img_dir = Path("data/traffic_signs/test/images")
    lbl_dir = Path("data/traffic_signs/test/labels")
    imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS)

    det_v1 = TrafficSignDetector(weights_path=Path("models/weights/roadsafe_yolov8n_v1_baseline.pt"), confidence_threshold=0.25, image_size=640)
    det_v1.load_model()
    det_v2 = TrafficSignDetector(weights_path=Path("models/weights/roadsafe_yolov8n.pt"), confidence_threshold=0.25, image_size=640)
    det_v2.load_model()

    def p_one(det: TrafficSignDetector, rgb_pil: Image.Image, sz: int) -> list:
        rs = det._model.predict(source=rgb_pil, conf=0.25, iou=0.50, imgsz=sz, device="cpu", verbose=False)
        return _extract_raw_detections(rs[0]) if rs else []

    def p_hz_center(det: TrafficSignDetector, rgb_pil: Image.Image, sz: int) -> list:
        w, h = rgb_pil.size
        items = p_one(det, rgb_pil, sz)
        x0, x1 = int(w * 0.16), int(w * 0.84)
        y0, y1 = int(h * 0.28), int(h * 0.76)
        crop = rgb_pil.crop((x0, y0, x1, y1))
        rs = det._model.predict(source=crop, conf=0.25, iou=0.50, imgsz=sz, device="cpu", verbose=False)
        if rs:
            for c, s, (bx1, by1, bx2, by2) in _extract_raw_detections(rs[0]):
                items.append((c, s, (bx1 + x0, by1 + y0, bx2 + x0, by2 + y0)))
        return items

    def p_hz_2strip(det: TrafficSignDetector, rgb_pil: Image.Image, sz: int) -> list:
        w, h = rgb_pil.size
        items = p_one(det, rgb_pil, sz)
        y0, y1 = int(h * 0.28), int(h * 0.76)
        for fx0, fx1 in ((0.0, 0.58), (0.42, 1.0)):
            x0, x1 = int(w * fx0), int(w * fx1)
            crop = rgb_pil.crop((x0, y0, x1, y1))
            rs = det._model.predict(source=crop, conf=0.25, iou=0.50, imgsz=sz, device="cpu", verbose=False)
            if rs:
                for c, s, (bx1, by1, bx2, by2) in _extract_raw_detections(rs[0]):
                    items.append((c, s, (bx1 + x0, by1 + y0, bx2 + x0, by2 + y0)))
        return items

    vid_dist = Path("data/sample/traffic_sign_detection/sign_detection_small_distant.mp4")
    vid_multi = Path("data/sample/traffic_sign_detection/sign_detection_multiple_signs.mp4")
    vid_occ = Path("data/sample/obstruction_analysis/obstruction_tree_branches.mp4")

    configs = [
        ("v1_416_standard", lambda r: p_one(det_v1, r, 416)),
        ("v2_416_standard", lambda r: p_one(det_v2, r, 416)),
        ("v2_640_standard", lambda r: p_one(det_v2, r, 640)),
        ("v2_800_standard", lambda r: p_one(det_v2, r, 800)),
        ("v2_ms_416_800", lambda r: p_one(det_v2, r, 416) + p_one(det_v2, r, 800)),
        ("v2_ms_640_800", lambda r: p_one(det_v2, r, 640) + p_one(det_v2, r, 800)),
        ("v2_640_hz_center", lambda r: p_hz_center(det_v2, r, 640)),
        ("v2_416_hz_center640", lambda r: p_one(det_v2, r, 416) + p_hz_center(det_v2, r, 640)),
        ("v2_640_hz_2strip", lambda r: p_hz_2strip(det_v2, r, 640)),
    ]

    results = {}
    for name, fn in configs:
        res = _eval_fn(det_v2, name, imgs, lbl_dir, fn, conf=0.25)
        res["video_small_distant"] = _eval_video(det_v2, fn, vid_dist)
        res["video_multiple_signs"] = _eval_video(det_v2, fn, vid_multi)
        res["video_tree_branches"] = _eval_video(det_v2, fn, vid_occ)
        results[name] = res

    out_p = Path("outputs/validation/distant_multiscale_benchmark.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved: {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
