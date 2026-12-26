"""Verify the trained Indian traffic-sign YOLO detector across live image, video & downstream tests."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np

from modules.detection import BoundingBox, TrafficSignDetector, compute_iou, draw_detections
from modules.obstruction import assess_detection_result_obstructions
from modules.risk_assessment import (
    assess_inspection_risks,
    from_obstruction_assessment,
    from_visibility_assessment,
)
from modules.video_processing import (
    FrameSamplingConfig,
    process_road_video,
    validate_video_file,
)
from modules.visibility import assess_detection_result
from utils.validators import validate_image_bytes


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_NAMES = {
    0: "sharp_curve",
    1: "steep_descent",
    2: "uneven_road",
    3: "speed_limit",
    4: "no_overtaking",
}


def main() -> int:
    weights_path = Path("models/weights/roadsafe_yolov8n.pt")
    det = TrafficSignDetector(weights_path=weights_path, confidence_threshold=0.25, image_size=416)
    det.load_model()
    status = det.get_status()

    ver_dir = Path("outputs/detections/verification")
    ver_dir.mkdir(parents=True, exist_ok=True)

    test_img_dir = Path("data/traffic_signs/test/images")
    test_lbl_dir = Path("data/traffic_signs/test/labels")
    test_imgs = sorted(p for p in test_img_dir.iterdir() if p.suffix.lower() in IMG_EXTS)

    tp: Counter = Counter()
    fp: Counter = Counter()
    fn: Counter = Counter()
    confusion = np.zeros((len(CLASS_NAMES) + 1, len(CLASS_NAMES) + 1), dtype=int)  # last = bg

    single_sign = multi_sign = no_sign = small_sign = None
    preds_saved = 0

    for ip in test_imgs:
        lp = test_lbl_dir / f"{ip.stem}.txt"
        img_bgr = cv2.imread(str(ip))
        if img_bgr is None:
            continue
        h, w = img_bgr.shape[:2]
        gts = []
        if lp.is_file():
            for line in lp.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) == 5:
                    cid = int(parts[0])
                    xc, yc, bw, bh = map(float, parts[1:])
                    x1, y1 = max(0, int((xc - bw / 2) * w)), max(0, int((yc - bh / 2) * h))
                    x2, y2 = min(w, int((xc + bw / 2) * w)), min(h, int((yc + bh / 2) * h))
                    if x2 > x1 and y2 > y1:
                        gts.append({"cid": cid, "box": BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2, image_width=w, image_height=h), "area_r": bw * bh, "matched": False})

        res = det.detect_image(ip)
        if len(gts) == 1 and res.count >= 1 and single_sign is None:
            single_sign = (ip, res)
        if len(gts) >= 2 and res.count >= 1 and multi_sign is None:
            multi_sign = (ip, res)
        if len(gts) == 0 and no_sign is None:
            no_sign = (ip, res)
        if any(g["area_r"] < 0.005 for g in gts) and small_sign is None:
            small_sign = (ip, res)

        if res.count >= 1 and preds_saved < 6:
            draw_detections(ip, res).save(ver_dir / f"pred_{ip.stem}.png")
            preds_saved += 1

        for d in res.detections:
            best_iou, best_idx = 0.0, -1
            for gi, g in enumerate(gts):
                if g["matched"] or g["cid"] != d.class_id:
                    continue
                ov = compute_iou(d.bbox, g["box"])
                if ov > best_iou:
                    best_iou, best_idx = ov, gi
            if best_idx >= 0 and best_iou >= 0.5:
                gts[best_idx]["matched"] = True
                tp[d.class_id] += 1
                confusion[d.class_id, d.class_id] += 1
            else:
                fp[d.class_id] += 1
                # Record as bg->pred or misclassified gt->pred
                confusion[len(CLASS_NAMES), d.class_id] += 1
        for g in gts:
            if not g["matched"]:
                fn[g["cid"]] += 1
                confusion[g["cid"], len(CLASS_NAMES)] += 1

    per_class = {}
    for cid, cname in CLASS_NAMES.items():
        t, f_p, f_n = tp[cid], fp[cid], fn[cid]
        p = t / (t + f_p) if (t + f_p) else 0.0
        r = t / (t + f_n) if (t + f_n) else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        per_class[cname] = {
            "tp": t, "fp": f_p, "fn": f_n,
            "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4),
        }

    tot_tp, tot_fp, tot_fn = sum(tp.values()), sum(fp.values()), sum(fn.values())
    micro_p = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) else 0.0
    micro_r = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) else 0.0
    micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r) if (micro_p + micro_r) else 0.0

    scenarios = {}
    if single_sign:
        ip, r = single_sign
        bgr = cv2.imread(str(ip))
        vis = assess_detection_result(bgr, r, inspection_id="LIVE_VER")
        obs = assess_detection_result_obstructions(bgr, r, inspection_id="LIVE_VER")
        cands = [c for c in ([from_visibility_assessment(v) for v in vis] + [from_obstruction_assessment(o) for o in obs]) if c]
        rk = assess_inspection_risks(cands, inspection_id="LIVE_VER")
        scenarios["1_single_sign"] = {
            "image": ip.name,
            "detections": [(d.class_name, round(d.confidence, 3)) for d in r.detections],
            "inference_ms": round(r.inference_time_ms, 2),
            "downstream_visibility_count": len(vis),
            "downstream_obstruction_count": len(obs),
            "downstream_risk_findings": len(rk.findings),
        }

    if multi_sign:
        ip, r = multi_sign
        scenarios["2_multi_sign"] = {
            "image": ip.name,
            "detections": [(d.class_name, round(d.confidence, 3)) for d in r.detections],
            "inference_ms": round(r.inference_time_ms, 2),
        }

    if no_sign:
        ip, r = no_sign
        scenarios["3_no_sign_background"] = {
            "image": ip.name,
            "detections": [(d.class_name, round(d.confidence, 3)) for d in r.detections],
            "false_positives": r.count,
        }

    if small_sign:
        ip, r = small_sign
        scenarios["4_small_distant_sign"] = {
            "image": ip.name,
            "detections": [(d.class_name, round(d.confidence, 3)) for d in r.detections],
        }

    if single_sign:
        ip, _ = single_sign
        dark = np.clip(cv2.imread(str(ip)).astype(np.float32) * 0.35, 0, 255).astype(np.uint8)
        ok_d, buf_d = cv2.imencode(".jpg", dark)
        assert ok_d
        rd = det.detect_image(buf_d.tobytes(), image_id="low_light_real.jpg")
        scenarios["6_low_light_real"] = {
            "detections": [(d.class_name, round(d.confidence, 3)) for d in rd.detections],
        }

    # Test real-frame video + tracking deduplication
    vid_p = ver_dir / "real_test_sequence.mp4"
    frames = []
    if single_sign:
        frames.extend([cv2.imread(str(single_sign[0]))] * 10)
    if multi_sign:
        frames.extend([cv2.imread(str(multi_sign[0]))] * 10)
    if frames:
        fh, fw = frames[0].shape[:2]
        wr = cv2.VideoWriter(str(vid_p), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (fw, fh))
        for f in frames:
            wr.write(cv2.resize(f, (fw, fh)))
        wr.release()
        v_res = process_road_video(
            video_path=vid_p,
            sampling_config=FrameSamplingConfig(
                sampling_mode="interval", frame_interval=2, max_frames=10,
                save_raw_frames=False, save_annotated_frames=True,
            ),
            detector=det,
            inspection_id="LIVE_VID_VERIFY",
        )
        scenarios["7_real_frame_video"] = {
            "status": v_res.status,
            "frames_extracted": v_res.frames_extracted,
            "frame_level_detections_total": v_res.frame_level_detections_total,
            "unique_tracks": v_res.unique_track_count,
            "repeated_detections": v_res.repeated_detection_count,
            "processing_fps": round(v_res.processing_fps, 2),
        }

    # Blank no-sign video
    blank_p = ver_dir / "no_sign_blank.mp4"
    wr2 = cv2.VideoWriter(str(blank_p), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (640, 480))
    for _ in range(10):
        wr2.write(np.full((480, 640, 3), (120, 125, 130), dtype=np.uint8))
    wr2.release()
    b_res = process_road_video(
        video_path=blank_p,
        sampling_config=FrameSamplingConfig(
            sampling_mode="interval", frame_interval=5, max_frames=2,
            save_raw_frames=False, save_annotated_frames=False,
        ),
        detector=det,
        inspection_id="LIVE_BLANK_VERIFY",
    )
    scenarios["8_no_sign_video"] = {
        "status": b_res.status,
        "frames_extracted": b_res.frames_extracted,
        "frame_level_detections_total": b_res.frame_level_detections_total,
    }

    scenarios["9_corrupt_image_rejected"] = not validate_image_bytes(b"corrupt", "bad.jpg").is_valid
    scenarios["10_corrupt_video_rejected"] = not validate_video_file(ver_dir / "missing.mp4")[0]

    # Test on synthetic demo video too just to be transparent
    synth_vid = Path("data/sample/synthetic_road_demo.mp4")
    if synth_vid.is_file():
        s_res = process_road_video(
            video_path=synth_vid,
            sampling_config=FrameSamplingConfig(
                sampling_mode="interval", frame_interval=20, max_frames=12,
                save_raw_frames=False, save_annotated_frames=False,
            ),
            detector=det,
            inspection_id="SYNTH_DEMO_CHECK",
        )
        scenarios["synthetic_demo_video_check"] = {
            "frames_extracted": s_res.frames_extracted,
            "frame_level_detections_total": s_res.frame_level_detections_total,
            "unique_tracks": s_res.unique_track_count,
        }

    out = {
        "weights_path": str(weights_path),
        "weights_size_mb": round(weights_path.stat().st_size / (1024 * 1024), 2),
        "detector_status": status,
        "test_images_evaluated": len(test_imgs),
        "conf_threshold": 0.25,
        "iou_threshold": 0.50,
        "micro_metrics": {
            "tp": tot_tp, "fp": tot_fp, "fn": tot_fn,
            "precision": round(micro_p, 4),
            "recall": round(micro_r, 4),
            "f1": round(micro_f1, 4),
        },
        "per_class": per_class,
        "scenarios": scenarios,
        "annotated_predictions_saved": preds_saved,
    }
    out_file = ver_dir / "live_eval_summary.json"
    out_file.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
