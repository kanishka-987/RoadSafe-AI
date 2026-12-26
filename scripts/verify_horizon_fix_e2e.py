"""Phase 4 & 6 end-to-end verification for the horizon_zoom TypeError fix."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
from PIL import Image

from config.settings import get_settings
from dashboard.components.views import _detector_supports_current_api, load_cached_detector
from modules.detection import TrafficSignDetector, clip_bbox
from modules.obstruction import assess_video_obstructions
from modules.video_processing import FrameSamplingConfig, process_road_video


def _pick_image_with_bucket(test_img_dir: Path, test_lbl_dir: Path, bucket: str) -> Path | None:
    for ip in sorted(test_img_dir.glob("*.jpg")):
        lp = test_lbl_dir / f"{ip.stem}.txt"
        if not lp.is_file():
            continue
        areas = []
        for ln in lp.read_text(encoding="utf-8").splitlines():
            ps = ln.split()
            if len(ps) == 5:
                areas.append(float(ps[3]) * float(ps[4]))
        if bucket == "nearby" and any(a >= 0.0040 for a in areas):
            return ip
        if bucket == "medium" and any(0.0015 <= a < 0.0040 for a in areas):
            return ip
        if bucket == "distant" and areas and all(a < 0.0015 for a in areas):
            return ip
        if bucket == "multiple" and len(areas) >= 2:
            return ip
    return None


def main() -> int:
    settings = get_settings()
    weights = Path("models/weights/roadsafe_yolov8n.pt")
    img_dir = Path("data/traffic_signs/test/images")
    lbl_dir = Path("data/traffic_signs/test/labels")

    det = load_cached_detector(weights_path=weights, app_settings=settings, device="cpu")
    assert _detector_supports_current_api(det), "Cached detector missing required flags!"

    nearby_img = _pick_image_with_bucket(img_dir, lbl_dir, "nearby")
    medium_img = _pick_image_with_bucket(img_dir, lbl_dir, "medium")
    distant_img = _pick_image_with_bucket(img_dir, lbl_dir, "distant")
    multi_img = _pick_image_with_bucket(img_dir, lbl_dir, "multiple")

    results: dict = {}

    def _run_case(name: str, img_input, **kwargs):
        res_list = det.detect_batch([img_input], image_ids=[name], conf=0.25, **kwargs)
        res = res_list[0]
        for d in res.detections:
            assert 0 <= d.bbox.x1 < d.bbox.x2 <= res.image_width
            assert 0 <= d.bbox.y1 < d.bbox.y2 <= res.image_height
        results[name] = {
            "dims": f"{res.image_width}x{res.image_height}",
            "count": res.count,
            "ms": round(res.inference_time_ms, 1),
            "classes": res.class_counts(),
            "bands": [d.bbox.size_band for d in res.detections],
        }
        print(f"PASS {name:28s} dims={res.image_width}x{res.image_height} dets={res.count} {res.inference_time_ms:.1f}ms {res.class_counts()}")

    # 1. Nearby
    _run_case("1_nearby_std", nearby_img.read_bytes(), imgsz=416, horizon_zoom=False, multiscale=False, tiled=False)
    _run_case("1_nearby_multiscale", nearby_img.read_bytes(), imgsz=None, horizon_zoom=False, multiscale=True, tiled=False)

    # 2. Medium
    _run_case("2_medium_std", medium_img.read_bytes(), imgsz=640, horizon_zoom=False, multiscale=False, tiled=False)
    _run_case("2_medium_horizon_zoom", medium_img.read_bytes(), imgsz=416, horizon_zoom=True, multiscale=False, tiled=False)

    # 3. Distant
    _run_case("3_distant_std_416", distant_img.read_bytes(), imgsz=416, horizon_zoom=False, multiscale=False, tiled=False)
    _run_case("3_distant_horizon_zoom", distant_img.read_bytes(), imgsz=416, horizon_zoom=True, multiscale=False, tiled=False)
    _run_case("3_distant_multiscale", distant_img.read_bytes(), imgsz=None, horizon_zoom=False, multiscale=True, tiled=False)

    # 4. Multiple signs
    _run_case("4_multiple_multiscale", multi_img.read_bytes(), imgsz=None, horizon_zoom=False, multiscale=True, tiled=False)

    # 5. No-sign blank road image
    no_sign = Image.new("RGB", (640, 480), color=(115, 120, 125))
    _run_case("5_no_sign_horizon_zoom", no_sign, imgsz=416, horizon_zoom=True, multiscale=False, tiled=False)

    # 6. Low-resolution image (smaller than horizon_zoom guard 480x270)
    low_res = Image.open(nearby_img).resize((320, 180))
    _run_case("6_low_res_horizon_zoom", low_res, imgsz=416, horizon_zoom=True, multiscale=False, tiled=False)

    # 7. Partially visible sign (left/right cropped real image with nearby sign)
    pil_near = Image.open(nearby_img)
    partial = pil_near.crop((0, 0, int(pil_near.width * 0.75), pil_near.height))
    _run_case("7_partial_tiled", partial, imgsz=640, horizon_zoom=False, multiscale=False, tiled=True)

    # 8. Batch image detection (mixed images in a single detect_batch call)
    batch_res = det.detect_batch(
        [nearby_img.read_bytes(), medium_img.read_bytes(), distant_img.read_bytes()],
        image_ids=["nearby.jpg", "medium.jpg", "distant.jpg"],
        conf=0.25,
        horizon_zoom=True,
        imgsz=416,
    )
    assert len(batch_res) == 3
    results["8_batch_3_images_hz"] = [r.count for r in batch_res]
    print(f"PASS {'8_batch_3_images_hz':28s} counts={[r.count for r in batch_res]}")

    # 9. Video detection with horizon_zoom
    hz_det = TrafficSignDetector(
        weights_path=weights, confidence_threshold=0.25, image_size=416,
        app_settings=settings, default_horizon_zoom=True,
    )
    hz_det.load_model()
    vid_res = process_road_video(
        video_path=Path("data/sample/obstruction_analysis/obstruction_tree_branches.mp4"),
        sampling_config=FrameSamplingConfig(
            sampling_mode="interval", frame_interval=45, max_frames=6,
            save_raw_frames=True, save_annotated_frames=False,
        ),
        detector=hz_det,
        weights_path=weights,
        confidence_threshold=0.25,
        inspection_id="VERIFY_HZ_FIX_VID",
        app_settings=settings,
    )
    results["9_video_tree_branches_hz"] = {
        "frames": vid_res.frames_extracted,
        "detections": vid_res.frame_level_detections_total,
        "tracks": vid_res.unique_track_count,
    }
    print(f"PASS {'9_video_tree_branches_hz':28s} frames={vid_res.frames_extracted} dets={vid_res.frame_level_detections_total} tracks={vid_res.unique_track_count}")

    # 10. Obstruction Analysis from video detections
    obs_rep = assess_video_obstructions(vid_res, app_settings=settings)
    obs_assessments = obs_rep.get("assessments", [])
    obs_n = len(obs_assessments)
    assert obs_n > 0, "Expected real obstruction assessments on saved video frames"
    results["10_obstruction_analysis"] = {
        "assessments": obs_n,
        "statuses": [a.status for a in obs_assessments],
        "categories": [a.obstruction_category for a in obs_assessments],
    }
    print(f"PASS {'10_obstruction_analysis':28s} assessments={obs_n} statuses={[a.status for a in obs_assessments]}")

    # Bonus: clip_bbox boundary verification
    assert clip_bbox(-5, -10, 2000, 1200, 1920, 1080).as_xyxy() == (0, 0, 1920, 1080)
    assert clip_bbox(1920, 100, 1950, 200, 1920, 1080) is None
    print("PASS clip_bbox_bounds")

    out_p = Path("outputs/validation/horizon_fix_e2e_results.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
