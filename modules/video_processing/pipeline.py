"""End-to-end streaming road-video processing pipeline (Module 3).

Integrates cleanly with Module 2's public detection interface without modifying
it. Guarantees:
- Video is decoded one sampled frame at a time (never buffered wholesale in RAM).
- Model weights are loaded at most once per inspection (or reused if passed in).
- Missing or incompatible weights never produce mock detections.
- Each inspection writes evidence under a unique folder inside
  `outputs/evidence/frames/<inspection_id>/`.
- Temporary uploaded video files are always removed after processing.
"""

from __future__ import annotations

import os
import tempfile
import time
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config.settings import AppSettings, settings
from modules.detection import (
    DetectionError,
    DetectionResult,
    IncompatibleModelError,
    ModelNotFoundError,
    TrafficSignDetector,
    create_detector,
    draw_detections,
)
from modules.video_processing.extractor import iter_sampled_frames, save_frame_bgr
from modules.video_processing.metadata import extract_video_metadata
from modules.video_processing.schemas import (
    ExtractedFrameInfo,
    FrameDetectionRecord,
    FrameSamplingConfig,
    VideoInspectionResult,
    format_timestamp,
)
from modules.video_processing.tracker import SignTrackManager


ProgressCallback = Callable[[float, str], None]


def generate_inspection_id(prefix: str = "insp") -> str:
    """Create a collision-resistant unique inspection identifier."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = uuid.uuid4().hex[:6]
    return f"{prefix}_{stamp}_{suffix}"


@contextmanager
def temporary_video_file(
    video_bytes: bytes,
    filename: str,
    app_settings: AppSettings = settings,
) -> Iterator[Path]:
    """Write uploaded video bytes inside the workspace and delete immediately on exit."""
    temp_dir = app_settings.processed_videos_dir
    temp_dir.mkdir(parents=True, exist_ok=True)
    ext = Path(filename).suffix.lower() or ".mp4"
    temp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            suffix=ext,
            dir=temp_dir,
            delete=False,
        ) as handle:
            handle.write(video_bytes)
            temp_path = Path(handle.name)
        yield temp_path
    finally:
        if temp_path is not None and temp_path.exists():
            try:
                os.unlink(temp_path)
            except OSError:
                pass


def render_annotated_video_frame(
    frame_bgr: np.ndarray,
    detection_result: DetectionResult,
    frame_info: ExtractedFrameInfo,
    track_assignments: Optional[Dict[str, str]] = None,
) -> np.ndarray:
    """Draw detections plus frame index, timestamp, and optional track IDs."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil_img = draw_detections(rgb, detection_result)
    draw = ImageDraw.Draw(pil_img)
    font = ImageFont.load_default()

    # Stamp clean top-left HUD bar with original frame number and timestamp.
    hud_text = (
        f"Frame {frame_info.frame_index} | {frame_info.timestamp_formatted} | "
        f"Signs: {detection_result.count}"
    )
    bbox = draw.textbbox((0, 0), hud_text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.rectangle([4, 4, tw + 14, th + 12], fill=(15, 23, 42))
    draw.text((9, 8), hud_text, fill=(251, 191, 36), font=font)

    # Overlay track IDs below each bounding box when tracking is active.
    if track_assignments:
        img_w, img_h = pil_img.size
        for det in detection_result.detections:
            trk_id = track_assignments.get(det.detection_id)
            if not trk_id:
                continue
            tb = draw.textbbox((0, 0), trk_id, font=font)
            lw, lh = tb[2] - tb[0], tb[3] - tb[1]
            tx1 = max(0, min(det.bbox.x1, img_w - lw - 6))
            ty1 = min(det.bbox.y2 + 2, max(0, img_h - lh - 4))
            draw.rectangle([tx1, ty1, tx1 + lw + 6, ty1 + lh + 4], fill=(15, 23, 42))
            draw.text((tx1 + 3, ty1 + 2), trk_id, fill=(255, 255, 255), font=font)

    return cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)


def _resolve_detector(
    detector: Optional[TrafficSignDetector],
    weights_path: Optional[Path],
    confidence_threshold: Optional[float],
    iou_threshold: Optional[float],
    image_size: Optional[int],
    device: str,
    app_settings: AppSettings,
) -> Tuple[Optional[TrafficSignDetector], bool, str]:
    """Load/validate Module 2 detector once; return honestly if unavailable."""
    try:
        instance = detector or create_detector(
            weights_path=weights_path,
            confidence_threshold=confidence_threshold,
            iou_threshold=iou_threshold,
            image_size=image_size,
            device=device,
            app_settings=app_settings,
        )
        if instance.is_loaded:
            return instance, True, "Detector model already loaded and ready."
        instance.load_model()
        return instance, True, f"Loaded compatible detector weights from '{instance.weights_path}'."
    except (
        ModelNotFoundError,
        IncompatibleModelError,
        DetectionError,
        FileNotFoundError,
        ValueError,
    ) as exc:
        return None, False, str(exc)


def process_road_video(
    video_path: Path,
    sampling_config: Optional[FrameSamplingConfig] = None,
    detector: Optional[TrafficSignDetector] = None,
    weights_path: Optional[Path] = None,
    confidence_threshold: Optional[float] = None,
    iou_threshold: Optional[float] = None,
    image_size: Optional[int] = None,
    device: str = "cpu",
    enable_tracking: bool = True,
    tracking_min_iou: float = 0.25,
    tracking_max_frame_gap: int = 2,
    inspection_id: Optional[str] = None,
    evidence_root: Optional[Path] = None,
    progress_callback: Optional[ProgressCallback] = None,
    app_settings: AppSettings = settings,
) -> VideoInspectionResult:
    """Validate, sample, detect, optionally track, and store evidence for a video."""
    start_time = time.perf_counter()
    path = Path(video_path)
    cfg = sampling_config or FrameSamplingConfig(
        frame_interval=app_settings.frame_sample_interval,
        max_frames=app_settings.max_video_frames,
        resize_max_width=app_settings.default_video_resize_width,
        batch_size=app_settings.default_video_batch_size,
    )

    insp_id = inspection_id or generate_inspection_id()
    base_evidence_dir = Path(evidence_root or app_settings.evidence_frames_dir)
    insp_dir = base_evidence_dir / insp_id
    raw_dir = insp_dir / "raw"
    annotated_dir = insp_dir / "annotated"
    insp_dir.mkdir(parents=True, exist_ok=True)
    if cfg.save_raw_frames:
        raw_dir.mkdir(parents=True, exist_ok=True)
    if cfg.save_annotated_frames:
        annotated_dir.mkdir(parents=True, exist_ok=True)

    metadata = extract_video_metadata(path, app_settings=app_settings)
    warnings: List[str] = list(metadata.warnings)

    active_detector, model_available, model_msg = _resolve_detector(
        detector=detector,
        weights_path=weights_path,
        confidence_threshold=confidence_threshold,
        iou_threshold=iou_threshold,
        image_size=image_size,
        device=device,
        app_settings=app_settings,
    )
    if not model_available:
        warnings.append(
            f"Traffic-sign inference skipped: {model_msg}"
        )

    tracker = (
        SignTrackManager(min_iou=tracking_min_iou, max_frame_gap=tracking_max_frame_gap)
        if (enable_tracking and model_available)
        else None
    )

    records: List[FrameDetectionRecord] = []
    frames_extracted = 0
    frames_skipped_quality = 0
    total_detections = 0
    batch_items: List[Tuple[ExtractedFrameInfo, np.ndarray]] = []

    estimated_total = cfg.max_frames
    if metadata.total_frames is not None and metadata.total_frames > 0:
        from modules.video_processing.extractor import compute_effective_frame_step

        step = compute_effective_frame_step(cfg, metadata.fps)
        estimated_total = max(1, min(cfg.max_frames, (metadata.total_frames + step - 1) // step))

    def _flush_batch(items: List[Tuple[ExtractedFrameInfo, np.ndarray]]) -> None:
        nonlocal total_detections
        if not items:
            return

        if model_available and active_detector is not None:
            rgb_images = [
                Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                for _, bgr in items
            ]
            image_ids = [f"{insp_id}_frame_{info.frame_index:06d}" for info, _ in items]
            det_results = active_detector.detect_batch(
                rgb_images,
                image_ids=image_ids,
                conf=confidence_threshold,
                iou=iou_threshold,
                imgsz=image_size,
            )
        else:
            det_results = [None] * len(items)  # type: ignore[list-item]

        for (info, frame_bgr), det_res in zip(items, det_results):
            saved_raw_path: Optional[str] = None
            saved_ann_path: Optional[str] = None

            if cfg.save_raw_frames:
                raw_path = raw_dir / f"frame_{info.frame_index:06d}.jpg"
                save_frame_bgr(frame_bgr, raw_path, jpeg_quality=cfg.jpeg_quality)
                saved_raw_path = str(raw_path)

            serialized_dets: List[Dict[str, Any]] = []
            det_count = 0
            infer_ms = 0.0
            frame_warnings: List[str] = []

            if det_res is not None:
                det_count = det_res.count
                infer_ms = det_res.inference_time_ms
                frame_warnings.extend(det_res.warnings)
                total_detections += det_count

                planned_ann_path = (
                    str(annotated_dir / f"frame_{info.frame_index:06d}.jpg")
                    if cfg.save_annotated_frames
                    else None
                )

                track_map: Dict[str, str] = {}
                if tracker is not None:
                    track_map = tracker.update(
                        detections=det_res.detections,
                        frame_index=info.frame_index,
                        timestamp_sec=info.timestamp_sec,
                        evidence_frame_path=planned_ann_path,
                    )

                for det in det_res.detections:
                    entry = det.to_dict()
                    entry["frame_index"] = info.frame_index
                    entry["timestamp_sec"] = round(info.timestamp_sec, 3)
                    entry["timestamp_formatted"] = format_timestamp(info.timestamp_sec)
                    if det.detection_id in track_map:
                        entry["track_id"] = track_map[det.detection_id]
                    serialized_dets.append(entry)

                if cfg.save_annotated_frames and planned_ann_path is not None:
                    ann_bgr = render_annotated_video_frame(
                        frame_bgr=frame_bgr,
                        detection_result=det_res,
                        frame_info=info,
                        track_assignments=track_map if tracker is not None else None,
                    )
                    ann_path = Path(planned_ann_path)
                    save_frame_bgr(ann_bgr, ann_path, jpeg_quality=cfg.jpeg_quality)
                    saved_ann_path = str(ann_path)

            updated_info = ExtractedFrameInfo(
                frame_index=info.frame_index,
                timestamp_sec=info.timestamp_sec,
                original_width=info.original_width,
                original_height=info.original_height,
                processed_width=info.processed_width,
                processed_height=info.processed_height,
                quality=info.quality,
                saved_raw_path=saved_raw_path,
                saved_annotated_path=saved_ann_path,
            )
            records.append(
                FrameDetectionRecord(
                    frame_info=updated_info,
                    detection_count=det_count,
                    detections=serialized_dets,
                    inference_time_ms=infer_ms,
                    warnings=frame_warnings,
                )
            )

    # Stream frames sequentially; flush in bounded CPU batches.
    for info, frame_bgr in iter_sampled_frames(
        video_path=path,
        config=cfg,
        metadata=metadata,
        app_settings=app_settings,
    ):
        frames_extracted += 1
        if cfg.skip_low_quality and info.quality.quality_status != "good":
            frames_skipped_quality += 1
            continue

        batch_items.append((info, frame_bgr))
        if len(batch_items) >= cfg.batch_size:
            _flush_batch(batch_items)
            batch_items.clear()

        if progress_callback is not None:
            pct = min(0.99, frames_extracted / float(max(1, estimated_total)))
            progress_callback(
                pct,
                f"Processed {frames_extracted} sampled frame(s) (latest: {info.timestamp_formatted})...",
            )

    if batch_items:
        _flush_batch(batch_items)
        batch_items.clear()

    tracks = tracker.get_observations() if tracker is not None else []
    elapsed = time.perf_counter() - start_time

    if not model_available:
        final_status = "frames_only_model_unavailable"
    elif total_detections == 0:
        final_status = "completed_no_detections"
    else:
        final_status = "completed"

    result = VideoInspectionResult(
        inspection_id=insp_id,
        video_metadata=metadata,
        sampling_config=cfg,
        evidence_dir=str(insp_dir),
        status=final_status,
        model_available=model_available,
        model_status_message=model_msg,
        tracking_enabled=tracker is not None,
        frames_read=metadata.total_frames or frames_extracted,
        frames_extracted=frames_extracted,
        frames_skipped_quality=frames_skipped_quality,
        frame_level_detections_total=total_detections,
        unique_track_count=len(tracks),
        processing_time_sec=elapsed,
        frames=records,
        tracks=tracks,
        warnings=warnings,
    )

    result.export_summary_json(insp_dir / "inspection_summary.json")
    if tracks:
        result.export_tracks_csv(insp_dir / "tracked_observations.csv")

    if progress_callback is not None:
        progress_callback(1.0, f"Inspection {insp_id} finished ({final_status}).")

    return result
