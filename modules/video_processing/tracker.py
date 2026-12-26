"""Conservative IoU-based traffic-sign tracker across sampled video frames.

Uses Module 2's `compute_iou` helper to associate same-class detections across
consecutive processed frames without extra dependencies.

Important limitation: This tracker relies solely on bounding-box overlap and
class agreement (no visual appearance embeddings). It therefore marks single
detections as `single_observation` and multi-frame matches as `consistent`,
without claiming guaranteed physical object identity across occlusion or large
inter-frame camera displacement.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from modules.detection.evaluation import compute_iou
from modules.detection.schemas import BoundingBox, SignDetection
from modules.video_processing.schemas import TrackedSignObservation


@dataclass
class _ActiveTrackState:
    track_id: str
    class_id: int
    class_name: str
    group: str
    priority: str
    first_frame_index: int
    last_frame_index: int
    last_step_index: int
    first_timestamp_sec: float
    last_timestamp_sec: float
    last_bbox: BoundingBox
    confidences: List[float] = field(default_factory=list)
    best_confidence: float = 0.0
    evidence_frame_path: Optional[str] = None

    def to_observation(self) -> TrackedSignObservation:
        obs_count = len(self.confidences)
        return TrackedSignObservation(
            track_id=self.track_id,
            class_id=self.class_id,
            class_name=self.class_name,
            group=self.group,
            priority=self.priority,
            first_frame_index=self.first_frame_index,
            last_frame_index=self.last_frame_index,
            first_timestamp_sec=self.first_timestamp_sec,
            last_timestamp_sec=self.last_timestamp_sec,
            observation_count=obs_count,
            min_confidence=min(self.confidences) if self.confidences else 0.0,
            max_confidence=max(self.confidences) if self.confidences else 0.0,
            avg_confidence=(
                sum(self.confidences) / float(obs_count) if obs_count > 0 else 0.0
            ),
            last_bbox=self.last_bbox.to_dict(),
            reliability="consistent" if obs_count >= 2 else "single_observation",
            evidence_frame_path=self.evidence_frame_path,
        )


class SignTrackManager:
    """Associates same-class detections across consecutive processed video frames."""

    def __init__(self, min_iou: float = 0.25, max_frame_gap: int = 2) -> None:
        if not (0.0 < min_iou <= 1.0):
            raise ValueError(f"min_iou must be in (0.0, 1.0], got {min_iou}.")
        if max_frame_gap < 1:
            raise ValueError(f"max_frame_gap must be >= 1, got {max_frame_gap}.")

        self.min_iou = float(min_iou)
        self.max_frame_gap = int(max_frame_gap)
        self._next_id = 1
        self._step_index = 0
        self._tracks: List[_ActiveTrackState] = []

    def update(
        self,
        detections: Sequence[SignDetection],
        frame_index: int,
        timestamp_sec: float,
        evidence_frame_path: Optional[str] = None,
    ) -> Dict[str, str]:
        """Match frame detections to active tracks and return `{detection_id: track_id}`."""
        self._step_index += 1
        assignments: Dict[str, str] = {}
        used_tracks: set[str] = set()

        eligible_tracks = [
            trk
            for trk in self._tracks
            if (self._step_index - trk.last_step_index) <= self.max_frame_gap
        ]

        # Match highest-confidence detections first for deterministic association.
        for det in sorted(detections, key=lambda d: d.confidence, reverse=True):
            best_iou = 0.0
            best_track: Optional[_ActiveTrackState] = None

            for trk in eligible_tracks:
                if trk.track_id in used_tracks or trk.class_id != det.class_id:
                    continue
                if (
                    trk.last_bbox.image_width != det.bbox.image_width
                    or trk.last_bbox.image_height != det.bbox.image_height
                ):
                    continue
                iou = compute_iou(trk.last_bbox, det.bbox)
                if iou >= self.min_iou and iou > best_iou:
                    best_iou = iou
                    best_track = trk

            if best_track is not None:
                used_tracks.add(best_track.track_id)
                best_track.last_frame_index = frame_index
                best_track.last_step_index = self._step_index
                best_track.last_timestamp_sec = timestamp_sec
                best_track.last_bbox = det.bbox
                best_track.confidences.append(float(det.confidence))
                if det.confidence >= best_track.best_confidence and evidence_frame_path:
                    best_track.best_confidence = float(det.confidence)
                    best_track.evidence_frame_path = evidence_frame_path
                assignments[det.detection_id] = best_track.track_id
            else:
                track_id = f"trk_{self._next_id:03d}"
                self._next_id += 1
                new_track = _ActiveTrackState(
                    track_id=track_id,
                    class_id=det.class_id,
                    class_name=det.class_name,
                    group=det.group,
                    priority=det.priority,
                    first_frame_index=frame_index,
                    last_frame_index=frame_index,
                    last_step_index=self._step_index,
                    first_timestamp_sec=timestamp_sec,
                    last_timestamp_sec=timestamp_sec,
                    last_bbox=det.bbox,
                    confidences=[float(det.confidence)],
                    best_confidence=float(det.confidence),
                    evidence_frame_path=evidence_frame_path,
                )
                self._tracks.append(new_track)
                used_tracks.add(track_id)
                assignments[det.detection_id] = track_id

        return assignments

    def get_observations(self) -> List[TrackedSignObservation]:
        """Return all tracked sign observations ordered by first appearance."""
        return [trk.to_observation() for trk in self._tracks]

    def attach_evidence_path(self, track_ids: Sequence[str], path: str) -> None:
        """Backfill saved annotated evidence path for tracks seen in a frame."""
        target = set(track_ids)
        for trk in self._tracks:
            if trk.track_id in target and trk.evidence_frame_path is None:
                trk.evidence_frame_path = path
