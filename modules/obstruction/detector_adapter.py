"""Configurable auxiliary object-detector / segmentation interface (Module 5).

Important: General-purpose pretrained YOLO models (COCO) cover objects such as
cars, trucks, buses, motorcycles, bicycles, and pedestrians—they do NOT cover
poles, tree branches, billboards, or advertisement banners reliably. Supply
custom-trained weights for those categories via `obstruction_config.yaml`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import cv2
import numpy as np

from modules.obstruction.schemas import CandidateObject, ObstructionConfig


class AuxiliaryObstructionDetector:
    """Optional wrapper around Ultralytics detection or segmentation weights."""

    def __init__(
        self,
        config: ObstructionConfig,
        model_loader: Optional[Callable[[str], Any]] = None,
    ) -> None:
        self.config = config
        self._model_loader = model_loader
        self._model: Any = None
        self.status_message: str = "Disabled in configuration."

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def get_status(self) -> Dict[str, Any]:
        path = self.config.aux_weights_path
        exists = path.is_file() if path is not None else False
        return {
            "enabled": self.config.aux_enabled,
            "weights_path": str(path) if path else None,
            "weights_exists": exists,
            "loaded": self.is_loaded,
            "task": self.config.aux_task,
            "status_message": self.status_message,
            "supported_categories_note": (
                "General COCO weights only cover vehicles/persons; poles, branches, "
                "foliage, and banners require custom-trained weights."
            ),
        }

    def load(self) -> bool:
        """Attempt to load configured auxiliary weights without crashing."""
        if not self.config.aux_enabled:
            self.status_message = "Auxiliary obstruction detector is disabled in config."
            return False

        path = self.config.aux_weights_path
        if path is None or not path.is_file():
            self.status_message = (
                f"Auxiliary weights not found at '{path}'. "
                "Only vegetation mask and sign-to-sign spatial checks will run."
            )
            return False

        try:
            if self._model_loader is not None:
                self._model = self._model_loader(str(path))
            else:
                from ultralytics import YOLO

                self._model = YOLO(str(path))
            self.status_message = f"Loaded auxiliary weights from '{path.name}'."
            return True
        except Exception as exc:
            self._model = None
            self.status_message = f"Failed to load auxiliary weights '{path.name}': {exc}"
            return False

    def detect_candidates(self, image_bgr: np.ndarray) -> List[CandidateObject]:
        """Run optional auxiliary detection/segmentation and map labels to categories."""
        if self._model is None:
            return []

        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        img_h, img_w = image_bgr.shape[:2]
        raw_results = self._model.predict(
            source=rgb,
            conf=self.config.aux_confidence,
            iou=self.config.aux_iou,
            imgsz=self.config.aux_imgsz,
            device=self.config.aux_device,
            verbose=False,
        )
        if not raw_results:
            return []

        res = raw_results[0]
        boxes = getattr(res, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []

        masks_obj = getattr(res, "masks", None)
        masks_data = getattr(masks_obj, "data", None) if masks_obj is not None else None
        names = getattr(self._model, "names", {}) or {}

        def _to_np(val: Any) -> np.ndarray:
            if hasattr(val, "cpu"):
                val = val.cpu()
            if hasattr(val, "numpy"):
                return val.numpy()
            return np.asarray(val)

        xyxy_arr = _to_np(boxes.xyxy)
        conf_arr = _to_np(boxes.conf)
        cls_arr = _to_np(boxes.cls)
        mask_arr = _to_np(masks_data) if masks_data is not None else None

        candidates: List[CandidateObject] = []
        for idx in range(len(xyxy_arr)):
            cid = int(cls_arr[idx])
            raw_label = str(names.get(cid, f"class_{cid}")).strip().lower()
            category = self.config.class_category_map.get(raw_label)
            if category is None:
                # Ignore unmapped non-obstruction classes rather than forcing false alerts.
                continue

            x1, y1, x2, y2 = (int(round(float(v))) for v in xyxy_arr[idx][:4])
            x1 = max(0, min(x1, img_w))
            y1 = max(0, min(y1, img_h))
            x2 = max(0, min(x2, img_w))
            y2 = max(0, min(y2, img_h))
            if x2 <= x1 or y2 <= y1:
                continue

            seg_mask: Optional[np.ndarray] = None
            if mask_arr is not None and idx < len(mask_arr):
                raw_m = (mask_arr[idx] > 0.5).astype(np.uint8)
                if raw_m.shape != (img_h, img_w):
                    seg_mask = cv2.resize(
                        raw_m, (img_w, img_h), interpolation=cv2.INTER_NEAREST
                    )
                else:
                    seg_mask = raw_m

            candidates.append(
                CandidateObject(
                    object_id=f"aux_{idx}",
                    raw_label=raw_label,
                    category=category,
                    confidence=float(conf_arr[idx]),
                    bbox=(x1, y1, x2, y2),
                    mask=seg_mask,
                )
            )
        return candidates
