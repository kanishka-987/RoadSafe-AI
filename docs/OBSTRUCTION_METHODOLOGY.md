# RoadSafe AI – Obstruction Detection Methodology (Module 5)

Module 5 (`modules/obstruction/`) combines three complementary, honestly
labelled evidence sources without assuming general-purpose YOLO weights cover
every roadside obstruction class:

---

## 1. Evidence Sources & Supported Categories

| Source | Supported Categories | Measurement Basis | Availability |
|---|---|---|---|
| **Spatial / Geometric Overlap (`spatial.py`)** | `other_traffic_sign`, plus any supplied candidate object | `bounding_box_approximation` (or `segmentation_mask` if mask provided) | Always active |
| **Vegetation Mask (`vegetation.py`)** | `vegetation` (foliage/branches crossing the sign border) | `hsv_exg_vegetation_mask` (pixel ratio) | Always active |
| **Auxiliary Detector / Segmenter (`detector_adapter.py`)** | Configured via `models/model_config/obstruction_config.yaml` (COCO-style models cover vehicles/persons **only**; poles, banners, and branches require custom-trained weights) | `bounding_box_approximation` or `segmentation_mask` | Optional (`enabled: false` by default; no weights bundled) |

---

## 2. Anti-False-Positive Safeguards

1. **Nearby ≠ Obstructed:** Objects adjacent to a sign with zero or below-threshold
   overlap are recorded with `relative_position: nearby_*` and
   `is_potential_obstruction: false`.
2. **Depth-Ambiguity Guard:** When a large object box encloses `>= 90%` of the sign
   box and covers `>= 3x` its area (e.g., a parked bus or wall *behind* a mounted
   sign), it is flagged as `uncertain` (`is_depth_ambiguous: true`) for manual
   verification—never asserted to be occluding the sign.
3. **Boundary-Crossing Check for Foliage:** Green pixels inside a sign ROI only
   trigger vegetation obstruction when exterior foliage crosses the sign boundary
   (protecting green sign paint from false alerts). Green-background informatory
   signs (*direction/destination/expressway*) are skipped by default.
4. **Small-Sign Guard:** Signs smaller than `1600 px²` (~`40×40 px`) are labelled
   `uncertain` with `manual_verification_status: required`.
5. **Temporal Deduplication (`temporal.py`):** Across Module 3 tracked frames,
   distinguishes `persistent_obstruction`, `temporary_obstruction`,
   `one_frame_anomaly`, `uncertain_obstruction`, and `no_obstruction_detected`.

---

## 3. Dataset Requirements for Custom Obstruction Weights

To move beyond vehicle/person context + HSV/ExG vegetation masks toward reliable
pole, tree-branch, banner, and billboard occlusion detection, train a lightweight
instance-segmentation model (e.g., `yolov8n-seg.pt`) on annotated Indian roadside
imagery containing pixel masks for:
`tree_branch`, `vegetation`, `pole`, `advertisement_board`, `parked_vehicle`, and
`other_roadside_object`, with a leak-free held-out test split.

---

## 4. Known Limitations

- **Bounding-box approximations:** Without segmentation masks, overlap ratio is
  computed from 2D axis-aligned rectangles and is **not** a true 3D occlusion
  percentage (`estimated_visible_ratio` is explicitly left `null`).
- **Colour-based foliage heuristic:** Shadows, green billboards, or non-green dry
  branches can cause false positives or false negatives in the HSV+ExG mask check.
- **No bundled auxiliary weights:** No obstruction precision/recall/FPR metrics on
  real road datasets are claimed until a labelled evaluation set is provided.
