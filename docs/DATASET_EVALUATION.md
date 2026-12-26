# RoadSafe AI – Public Traffic Sign Dataset Evaluation

This document evaluates publicly available traffic-sign datasets for **Module 2**
prior to downloading any large files. **No large datasets have been downloaded
automatically** to respect disk space and licensing review.

> **Important:** None of the publicly available datasets cleanly covers every
> single one of the 17 proposed Indian traffic-sign classes out of the box (for
> example, temporary work-zone signs like *diversion ahead* and *lane closed*, or
> regional surface warnings like *falling rocks* and *loose gravel*, are frequently
> sparse or absent). Class coverage must be audited after selecting/staging a dataset.

---

## Comparison Summary

| Dataset | Source / Scope | License | Annotation Format | Approx. Scale | YOLO Compatibility | Class Coverage vs RoadSafe AI | Key Risks / Notes |
|---|---|---|---|---|---|---|---|
| **Traffic Signs Dataset (Indian Roads)** | Kaggle (community YOLO split) | MIT (verify dataset card before release) | YOLO `.txt` | Varies by mirror | Direct | Typically **5 broad macro-classes** (regulatory, mandatory, warning, informatory, general) | Coarse classes do **not** distinguish specific signs like *school ahead* vs *narrow bridge* |
| **Indian Expressway Traffic Sign Dataset** | GitHub (`Boggartfly`) | Verify repo `LICENSE` before use | YOLO `.txt` | Small/medium expressway subset | Direct | ~21 specific expressway classes (*bump*, *speed limits*, *no entry*, *no parking*, etc.) | Strong Indian expressway appearance; limited rural/temporary/surface hazard coverage |
| **Custom Indian Traffic Sign Dataset** | Kaggle / Roboflow export | CC BY-SA 4.0 (verify card) | COCO / YOLO | ~7,800 images (includes augmentations) | High | Broad Indian sign subset | **Leakage risk:** pre-augmented datasets must be deduplicated/grouped before train/val/test splitting |
| **India Traffic Sign Dataset (Roboflow Universe)** | Roboflow Universe | CC BY 4.0 (varies by project) | YOLO v5/v8/COCO/VOC | Thousands of images | Direct | Multiple Indian road classes (*no entry*, *pedestrian crossing*, *speed limit*, etc.) | Verify exact project license, image quality, and label accuracy per export |
| **Indian Traffic Sign Dataset (DataCluster / Community)** | Kaggle / GitHub | Mixed (research/open subsets; commercial license for full packs) | YOLO / COCO / VOC | ~2,000–9,000+ images | High | Up to ~70 metropolitan/rural classes | Check commercial restrictions; some rare hazard classes have very few samples |
| **Mapillary Traffic Sign Dataset (MTSD)** | Mapillary Research | **CC BY-NC-SA** (academic/non-commercial only) | Custom JSON (`ymin/xmin/ymax/xmax`, flags: `occluded`, `ambiguous`) | ~52,453 fully annotated + ~47,547 partial (~105k total, multi-GB) | Requires JSON → YOLO conversion | 313 global classes; strong coverage of geometry/surface/regulatory signs | Very large download (unsuitable for limited laptop storage without subsetting); **non-commercial** license; global (non-India-specific) sign appearance |

---

## Recommended Strategy for This Project

1. **Primary Indian appearance base (small–medium storage footprint):**
   Select an open-licensed Indian YOLO dataset (**CC BY 4.0** or **MIT**) from
   Roboflow Universe / Kaggle / GitHub that contains specific sign classes (not just
   5 macro categories). Inspect its `LICENSE` and class distribution first.
2. **Initial 12-class target profile:**
   Start with the 12 core classes configured in
   `models/model_config/roadsafe_detection.yaml`:
   `sharp_curve`, `steep_descent`, `narrow_bridge`, `road_narrows`,
   `slippery_road`, `uneven_road`, `pedestrian_crossing`, `school_ahead`,
   `crossroad`, `speed_limit`, `no_entry`, `no_overtaking`.
3. **Optional supplemental data for rare classes:**
   For classes poorly represented in Indian public sets (*loose gravel*,
   *falling rocks*, *cattle crossing*, *diversion ahead*, *lane closed*), keep them
   under `extended_classes` until sufficient verified images (target ≥ 50–100
   instances per class) are collected from permitted sources or field surveys.
4. **Leakage prevention (mandatory):**
   Always run `python -m modules.detection.dataset_prep` on raw **un-augmented**
   images whenever possible. The pipeline deduplicates by SHA-256 content hash and
   supports group-prefix splitting so consecutive video frames or identical images
   cannot leak across `train`, `val`, and `test`.
5. **Storage check before downloading:**
   Ensure at least **3–5 GB** free disk space before staging a medium Indian dataset
   (~0.3–1.5 GB zip + extracted images + YOLO cache + training checkpoints). Do
   **not** download full MTSD onto an 8 GB RAM / limited-disk Windows laptop.
