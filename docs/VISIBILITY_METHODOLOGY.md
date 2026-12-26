# RoadSafe AI – Visibility & Condition Assessment Methodology (Module 4)

All assessments in `modules/visibility/` are **explainable, deterministic
OpenCV/NumPy image-quality measurements and conservative multi-metric heuristics**.
No trained physical-damage classifier or segmentation model is bundled; every
output explicitly sets `model_prediction_used: false` and distinguishes measured
pixel properties from model predictions.

---

## 1. ROI Extraction & Pre-Processing (`roi.py`)

- Extracts two non-mutating crops from Module 2's bounding box:
  1. **Tight sign ROI** — excludes surrounding road/sky pixels so colour, contrast,
     and fading statistics reflect the sign surface.
  2. **Padded context ROI** (default `padding_ratio: 0.18`) — used to estimate
     surrounding background brightness for backlighting detection.
- Detects partial boundary truncation when the raw box touches image borders.
- Scales very small or oversized crops into `[64, 256]` px for consistent spatial
  derivative metrics while **recording colour/saturation on the original tight crop**.

---

## 2. Measured Image-Quality Properties (`analyzer.py`)

| Metric | Method | Purpose | Default Threshold |
|---|---|---|---|
| **Mean brightness** | Mean grayscale pixel intensity (`0–255`) | Low-light / overexposure indicator | `45.0 – 215.0` |
| **RMS contrast** | Standard deviation of grayscale intensities | Contrast spread | `>= 28.0` |
| **Percentile contrast** | `P95 − P5` grayscale intensity spread | Outlier-robust contrast check | `>= 65.0` |
| **Laplacian variance** | `var(Laplacian(gray))` | Blur indicator (requires Tenengrad or edge-density agreement) | `>= 80.0` |
| **Tenengrad sharpness** | Mean squared normalised Sobel gradient (`ksize=3`, `/8.0`) | Edge-sharpness indicator | `>= 60.0` |
| **Edge density** | Fraction of Canny (`80, 180`) edge pixels | Structural detail descriptor | Informational |
| **Noise proxy** | Immerkaer (1996) high-frequency Laplacian estimator | Sensor noise / compression artifact proxy | `<= 12.0` |
| **Mean saturation** | Mean HSV `S` channel (`0–255`) | Colour richness / fading proxy | `>= 35.0` |
| **Vivid pixel ratio** | Fraction of pixels with `S >= 90` | Protects white/black sign regions from false fading alerts | `>= 0.08` |
| **Resolution** | Original tight crop pixel area | Flags distant/tiny sign crops (`< 40×40 px`) | `>= 1600 px²` |

---

## 3. Environmental Visibility Proxies

- **Low-light / dark exposure:** `mean_brightness < 45` or `dark_pixel_ratio (> <35) > 0.45`.
- **Bright glare / overexposure:** `mean_brightness > 215` or clipped highlights (`>= 250`) ratio `> 0.65` (so legitimate white retroreflective sign backgrounds are not falsely flagged as glare).
- **Uneven illumination:** Std dev of mean brightness across 2×2 sign quadrants `> 45`.
- **Possible backlighting:** Context ring brightness minus inner sign brightness `> 45` while inner sign is dim (`< 130`).
- **Possible haze/fog-like degradation:** Combined dark-channel 20th-percentile floor and compressed RMS contrast (`haze_index > 0.62`).

---

## 4. Multi-Metric Heuristic Rules & Anti-False-Alert Safeguards

- **No single metric triggers definitive damage claims:**
  - *Possible blur* requires **both** low Laplacian variance **and** low Tenengrad sharpness (and skips very low-resolution crops).
  - *Possible low contrast* requires **both** low RMS contrast **and** low P95−P5 spread.
  - *Possible fading* is suppressed under dark/glare conditions and requires both low mean saturation and low vivid pixel ratio.
  - *Potential surface irregularity* is flagged only when block-wise variance dispersion is elevated alongside uneven illumination or noise, and always carries `requires_manual_verification: true`.
- **Temporal aggregation (`temporal.py`):** When linked to Module 3's `track_id`, selects the **highest-quality observation** (well-exposed, largest, sharpest, highest contrast) and distinguishes **transient** issues (e.g., 1-frame motion blur) from **persistent** issues (`>= 50%` of observations across `>= 2` frames).

---

## 5. Known Limitations & Assumptions

- **No trained damage classifier:** Tears, rust, graffiti, stickers, and geometric bending cannot be reliably distinguished from shadows, rain streaks, or background clutter without labelled physical-damage training data.
- **Colour-neutral signs:** Legitimately black-and-white signs (e.g., *Speed Limit* outer/inner regions, *End of Restriction*) have naturally lower mean saturation and may trigger conservative `Possible fading` notes requiring human confirmation.
- **Threshold calibration:** Default thresholds in `models/model_config/visibility_thresholds.yaml` are sensible starting points for general RGB imagery and should be calibrated empirically on manually labelled Indian road-sign images once available.
- **No fabricated accuracy:** Precision/recall/F1 against human condition ratings are not reported until a labelled validation set is supplied.
