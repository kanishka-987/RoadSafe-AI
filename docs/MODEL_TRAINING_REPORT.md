# RoadSafe AI — Model Training Report

**Run Name:** `roadsafe_ie_yolov8n_v1`  
**Completed At:** `2026-12-25T20:51:18+00:00`  
**Run Directory:** [outputs/detection_runs/roadsafe_ie_yolov8n_v1/](file:///c:/Users/nkvka/OneDrive/Desktop/RoadSafe%20AI/outputs/detection_runs/roadsafe_ie_yolov8n_v1/)  
**Promoted Weights:** [models/weights/roadsafe_yolov8n.pt](file:///c:/Users/nkvka/OneDrive/Desktop/RoadSafe%20AI/models/weights/roadsafe_yolov8n.pt) (**`6.17 MB`**)

---

## 1. Environment & Hardware

- **Framework:** Ultralytics `8.4.257` · PyTorch `2.16.0+cpu` · Python `3.11.9`
- **Hardware:** `13th Gen Intel Core i5-1334U` (CPU-only, `cuda: False`), `7.69 GB` system RAM
- **Total Training Duration:** **`25m 53s`** (including validation & held-out test evaluation)

---

## 2. Training Configuration

Executed via the project's own trainer CLI:

```powershell
.\.venv\Scripts\python.exe -m modules.detection.trainer `
  --model outputs/detection_runs/_base/yolov8n.pt `
  --dataset-yaml data/traffic_signs/dataset.yaml `
  --epochs 25 --batch 4 --imgsz 416 --patience 10 `
  --seed 42 --device cpu `
  --run-name roadsafe_ie_yolov8n_v1 `
  --promote-to models/weights/roadsafe_yolov8n.pt
```

| Parameter | Value | Rationale |
|---|---|---|
| Base pretrained checkpoint | `yolov8n.pt` (`6.25 MB`, `nc=80` → `nc=5`) | Lightweight nano architecture for CPU laptops (kept in `_base/`, never placed in `models/weights/`) |
| Epochs | `25` (`patience=10`) | Realistic CPU runtime budget while allowing convergence |
| Batch size | `4` | Keeps memory footprint safe on 7.69 GB RAM host |
| Image size (`imgsz`) | `416` | ~2.4× faster than `640` on CPU with lower RAM pressure |
| Workers | `0` | Windows multiprocessing safety |
| Seed | `42` (`deterministic=True`) | Reproducible splits and training |
| Dataset YAML | `data/traffic_signs/dataset.yaml` | 5 Indian expressway classes (`220` train / `47` val / `47` test) |

---

## 3. Saved Training Artifacts

All artifacts are preserved in `outputs/detection_runs/roadsafe_ie_yolov8n_v1/`:

- **Checkpoints:** `weights/best.pt` (promoted to `models/weights/roadsafe_yolov8n.pt`), `weights/last.pt`
- **Metrics & Config:** `run_summary.json`, `val_metrics.json`, `test_metrics.json`, `args.yaml`, `results.csv`
- **Curves & Plots:** `results.svg`, `BoxF1_curve.svg`, `BoxPR_curve.svg`, `BoxP_curve.svg`, `BoxR_curve.svg`, `confusion_matrix.svg`, `confusion_matrix_normalized.svg`, `labels.jpg`
- **Visual Samples:** `train_batch*.jpg`, `val_batch*_labels.jpg`, `val_batch*_pred.jpg`

---

## 4. Training Trade-Offs & GPU Alternative

- Training at `imgsz=416` on CPU kept execution practical (`~26 min`), at the cost of lower recall on distant small objects (`97.7%` of boxes occupy `< 1%` of frame area).
- **Recommended next training run (on Google Colab / GPU):** train `yolov8n.pt` or `yolov8s.pt` at `imgsz=640`, `epochs=80–100`, `batch=16` on a larger multi-corridor Indian traffic-sign dataset covering all 12+ RoadSafe AI classes, including night/rain scenes.
