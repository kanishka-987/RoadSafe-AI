"""Build occlusion- & lighting-augmented TRAINING set from real Indian Expressway splits.

Strictly preserves:
  - `data/raw/indian_expressway/` untouched
  - `data/traffic_signs/val/` and `data/traffic_signs/test/` untouched (ZERO leakage!)
  - Only augments `data/traffic_signs/train/` into `data/traffic_signs_v2/train/`
  - Also creates a separate, clearly labelled SEMI-SYNTHETIC occluded test set
    (`data/traffic_signs_v2/test_occluded_eval/`) derived from real `test/` images
    strictly for before-and-after occluded-sign evaluation (NEVER used in training).
"""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np


SRC_ROOT = Path("data/traffic_signs")
OUT_ROOT = Path("data/traffic_signs_v2")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _paint_branch_foliage_occlusion(
    img_bgr: np.ndarray,
    box_xyxy: Tuple[int, int, int, int],
    rng: np.random.Generator,
    mode: str = "foliage",
) -> np.ndarray:
    """Apply realistic organic branch/leaf/pole occlusion covering ~20–45% of box."""
    out = img_bgr.copy()
    x1, y1, x2, y2 = box_xyxy
    bw = max(6, x2 - x1)
    bh = max(6, y2 - y1)
    h, w = out.shape[:2]

    # Pick upper-right, upper-left, or bottom edge corner to occlude partially
    corner = int(rng.integers(0, 3))
    cx = x2 if corner == 0 else (x1 if corner == 1 else (x1 + x2) // 2)
    cy = y1 if corner in (0, 1) else y2

    if mode == "pole":
        px = int(x1 + bw * rng.uniform(0.28, 0.72))
        pw = max(2, int(bw * rng.uniform(0.10, 0.20)))
        cv2.rectangle(out, (max(0, px - pw), max(0, y1 - bh)), (min(w - 1, px + pw), min(h - 1, y2 + bh)), (72, 76, 82), -1)
        return out

    # Thin woody branch reaching across sign edge
    bx0 = min(w - 1, max(0, cx + int(bw * rng.choice([-1.2, 1.2]))))
    by0 = min(h - 1, max(0, cy - int(bh * 0.6)))
    bx1 = min(w - 1, max(0, (x1 + x2) // 2 + int(bw * rng.uniform(-0.15, 0.15))))
    by1 = min(h - 1, max(0, (y1 + y2) // 2 + int(bh * rng.uniform(-0.15, 0.15))))
    cv2.line(out, (bx0, by0), (bx1, by1), (38, 52, 68), max(1, int(min(bw, bh) * 0.10)), cv2.LINE_AA)

    # Organic dark/olive/bright green leaves clustering around the branch end
    n_leaves = int(rng.integers(5, 11))
    for _ in range(n_leaves):
        lx = int(np.clip(rng.normal((cx + bx1) * 0.5, bw * 0.22), 0, w - 1))
        ly = int(np.clip(rng.normal((cy + by1) * 0.5, bh * 0.22), 0, h - 1))
        rx = max(2, int(bw * rng.uniform(0.14, 0.26)))
        ry = max(2, int(bh * rng.uniform(0.10, 0.20)))
        ang = float(rng.uniform(0, 180))
        g = int(rng.integers(75, 155))
        r = int(rng.integers(18, 52))
        b = int(rng.integers(14, 42))
        cv2.ellipse(out, (lx, ly), (rx, ry), ang, 0, 360, (b, g, r), -1, cv2.LINE_AA)
    return out


def _read_yolo_boxes(lbl_path: Path, w: int, h: int) -> List[Tuple[int, int, int, int]]:
    boxes: List[Tuple[int, int, int, int]] = []
    if not lbl_path.is_file():
        return boxes
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        ps = line.split()
        if len(ps) != 5:
            continue
        xc, yc, bw, bh = map(float, ps[1:])
        x1 = max(0, int((xc - bw / 2) * w))
        y1 = max(0, int((yc - bh / 2) * h))
        x2 = min(w - 1, int((xc + bw / 2) * w))
        y2 = min(h - 1, int((yc + bh / 2) * h))
        if x2 > x1 + 3 and y2 > y1 + 3:
            boxes.append((x1, y1, x2, y2))
    return boxes


def main() -> int:
    rng = np.random.default_rng(42)
    py_rng = random.Random(42)

    for sub in ("train/images", "train/labels", "val/images", "val/labels", "test/images", "test/labels", "test_occluded_eval/images", "test_occluded_eval/labels"):
        d = OUT_ROOT / sub
        d.mkdir(parents=True, exist_ok=True)
        for old in d.iterdir():
            if old.name != ".gitkeep" and old.is_file():
                old.unlink()

    # Copy untouched val & test splits identically
    counts = {}
    for split in ("val", "test"):
        imgs = sorted(p for p in (SRC_ROOT / split / "images").iterdir() if p.suffix.lower() in IMG_EXTS)
        for ip in imgs:
            shutil.copy2(ip, OUT_ROOT / split / "images" / ip.name)
            lp = SRC_ROOT / split / "labels" / f"{ip.stem}.txt"
            if lp.is_file():
                shutil.copy2(lp, OUT_ROOT / split / "labels" / lp.name)
        counts[split] = len(imgs)

    # Copy all original train images + build occlusion & low-light/contrast augmentations
    tr_imgs = sorted(p for p in (SRC_ROOT / "train" / "images").iterdir() if p.suffix.lower() in IMG_EXTS)
    sign_tr_imgs = []
    for ip in tr_imgs:
        shutil.copy2(ip, OUT_ROOT / "train/images" / ip.name)
        lp = SRC_ROOT / "train/labels" / f"{ip.stem}.txt"
        if lp.is_file():
            shutil.copy2(lp, OUT_ROOT / "train/labels" / lp.name)
            if lp.read_text(encoding="utf-8").strip():
                sign_tr_imgs.append(ip)

    occ_created = 0
    low_created = 0
    # Augment every sign-bearing training image with organic foliage/pole occlusion (capped at 140)
    py_rng.shuffle(sign_tr_imgs)
    for idx, ip in enumerate(sign_tr_imgs[:140]):
        bgr = cv2.imread(str(ip))
        lp = SRC_ROOT / "train/labels" / f"{ip.stem}.txt"
        h, w = bgr.shape[:2]
        boxes = _read_yolo_boxes(lp, w, h)
        if not boxes:
            continue
        aug = bgr
        mode = "pole" if (idx % 5 == 0) else "foliage"
        for b in boxes:
            aug = _paint_branch_foliage_occlusion(aug, b, rng, mode=mode)
        out_stem = f"occ_{ip.stem}"
        cv2.imwrite(str(OUT_ROOT / "train/images" / f"{out_stem}.jpg"), aug, [cv2.IMWRITE_JPEG_QUALITY, 92])
        shutil.copy2(lp, OUT_ROOT / "train/labels" / f"{out_stem}.txt")
        occ_created += 1

    # Low-light / mild blur augmentation on 50 sign-bearing train images
    for idx, ip in enumerate(sign_tr_imgs[:50]):
        bgr = cv2.imread(str(ip))
        lp = SRC_ROOT / "train/labels" / f"{ip.stem}.txt"
        if idx % 2 == 0:
            aug = np.clip(bgr.astype(np.float32) * float(rng.uniform(0.45, 0.72)), 0, 255).astype(np.uint8)
            tag = "lowlight"
        else:
            aug = cv2.GaussianBlur(bgr, (5, 5), 1.2)
            tag = "blur"
        out_stem = f"{tag}_{ip.stem}"
        cv2.imwrite(str(OUT_ROOT / "train/images" / f"{out_stem}.jpg"), aug, [cv2.IMWRITE_JPEG_QUALITY, 92])
        shutil.copy2(lp, OUT_ROOT / "train/labels" / f"{out_stem}.txt")
        low_created += 1

    # Build separate semi-synthetic occluded held-out evaluation set from REAL test/ images
    te_imgs = sorted(p for p in (SRC_ROOT / "test/images").iterdir() if p.suffix.lower() in IMG_EXTS)
    occ_eval_count = 0
    for idx, ip in enumerate(te_imgs):
        lp = SRC_ROOT / "test/labels" / f"{ip.stem}.txt"
        if not lp.is_file() or not lp.read_text(encoding="utf-8").strip():
            continue
        bgr = cv2.imread(str(ip))
        h, w = bgr.shape[:2]
        boxes = _read_yolo_boxes(lp, w, h)
        if not boxes:
            continue
        aug = bgr
        for b in boxes:
            aug = _paint_branch_foliage_occlusion(aug, b, np.random.default_rng(1000 + idx), mode="foliage")
        cv2.imwrite(str(OUT_ROOT / "test_occluded_eval/images" / f"occ_eval_{ip.stem}.jpg"), aug, [cv2.IMWRITE_JPEG_QUALITY, 92])
        shutil.copy2(lp, OUT_ROOT / "test_occluded_eval/labels" / f"occ_eval_{ip.stem}.txt")
        occ_eval_count += 1

    yaml_text = (
        f"path: {OUT_ROOT.resolve().as_posix()}\n"
        "train: train/images\n"
        "val: val/images\n"
        "test: test/images\n"
        "nc: 5\n"
        "names:\n"
        "  0: sharp_curve\n"
        "  1: steep_descent\n"
        "  2: uneven_road\n"
        "  3: speed_limit\n"
        "  4: no_overtaking\n"
    )
    (OUT_ROOT / "dataset.yaml").write_text(yaml_text, encoding="utf-8")

    summary = {
        "train_original_images": len(tr_imgs),
        "train_occlusion_augmented": occ_created,
        "train_lowlight_blur_augmented": low_created,
        "train_total_images": len(tr_imgs) + occ_created + low_created,
        "val_untouched_real": counts["val"],
        "test_untouched_real": counts["test"],
        "test_occluded_eval_semi_synthetic": occ_eval_count,
    }
    (OUT_ROOT / "augmentation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
