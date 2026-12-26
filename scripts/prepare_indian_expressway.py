"""Prepare the MIT-licensed Indian Expressway Traffic Sign Dataset for RoadSafe AI.

Source: https://github.com/Boggartfly/Indian-Expressway-Traffic-Sign-Dataset
License: MIT (Copyright (c) 2024 Parth Sane and Vivek Joshi)

Safeguards:
- Preserves `data/raw/indian_expressway/` untouched.
- Deduplicates identical images by SHA-256 hash.
- Maps 11 directly aligned Indian expressway sign labels to 5 canonical
  RoadSafe AI IRC:67-aligned taxonomy classes (`sharp_curve`, `steep_descent`,
  `uneven_road`, `speed_limit`, `no_overtaking`).
- Keeps unmapped/background images as negative samples so the detector learns
  to suppress false positives on empty road scenes.
- Uses a deterministic stratified 70/15/15 split (`seed=42`) ensuring every
  class appears in `train`, `val`, and `test`, with zero SHA-256 leakage.
"""

from __future__ import annotations

import hashlib
import json
import random
import shutil
from collections import Counter
from pathlib import Path
from typing import Dict, List


RAW_ROOT = Path("data/raw/indian_expressway")
OUT_ROOT = Path("data/traffic_signs")
BACKUP_YAML = Path("outputs/audit_backups/dataset.yaml.bak")

TARGET_NAMES: Dict[int, str] = {
    0: "sharp_curve",
    1: "steep_descent",
    2: "uneven_road",
    3: "speed_limit",
    4: "no_overtaking",
}

RAW_TO_TARGET: Dict[int, int] = {
    6: 0, 12: 0,                              # Left Curve, Right Curve -> sharp_curve
    17: 1,                                    # Steep decent -> steep_descent
    1: 2,                                     # Bump -> uneven_road
    2: 3, 13: 3, 14: 3, 15: 3, 16: 3, 18: 3,  # All speed limits -> speed_limit
    7: 4,                                     # No Passing -> no_overtaking
}

RAW_CLASS_LABELS: Dict[int, str] = {
    1: "Bump",
    2: "Car Speed 100",
    6: "Left Curve",
    7: "No Passing",
    12: "Right Curve",
    13: "Speed 100",
    14: "Speed 30",
    15: "Speed 50",
    16: "Speed 80",
    17: "Steep decent",
    18: "Truck Speed 80",
}

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main() -> int:
    if not RAW_ROOT.is_dir():
        raise FileNotFoundError(f"Raw dataset directory not found: {RAW_ROOT.resolve()}")

    yaml_path = OUT_ROOT / "dataset.yaml"
    if yaml_path.is_file() and not BACKUP_YAML.exists():
        BACKUP_YAML.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(yaml_path, BACKUP_YAML)

    records: List[Dict] = []
    seen_hashes: Dict[str, Path] = {}
    dups_removed: List[Dict[str, str]] = []
    unmapped_box_count = 0

    for split in ("train", "validation", "test"):
        sp = RAW_ROOT / split
        if not sp.is_dir():
            continue
        imgs = sorted(p for p in sp.rglob("*") if p.suffix.lower() in IMG_EXTS)
        lbls = {p.stem: p for p in sp.rglob("*.txt")}
        for ip in imgs:
            digest = hashlib.sha256(ip.read_bytes()).hexdigest()
            if digest in seen_hashes:
                dups_removed.append(
                    {
                        "duplicate": str(ip),
                        "kept": str(seen_hashes[digest]),
                        "sha256_prefix": digest[:16],
                    }
                )
                continue
            seen_hashes[digest] = ip
            lp = lbls.get(ip.stem)
            mapped_lines: List[str] = []
            present_classes = set()
            if lp and lp.is_file():
                for line in lp.read_text(encoding="utf-8").splitlines():
                    parts = line.strip().split()
                    if len(parts) != 5:
                        continue
                    raw_cid = int(parts[0])
                    if raw_cid in RAW_TO_TARGET:
                        new_cid = RAW_TO_TARGET[raw_cid]
                        mapped_lines.append(f"{new_cid} " + " ".join(parts[1:]))
                        present_classes.add(new_cid)
                    else:
                        unmapped_box_count += 1
            records.append(
                {
                    "img_path": ip,
                    "orig_split": split,
                    "sha256": digest,
                    "mapped_lines": mapped_lines,
                    "classes": sorted(present_classes),
                }
            )

    rng = random.Random(42)
    rng.shuffle(records)

    class_total: Counter = Counter()
    for r in records:
        for c in r["classes"]:
            class_total[c] += 1

    # Distribute rarest classes first so every class appears in val and test
    records.sort(
        key=lambda r: (
            min((class_total[c] for c in r["classes"]), default=9999),
            len(r["classes"]) == 0,
        )
    )

    assigned: Dict[str, List[Dict]] = {"train": [], "val": [], "test": []}
    split_cls: Dict[str, Counter] = {"train": Counter(), "val": Counter(), "test": Counter()}
    ratios = {"train": 0.70, "val": 0.15, "test": 0.15}
    total_n = len(records)

    for r in records:
        if not r["classes"]:
            chosen = min(
                ("train", "val", "test"),
                key=lambda s: (len(assigned[s]) / max(1, total_n)) - ratios[s],
            )
        else:
            rarest = min(r["classes"], key=lambda c: class_total[c])
            if class_total[rarest] >= 3 and split_cls["val"][rarest] == 0:
                chosen = "val"
            elif class_total[rarest] >= 3 and split_cls["test"][rarest] == 0:
                chosen = "test"
            else:
                def _score(s: str) -> tuple[float, float]:
                    cls_gap = split_cls[s][rarest] / max(1.0, class_total[rarest] * ratios[s])
                    sz_gap = len(assigned[s]) / max(1.0, total_n * ratios[s])
                    return (cls_gap, sz_gap)
                chosen = min(("train", "val", "test"), key=_score)
        assigned[chosen].append(r)
        for c in r["classes"]:
            split_cls[chosen][c] += 1

    # Reset only prepared split folders (data/raw stays untouched)
    for split in ("train", "val", "test"):
        for sub in ("images", "labels"):
            d = OUT_ROOT / split / sub
            d.mkdir(parents=True, exist_ok=True)
            for old in d.iterdir():
                if old.name != ".gitkeep" and old.is_file():
                    old.unlink()

    split_stats: Dict[str, Dict] = {}
    split_hashes: Dict[str, set[str]] = {}
    for split, items in assigned.items():
        box_counts: Counter = Counter()
        bg_count = 0
        split_hashes[split] = set()
        for idx, r in enumerate(items):
            orig = r["orig_split"]
            h8 = r["sha256"][:8]
            ext = r["img_path"].suffix.lower()
            safe_stem = f"{orig}_{idx:04d}_{h8}"
            shutil.copy2(r["img_path"], OUT_ROOT / split / "images" / f"{safe_stem}{ext}")
            lbl_text = "\n".join(r["mapped_lines"]) + ("\n" if r["mapped_lines"] else "")
            (OUT_ROOT / split / "labels" / f"{safe_stem}.txt").write_text(
                lbl_text, encoding="utf-8"
            )
            split_hashes[split].add(r["sha256"])
            if not r["mapped_lines"]:
                bg_count += 1
            for line in r["mapped_lines"]:
                box_counts[int(line.split()[0])] += 1
        split_stats[split] = {
            "images": len(items),
            "background_images": bg_count,
            "total_boxes": sum(box_counts.values()),
            "class_boxes": {TARGET_NAMES[k]: box_counts[k] for k in sorted(TARGET_NAMES)},
        }

    leakage = {
        "train_val": len(split_hashes["train"] & split_hashes["val"]),
        "train_test": len(split_hashes["train"] & split_hashes["test"]),
        "val_test": len(split_hashes["val"] & split_hashes["test"]),
    }

    yaml_text = (
        f"path: {OUT_ROOT.resolve().as_posix()}\n"
        "train: train/images\n"
        "val: val/images\n"
        "test: test/images\n"
        f"nc: {len(TARGET_NAMES)}\n"
        "names:\n"
        + "\n".join(f"  {k}: {v}" for k, v in TARGET_NAMES.items())
        + "\n"
    )
    yaml_path.write_text(yaml_text, encoding="utf-8")

    report = {
        "source_repo": "https://github.com/Boggartfly/Indian-Expressway-Traffic-Sign-Dataset",
        "license": "MIT (Copyright (c) 2024 Parth Sane and Vivek Joshi)",
        "capture_location": "Mumbai-Pune Expressway, Maharashtra, India (Garmin dashcam)",
        "raw_images_total": len(records) + len(dups_removed),
        "unique_images_used": len(records),
        "duplicates_removed_count": len(dups_removed),
        "duplicates_removed": dups_removed,
        "unmapped_boxes_excluded": unmapped_box_count,
        "target_classes": TARGET_NAMES,
        "raw_to_target_mapping": {
            f"{k} ({RAW_CLASS_LABELS[k]})": TARGET_NAMES[v]
            for k, v in RAW_TO_TARGET.items()
        },
        "sha256_cross_split_leakage": leakage,
        "splits": split_stats,
    }
    report_path = OUT_ROOT / "preparation_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
