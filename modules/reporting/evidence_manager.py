"""SHA-256 deduplicated evidence file manager under `outputs/evidence/`."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path
from typing import Optional, Tuple

from modules.reporting.database import InspectionDatabase, safe_output_path
from modules.reporting.storage import sanitize_inspection_id


def compute_sha256(path: Path, chunk_size: int = 65536) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def store_evidence_file(
    source_path: Path,
    inspection_id: str,
    evidence_type: str,
    evidence_root: Path,
    db: Optional[InspectionDatabase] = None,
) -> Tuple[Path, bool]:
    """Copy evidence into `outputs/evidence/<inspection_id>/` without duplicates.

    Preserves the original source file untouched and rejects unsafe filenames.
    Returns `(stored_path, was_newly_stored)`.
    """
    src = Path(source_path)
    if not src.is_file():
        raise FileNotFoundError(f"Evidence source file not found: '{src}'.")

    safe_id = sanitize_inspection_id(inspection_id)
    insp_dir = Path(evidence_root) / safe_id
    insp_dir.mkdir(parents=True, exist_ok=True)
    digest = compute_sha256(src)

    if db is not None:
        existing_path, is_new = db.register_evidence_file(safe_id, evidence_type, insp_dir / src.name, digest)
        if not is_new and Path(existing_path).is_file():
            return Path(existing_path), False

    # Avoid duplicating identical content already stored in the same inspection folder.
    for existing in insp_dir.iterdir():
        if existing.is_file() and compute_sha256(existing) == digest:
            return existing, False

    dest = safe_output_path(insp_dir, src.name)
    counter = 1
    while dest.exists():
        dest = safe_output_path(insp_dir, f"{dest.stem}_{counter}{dest.suffix}")
        counter += 1

    shutil.copy2(src, dest)
    return dest, True
