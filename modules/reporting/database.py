"""Safe SQLite persistence layer with versioned non-destructive migrations.

Preserves existing Module 9 JSON inspection records via one-way additive
migration without deleting or modifying any original JSON files.
"""

from __future__ import annotations

import json
import re
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from modules.reporting.storage import (
    StoredInspectionRecord,
    list_inspection_records,
    sanitize_inspection_id,
    utc_now_iso,
)


CURRENT_SCHEMA_VERSION = 2
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def safe_output_path(base_dir: Path, filename: str) -> Path:
    """Validate filename and guarantee resulting path stays strictly inside `base_dir`."""
    raw = filename.replace("\\", "/").strip()
    if not raw or ".." in raw.split("/") or raw.startswith("/") or ":" in raw:
        raise ValueError(f"Unsafe output filename rejected: '{filename}'.")
    clean = _SAFE_FILENAME_RE.sub("_", Path(raw).name).strip("._")
    if not clean:
        raise ValueError(f"Filename '{filename}' is invalid after sanitization.")
    resolved_base = Path(base_dir).resolve()
    target = (resolved_base / clean).resolve()
    if resolved_base not in target.parents:
        raise ValueError(f"Path traversal detected for filename '{filename}'.")
    return target


def validate_gps_pair(
    lat: Optional[float],
    lon: Optional[float],
) -> Tuple[Optional[float], Optional[float]]:
    """Validate optional WGS-84 coordinates; never invents missing coordinates."""
    if lat is None or lon is None:
        return None, None
    f_lat, f_lon = float(lat), float(lon)
    if not (-90.0 <= f_lat <= 90.0):
        raise ValueError(f"Latitude {f_lat} out of valid range [-90, 90].")
    if not (-180.0 <= f_lon <= 180.0):
        raise ValueError(f"Longitude {f_lon} out of valid range [-180, 180].")
    return f_lat, f_lon


class InspectionDatabase:
    """Transaction-safe SQLite database for RoadSafe AI inspection history."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._apply_migrations()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def get_schema_version(self) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT MAX(version) AS v FROM schema_migrations"
            ).fetchone()
            return int(row["v"]) if (row and row["v"] is not None) else 0

    def _apply_migrations(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    applied_at TEXT NOT NULL,
                    description TEXT NOT NULL
                )
                """
            )
            current = conn.execute(
                "SELECT MAX(version) AS v FROM schema_migrations"
            ).fetchone()
            current_ver = int(current["v"]) if (current and current["v"] is not None) else 0

            if current_ver < 1:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS inspections (
                        inspection_id TEXT PRIMARY KEY,
                        road_name TEXT NOT NULL,
                        segment_id TEXT NOT NULL,
                        location TEXT DEFAULT '',
                        inspection_date TEXT NOT NULL,
                        inspector_name TEXT NOT NULL,
                        inspector_org TEXT DEFAULT '',
                        input_type TEXT NOT NULL DEFAULT 'image',
                        status TEXT NOT NULL DEFAULT 'saved',
                        gps_lat REAL,
                        gps_lon REAL,
                        gps_end_lat REAL,
                        gps_end_lon REAL,
                        unique_signs_observed INTEGER NOT NULL DEFAULT 0,
                        total_detections INTEGER NOT NULL DEFAULT 0,
                        potential_deficiencies INTEGER NOT NULL DEFAULT 0,
                        pending_verifications INTEGER NOT NULL DEFAULT 0,
                        high_priority_findings INTEGER NOT NULL DEFAULT 0,
                        completed_actions INTEGER NOT NULL DEFAULT 0,
                        sign_class_counts_json TEXT NOT NULL DEFAULT '{}',
                        deficiency_category_counts_json TEXT NOT NULL DEFAULT '{}',
                        priority_counts_json TEXT NOT NULL DEFAULT '{}',
                        evidence_paths_json TEXT NOT NULL DEFAULT '[]',
                        notes TEXT DEFAULT '',
                        comments_json TEXT NOT NULL DEFAULT '[]',
                        module_outputs_json TEXT NOT NULL DEFAULT '{}',
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS findings (
                        finding_id TEXT NOT NULL,
                        inspection_id TEXT NOT NULL,
                        source_module TEXT DEFAULT '',
                        deficiency_category TEXT DEFAULT '',
                        sign_class TEXT DEFAULT '',
                        priority TEXT DEFAULT '',
                        confidence REAL,
                        verification_status TEXT DEFAULT 'pending',
                        action_status TEXT DEFAULT 'pending',
                        recommendation TEXT DEFAULT '',
                        explanation TEXT DEFAULT '',
                        frame_ref TEXT DEFAULT '',
                        evidence_path TEXT DEFAULT '',
                        gps_lat REAL,
                        gps_lon REAL,
                        timestamp TEXT DEFAULT '',
                        PRIMARY KEY (inspection_id, finding_id),
                        FOREIGN KEY (inspection_id) REFERENCES inspections(inspection_id) ON DELETE CASCADE
                    );

                    CREATE TABLE IF NOT EXISTS distance_records (
                        record_id TEXT PRIMARY KEY,
                        inspection_id TEXT NOT NULL,
                        sign_id TEXT DEFAULT '',
                        hazard_id TEXT DEFAULT '',
                        measurement_method TEXT DEFAULT '',
                        calculated_distance REAL,
                        units TEXT DEFAULT 'none',
                        uncertainty REAL,
                        reference_requirement TEXT DEFAULT '',
                        adequacy_assessment TEXT DEFAULT '',
                        FOREIGN KEY (inspection_id) REFERENCES inspections(inspection_id) ON DELETE CASCADE
                    );

                    CREATE TABLE IF NOT EXISTS evidence_files (
                        evidence_id TEXT PRIMARY KEY,
                        inspection_id TEXT NOT NULL,
                        evidence_type TEXT NOT NULL,
                        file_path TEXT NOT NULL,
                        sha256_hash TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        UNIQUE (inspection_id, sha256_hash),
                        FOREIGN KEY (inspection_id) REFERENCES inspections(inspection_id) ON DELETE CASCADE
                    );

                    CREATE TABLE IF NOT EXISTS report_references (
                        report_id TEXT PRIMARY KEY,
                        inspection_id TEXT NOT NULL,
                        report_format TEXT NOT NULL,
                        file_path TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        FOREIGN KEY (inspection_id) REFERENCES inspections(inspection_id) ON DELETE CASCADE
                    );

                    CREATE INDEX IF NOT EXISTS idx_inspections_date ON inspections(inspection_date);
                    CREATE INDEX IF NOT EXISTS idx_inspections_segment ON inspections(segment_id);
                    CREATE INDEX IF NOT EXISTS idx_findings_priority ON findings(priority);
                    """
                )
                conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at, description) VALUES (?, ?, ?)",
                    (1, utc_now_iso(), "Initial RoadSafe AI relational inspection schema"),
                )
                current_ver = 1

            if current_ver < 2:
                cols = {
                    row["name"]
                    for row in conn.execute("PRAGMA table_info(inspections)").fetchall()
                }
                if "inspector_verification_json" not in cols:
                    conn.execute(
                        "ALTER TABLE inspections ADD COLUMN inspector_verification_json TEXT NOT NULL DEFAULT '{}'"
                    )
                conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at, description) VALUES (?, ?, ?)",
                    (2, utc_now_iso(), "Add inspector_verification_json column (non-destructive)"),
                )

    def insert_inspection(
        self,
        record: StoredInspectionRecord,
        gps_lat: Optional[float] = None,
        gps_lon: Optional[float] = None,
        gps_end_lat: Optional[float] = None,
        gps_end_lon: Optional[float] = None,
        allow_overwrite: bool = False,
    ) -> str:
        """Store an inspection and its linked findings safely in a single transaction."""
        safe_id = sanitize_inspection_id(record.inspection_id)
        record.inspection_id = safe_id
        s_lat, s_lon = validate_gps_pair(gps_lat, gps_lon)
        e_lat, e_lon = validate_gps_pair(gps_end_lat, gps_end_lon)

        # Fallback: extract GPS only when explicitly stored in module_outputs
        gps_meta = record.module_outputs.get("gps", {}) if isinstance(record.module_outputs, dict) else {}
        if s_lat is None and isinstance(gps_meta, dict):
            s_lat, s_lon = validate_gps_pair(gps_meta.get("lat"), gps_meta.get("lon"))
            if e_lat is None:
                e_lat, e_lon = validate_gps_pair(gps_meta.get("end_lat"), gps_meta.get("end_lon"))

        with self._connect() as conn:
            exists = conn.execute(
                "SELECT 1 FROM inspections WHERE inspection_id = ?", (safe_id,)
            ).fetchone()
            if exists and not allow_overwrite:
                raise FileExistsError(
                    f"Inspection ID '{safe_id}' already exists in database."
                )

            now = utc_now_iso()
            record.updated_at = now
            ver_payload = (
                record.module_outputs.get("inspector_verification", {})
                if isinstance(record.module_outputs, dict)
                else {}
            )
            ver_json = json.dumps(ver_payload if isinstance(ver_payload, dict) else {})
            if exists and allow_overwrite:
                conn.execute(
                    """
                    UPDATE inspections SET
                        road_name = ?, segment_id = ?, location = ?, inspection_date = ?,
                        inspector_name = ?, inspector_org = ?, input_type = ?, status = ?,
                        gps_lat = ?, gps_lon = ?, gps_end_lat = ?, gps_end_lon = ?,
                        unique_signs_observed = ?, total_detections = ?, potential_deficiencies = ?,
                        pending_verifications = ?, high_priority_findings = ?, completed_actions = ?,
                        sign_class_counts_json = ?, deficiency_category_counts_json = ?,
                        priority_counts_json = ?, evidence_paths_json = ?, notes = ?,
                        comments_json = ?, module_outputs_json = ?,
                        inspector_verification_json = ?, updated_at = ?
                    WHERE inspection_id = ?
                    """,
                    (
                        record.road_name,
                        record.segment_id,
                        record.location,
                        record.inspection_date,
                        record.inspector_name,
                        record.inspector_org,
                        record.input_type,
                        record.status,
                        s_lat,
                        s_lon,
                        e_lat,
                        e_lon,
                        record.unique_signs_observed,
                        record.total_detections,
                        record.potential_deficiencies,
                        record.pending_verifications,
                        record.high_priority_findings,
                        record.completed_actions,
                        json.dumps(record.sign_class_counts),
                        json.dumps(record.deficiency_category_counts),
                        json.dumps(record.priority_counts),
                        json.dumps(record.evidence_paths),
                        record.notes,
                        json.dumps(record.comments),
                        json.dumps(record.module_outputs),
                        ver_json,
                        record.updated_at,
                        safe_id,
                    ),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO inspections (
                        inspection_id, road_name, segment_id, location, inspection_date,
                        inspector_name, inspector_org, input_type, status,
                        gps_lat, gps_lon, gps_end_lat, gps_end_lon,
                        unique_signs_observed, total_detections, potential_deficiencies,
                        pending_verifications, high_priority_findings, completed_actions,
                        sign_class_counts_json, deficiency_category_counts_json,
                        priority_counts_json, evidence_paths_json, notes, comments_json,
                        module_outputs_json, inspector_verification_json, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        safe_id,
                        record.road_name,
                        record.segment_id,
                        record.location,
                        record.inspection_date,
                        record.inspector_name,
                        record.inspector_org,
                        record.input_type,
                        record.status,
                        s_lat,
                        s_lon,
                        e_lat,
                        e_lon,
                        record.unique_signs_observed,
                        record.total_detections,
                        record.potential_deficiencies,
                        record.pending_verifications,
                        record.high_priority_findings,
                        record.completed_actions,
                        json.dumps(record.sign_class_counts),
                        json.dumps(record.deficiency_category_counts),
                        json.dumps(record.priority_counts),
                        json.dumps(record.evidence_paths),
                        record.notes,
                        json.dumps(record.comments),
                        json.dumps(record.module_outputs),
                        ver_json,
                        record.created_at,
                        record.updated_at,
                    ),
                )

            # Sync linked risk findings cleanly when present
            risk_out = record.module_outputs.get("risk", {}) if isinstance(record.module_outputs, dict) else {}
            findings = risk_out.get("findings", []) if isinstance(risk_out, dict) else []
            if allow_overwrite:
                conn.execute("DELETE FROM findings WHERE inspection_id = ?", (safe_id,))
            for f in findings:
                fid = str(f.get("finding_id") or f"f_{uuid.uuid4().hex[:8]}")
                ev_refs = f.get("evidence_refs", []) or []
                ev_path = str(ev_refs[0]) if ev_refs else ""
                f_lat, f_lon = validate_gps_pair(f.get("gps_lat"), f.get("gps_lon"))
                conn.execute(
                    """
                    INSERT OR REPLACE INTO findings (
                        finding_id, inspection_id, source_module, deficiency_category,
                        sign_class, priority, confidence, verification_status,
                        action_status, recommendation, explanation, frame_ref,
                        evidence_path, gps_lat, gps_lon, timestamp
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        fid,
                        safe_id,
                        str(f.get("source_module", "")),
                        str(f.get("deficiency_category", "")),
                        str(f.get("sign_class", "")),
                        str(f.get("priority", "")),
                        float(f["confidence"]) if f.get("confidence") is not None else None,
                        str(f.get("verification_status", "pending")),
                        str(f.get("action_status", "pending")),
                        str(f.get("recommendation", "")),
                        str(f.get("priority_explanation", "")),
                        ",".join(str(r) for r in ev_refs if str(r).startswith("frame:")),
                        ev_path,
                        f_lat,
                        f_lon,
                        str(f.get("created_at", now)),
                    ),
                )

            # Sync linked distance records when present
            dist_list = record.module_outputs.get("distance", []) if isinstance(record.module_outputs, dict) else []
            if isinstance(dist_list, dict):
                dist_list = [dist_list]
            if allow_overwrite:
                conn.execute("DELETE FROM distance_records WHERE inspection_id = ?", (safe_id,))
            for d in dist_list:
                conn.execute(
                    """
                    INSERT INTO distance_records (
                        record_id, inspection_id, sign_id, hazard_id, measurement_method,
                        calculated_distance, units, uncertainty, reference_requirement,
                        adequacy_assessment
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        f"dr_{uuid.uuid4().hex[:8]}",
                        safe_id,
                        str(d.get("sign_id", "")),
                        str(d.get("hazard_id", "")),
                        str(d.get("measurement_method", "")),
                        float(d["calculated_distance"]) if d.get("calculated_distance") is not None else None,
                        str(d.get("units", "none")),
                        float(d["measurement_uncertainty"]) if d.get("measurement_uncertainty") is not None else None,
                        str(d.get("reference_requirement", "")),
                        str(d.get("adequacy_assessment", "")),
                    ),
                )

        return safe_id

    def _row_to_record(self, row: sqlite3.Row) -> Tuple[StoredInspectionRecord, Dict[str, Optional[float]]]:
        module_outputs = json.loads(row["module_outputs_json"] or "{}")
        if "inspector_verification_json" in row.keys() and row["inspector_verification_json"]:
            ver_col = json.loads(row["inspector_verification_json"] or "{}")
            if isinstance(ver_col, dict) and ver_col:
                module_outputs["inspector_verification"] = ver_col
        if row["gps_lat"] is not None and row["gps_lon"] is not None:
            module_outputs.setdefault("gps", {})
            module_outputs["gps"].update(
                {
                    "lat": row["gps_lat"],
                    "lon": row["gps_lon"],
                    "end_lat": row["gps_end_lat"],
                    "end_lon": row["gps_end_lon"],
                }
            )
        rec = StoredInspectionRecord(
            inspection_id=row["inspection_id"],
            road_name=row["road_name"],
            segment_id=row["segment_id"],
            location=row["location"] or "",
            inspection_date=row["inspection_date"],
            inspector_name=row["inspector_name"],
            inspector_org=row["inspector_org"] or "",
            input_type=row["input_type"],
            status=row["status"],
            unique_signs_observed=int(row["unique_signs_observed"]),
            total_detections=int(row["total_detections"]),
            potential_deficiencies=int(row["potential_deficiencies"]),
            pending_verifications=int(row["pending_verifications"]),
            high_priority_findings=int(row["high_priority_findings"]),
            completed_actions=int(row["completed_actions"]),
            sign_class_counts=json.loads(row["sign_class_counts_json"] or "{}"),
            deficiency_category_counts=json.loads(row["deficiency_category_counts_json"] or "{}"),
            priority_counts=json.loads(row["priority_counts_json"] or "{}"),
            evidence_paths=json.loads(row["evidence_paths_json"] or "[]"),
            notes=row["notes"] or "",
            comments=json.loads(row["comments_json"] or "[]"),
            module_outputs=module_outputs,
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )
        gps = {
            "lat": row["gps_lat"],
            "lon": row["gps_lon"],
            "end_lat": row["gps_end_lat"],
            "end_lon": row["gps_end_lon"],
        }
        return rec, gps

    def get_inspection(self, inspection_id: str) -> Optional[StoredInspectionRecord]:
        safe_id = sanitize_inspection_id(inspection_id)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM inspections WHERE inspection_id = ?", (safe_id,)
            ).fetchone()
            if row is None:
                return None
            rec, _ = self._row_to_record(row)
            return rec

    def list_inspections(
        self,
        search_id: str = "",
        segment_id: str = "",
        date_from: str = "",
        date_to: str = "",
        deficiency_category: str = "",
        priority: str = "",
    ) -> List[StoredInspectionRecord]:
        clauses: List[str] = []
        params: List[Any] = []
        if search_id.strip():
            clauses.append("(inspection_id LIKE ? OR road_name LIKE ? OR inspector_name LIKE ?)")
            term = f"%{search_id.strip()}%"
            params.extend([term, term, term])
        if segment_id.strip():
            clauses.append("segment_id = ?")
            params.append(segment_id.strip())
        if date_from.strip():
            clauses.append("inspection_date >= ?")
            params.append(date_from.strip())
        if date_to.strip():
            clauses.append("inspection_date <= ?")
            params.append(date_to.strip())

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM inspections {where_sql} ORDER BY inspection_date DESC, created_at DESC",
                params,
            ).fetchall()

        results: List[StoredInspectionRecord] = []
        for row in rows:
            rec, _ = self._row_to_record(row)
            if deficiency_category and deficiency_category not in rec.deficiency_category_counts:
                continue
            if priority and priority not in rec.priority_counts:
                continue
            results.append(rec)
        return results

    def register_report_reference(
        self,
        inspection_id: str,
        report_format: str,
        file_path: Path,
    ) -> str:
        report_id = f"rep_{uuid.uuid4().hex[:8]}"
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO report_references (report_id, inspection_id, report_format, file_path, created_at) VALUES (?, ?, ?, ?, ?)",
                (report_id, sanitize_inspection_id(inspection_id), report_format.lower(), str(file_path), utc_now_iso()),
            )
        return report_id

    def list_report_references(self, inspection_id: str) -> List[Dict[str, str]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM report_references WHERE inspection_id = ? ORDER BY created_at DESC",
                (sanitize_inspection_id(inspection_id),),
            ).fetchall()
            return [dict(r) for r in rows]

    def register_evidence_file(
        self,
        inspection_id: str,
        evidence_type: str,
        file_path: Path,
        sha256_hash: str,
    ) -> Tuple[str, bool]:
        """Register evidence deduplicated by `(inspection_id, sha256_hash)`.

        Returns `(existing_or_new_path, was_newly_inserted)`.
        """
        safe_id = sanitize_inspection_id(inspection_id)
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT file_path FROM evidence_files WHERE inspection_id = ? AND sha256_hash = ?",
                (safe_id, sha256_hash),
            ).fetchone()
            if existing is not None:
                return str(existing["file_path"]), False
            ev_id = f"ev_{uuid.uuid4().hex[:8]}"
            conn.execute(
                "INSERT INTO evidence_files (evidence_id, inspection_id, evidence_type, file_path, sha256_hash, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (ev_id, safe_id, evidence_type, str(file_path), sha256_hash, utc_now_iso()),
            )
            return str(file_path), True

    def migrate_from_json_archive(self, json_store_dir: Path) -> int:
        """Additively import Module 9 JSON inspections without touching source files."""
        records, _ = list_inspection_records(json_store_dir)
        imported = 0
        for rec in records:
            if self.get_inspection(rec.inspection_id) is not None:
                continue
            self.insert_inspection(rec, allow_overwrite=False)
            imported += 1
        return imported
