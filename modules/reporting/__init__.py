"""Inspection persistence, SQLite DB, CSV/PDF reports & mapping (Modules 9–10)."""

from modules.reporting.database import (
    CURRENT_SCHEMA_VERSION,
    InspectionDatabase,
    safe_output_path,
    validate_gps_pair,
)
from modules.reporting.evidence_manager import (
    compute_sha256,
    store_evidence_file,
)
from modules.reporting.exports import (
    detections_to_df,
    export_dataset_csv,
    history_to_df,
    missing_signs_to_df,
    obstructions_to_df,
    risk_to_df,
    visibility_to_df,
)
from modules.reporting.mapping import (
    build_pydeck_map,
    extract_map_records,
)
from modules.reporting.pdf_generator import (
    generate_inspection_pdf,
    generate_inspection_pdf_bytes,
)
from modules.reporting.storage import (
    StoredInspectionRecord,
    compute_portfolio_metrics,
    list_inspection_records,
    load_inspection_record,
    sanitize_inspection_id,
    save_inspection_record,
    update_inspection_record,
)


MODULE_METADATA = {
    "key": "reporting",
    "name": "Inspection Reporting, History & Mapping",
    "phase": "Modules 9–10",
    "status": "Implemented",
    "description": (
        "SQLite relational database with safe migrations, SHA-256 deduplicated "
        "evidence manager, 6-section ReportLab PDF & CSV exports, and interactive "
        "PyDeck geographical mapping."
    ),
    "package_path": "modules/reporting/",
}


__all__ = [
    "CURRENT_SCHEMA_VERSION",
    "InspectionDatabase",
    "MODULE_METADATA",
    "StoredInspectionRecord",
    "build_pydeck_map",
    "compute_portfolio_metrics",
    "compute_sha256",
    "detections_to_df",
    "export_dataset_csv",
    "extract_map_records",
    "generate_inspection_pdf",
    "generate_inspection_pdf_bytes",
    "history_to_df",
    "list_inspection_records",
    "load_inspection_record",
    "missing_signs_to_df",
    "obstructions_to_df",
    "risk_to_df",
    "safe_output_path",
    "sanitize_inspection_id",
    "save_inspection_record",
    "store_evidence_file",
    "update_inspection_record",
    "validate_gps_pair",
    "visibility_to_df",
]
