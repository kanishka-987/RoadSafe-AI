# RoadSafe AI – Missing Sign Inventory & Rule Methodology (Module 6)

Module 6 (`modules/missing_sign/`) compares **expected road-segment signage**
against **deduplicated multi-frame detections** without issuing premature or
arbitrary missing-sign alerts.

---

## 1. Inventory Formats (`data/inventory/`)

Supports both **CSV** (semicolon-delimited list fields) and **JSON**:
- Required: `segment_id`, `road_name`
- Optional metadata: `description`, `start_lat`, `start_lon`, `end_lat`,
  `end_lon`, `road_category`, `known_hazards`, `expected_warning_signs`,
  `expected_regulatory_signs`, `expected_temporary_signs`, `inventory_source`,
  `last_verification_date` (`YYYY-MM-DD`), `is_sample_data`, `notes`.

Sample templates are stored at `data/inventory/sample_inventory.{csv,json}` and
are **explicitly labelled as sample data** (`SAMPLE_DATA_NOT_AUTHORITATIVE`).

---

## 2. Configurable Rule Engine (`models/model_config/missing_sign_rules.yaml`)

- Rules map road hazards/temporary work-zone conditions to **candidate** signs
  labelled `requirement_basis: context_advisory`.
- Verified inventory items take precedence (`verified_inventory`).
- Legal mandates differ by jurisdiction, road class, and design speed; advisory
  rules are never promoted to `potentially_missing` automatically.

---

## 3. Decision Logic & False-Alert Safeguards

1. **Observed (`observed`):** Sign matched at `confidence >= min_confidence_for_observed`
   (default `0.40`). Obstruction/visibility flags are noted in the explanation.
2. **Low-confidence / possible miss (`requires_inspector_verification`):** Sign
   matched only below threshold — never prematurely declared missing.
3. **Insufficient footage (`uncertain_insufficient_footage`):** Detector unavailable,
   incomplete coverage, single-frame input, `< min_frames_for_coverage` (default `5`),
   or `> 50%` poor-quality frames.
4. **Inventory freshness / sample guard (`requires_inspector_verification`):**
   Records marked `sample_data`, `outdated` (`> 365 days`), or `unknown` date cannot
   generate `potentially_missing` claims.
5. **Advisory context rule (`requires_inspector_verification`):** Context-only
   recommendations require human confirmation of local legal mandate.
6. **Potentially missing (`potentially_missing`):** Issued **only** when detector
   ran, coverage is adequate, inventory is verified & fresh, and the sign is absent
   across all sampled frames. Always requires field confirmation.

---

## 4. Append-Only Inspector Verification

All inspector actions (`confirmed_deficiency`, `rejected_false_alert`,
`marked_uncertain`, `reinspection_requested`) append immutable timestamped records
to `outputs/missing_sign/<inspection_id>/verification_history.jsonl`.

---

## 5. Known Limitations

- **Detector recall dependency:** A sign missed by Module 2 across all sampled
  frames cannot be distinguished automatically from a physically absent sign.
- **No authoritative dataset bundled:** Sample inventory records are illustrative
  templates only; real audits require verified road-authority inventories.
- **No final risk scoring:** Prioritisation across deficiencies is deferred to
  Module 8.
