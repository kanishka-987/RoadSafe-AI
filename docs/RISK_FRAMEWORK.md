# RoadSafe AI – Inspection Risk Prioritisation Framework (Module 8)

Module 8 (`modules/risk_assessment/`) converts deficiency findings from Modules 4–7
into deterministic, explainable **inspection urgency priorities** and conditional
maintenance recommendations.

> **Disclaimer:** Priority categories represent **inspection/maintenance triage
> urgency**, **NOT** scientifically established crash or accident probabilities.
> RoadSafe AI is a decision-support tool, not a road-safety certification system.

---

## 1. Transparent Scoring Formulas

All weights and thresholds live in `models/model_config/risk_framework.yaml`.

1. **Severity Score (`0–100`, strictly separate from confidence):**
   ```text
   severity_score = clamp(
       category_base_severity[category]
       + visibility_impact_bonus[visibility_impact]
       + hazard_context_bonus[hazard_context],
       0, 100
   )
   ```
   - Rationale: Missing signage or substantial occlusion of warning/regulatory
     guidance carries greater triage urgency than minor image-quality concerns.

2. **Evidence Reliability (`0–1`):**
   ```text
   evidence_reliability = confidence × evidence_quality_multiplier × (1 − 0.5 × uncertainty)
   ```

3. **Deterministic Priority Score (`0–100`):**
   ```text
   priority_score = severity_score × (0.75 + 0.25 × evidence_reliability)
   ```
   - Rationale: Severity dominates (75% floor) while reliability provides up to a
     25% adjustment—ensuring a **high-confidence minor observation does NOT become
     Critical inspection priority**.

4. **Priority Band Mapping:**
   - Missing evidence references, `uncertain_finding`, or
     `evidence_reliability < 0.35` → **`Insufficient evidence`**
   - `>= 80` → **`Critical inspection priority`**
   - `>= 60` → **`High inspection priority`**
   - `>= 38` → **`Medium inspection priority`**
   - `< 38` → **`Low inspection priority`**

---

## 2. Immutable AI Outputs & Inspector Audit History

- Every `RiskFinding` preserves `ai_priority` and `priority_score` permanently.
- Inspector overrides (`override_priority`) **require an explanation** and update
  only `effective_priority` while appending an immutable record to
  `outputs/risk_assessment/<inspection_id>/risk_audit_history.jsonl`.

---

## 3. Cross-Module Conflict Detection

When multiple source modules report differing deficiency categories for the same
`subject_key` (sign/track ID), `assess_inspection_risks` annotates `conflict_notes`
and appends the conflict details to `priority_explanation` for human review.

---

## 4. Limitations

- Base severity weights encode operational inspection triage heuristics—not
  empirical crash-reduction coefficients.
- No crash-risk prediction or legal compliance certification is claimed.
