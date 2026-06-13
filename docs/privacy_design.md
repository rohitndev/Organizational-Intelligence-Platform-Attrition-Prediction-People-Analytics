# Privacy Design Document

The Organizational Intelligence Platform is built **privacy-first**. Individual
employee data is never exposed in any dashboard, report, or coaching brief. This
document describes the controls that enforce that guarantee.

## 1. Data minimization at ingestion

- Only the attributes required for survival modelling, ONA, and sentiment are
  ingested. Calendar data is **metadata only** — who co-attended a meeting,
  never the subject, body, or attachments.
- Direct identifiers (`name`, `email`, `phone`, `ssn`, `address`) are dropped at
  the ingestion boundary by the PII anonymizer **before** any record is written
  to storage.

## 2. PII anonymization (Microsoft Presidio)

- The primary engine is Microsoft Presidio, which recognizes 18+ PII entity
  types. Detected entities in free-text survey responses are redacted.
- Join keys (`employee_id`, `manager_id`) are replaced with salted, irreversible
  SHA-256 pseudonyms so tables remain linkable without exposing the original id.
- A deterministic regex fallback guarantees email / phone / SSN redaction even
  when Presidio is not installed.

## 3. k-anonymity (k ≥ 5)

- Every group-level report must satisfy *k*-anonymity: any combination of
  quasi-identifiers (department, gender, age band, job level) must contain at
  least `k = 5` individuals.
- Groups below the threshold are **suppressed entirely** — never shown as partial
  or rounded values. See [`k_anonymity_spec.md`](./k_anonymity_spec.md).

## 4. Role-based access

- Individual flight-risk scores are accessible only to authorized HR roles.
- Dashboards consume **k-anonymized aggregates** (e.g. Org Health Score per
  team), not individual rows.

## 5. Audit trail

- Every data access, PII-removal confirmation, and k-anonymity suppression event
  is written to an append-only audit log (`output/reports/privacy_audit.log`),
  providing evidence that the controls executed on each run.

## 6. Fairness

- Flight-risk flagging rates are audited across protected attributes (gender,
  age band, ethnicity) using the four-fifths rule, so the model is not used in a
  way that systematically disadvantages a group. See the fairness report
  artefact produced on each run.
