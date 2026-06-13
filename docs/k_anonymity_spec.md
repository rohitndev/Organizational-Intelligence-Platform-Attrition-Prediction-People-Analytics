# k-Anonymity Specification

## Definition

A released table satisfies **k-anonymity** if every record is indistinguishable
from at least `k − 1` other records with respect to the *quasi-identifiers* (QIs).
This platform enforces `k = 5` by default (configurable via
`K_ANONYMITY_THRESHOLD`).

## Quasi-identifiers

| QI | Notes |
|----|-------|
| `department` | organizational unit |
| `gender` | protected attribute |
| `age_band` | generalized age (18-25, 26-35, ...) — age is never released raw |
| `job_level` | seniority band |

## Enforcement rules

1. **Suppression, not perturbation.** Any QI group with fewer than `k` members is
   removed from the output entirely. Values are never noised or rounded to "fill"
   a small group.
2. **Generalization.** Age is generalized to 10-year bands before grouping.
3. **Aggregate-only release.** Group reports expose only aggregates (means,
   counts) over groups of size ≥ `k`. The `safe_aggregate` helper guarantees this.
4. **No re-identification via joins.** Pseudonymized ids prevent linking back to
   a named individual.

## Worked example

Suppose a `(department, gender, age_band)` cell contains 3 employees. Because
`3 < 5`, that cell is suppressed: it does not appear in the Org Health Score
table, the sentiment trend, or any dashboard. Only cells with ≥ 5 employees are
published.

## Verification

`tests/test_privacy.py` asserts that:
- no QI group smaller than `k` survives `enforce()`, and
- `safe_aggregate()` never emits a group with `group_size < k`.
