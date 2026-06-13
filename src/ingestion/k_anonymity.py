"""k-Anonymity enforcement.

Any group-level report produced by the platform must satisfy *k*-anonymity:
every combination of quasi-identifiers (department, gender, age band, job level,
...) must contain at least ``k`` individuals, otherwise the group is suppressed.
This guarantees that no dashboard or aggregate can be used to single out an
individual. The default threshold is ``k >= 5``.
"""

from __future__ import annotations

import pandas as pd


class KAnonymityEnforcer:
    """Suppress small groups so aggregates cannot re-identify individuals."""

    def __init__(self, k: int = 5, quasi_identifiers: list[str] | None = None):
        self.k = k
        self.quasi_identifiers = quasi_identifiers or ["department", "gender", "age_band", "job_level"]
        self.suppressed_groups = 0
        self.suppressed_rows = 0

    def group_sizes(self, df: pd.DataFrame, by: list[str]) -> pd.Series:
        return df.groupby(by, observed=True).size()

    def enforce(self, df: pd.DataFrame, by: list[str] | None = None) -> pd.DataFrame:
        """Return only the rows whose quasi-identifier group has >= k members."""
        by = by or [c for c in self.quasi_identifiers if c in df.columns]
        if not by:
            return df.copy()

        sizes = df.groupby(by, observed=True)["employee_id"].transform("size")
        mask = sizes >= self.k

        self.suppressed_rows = int((~mask).sum())
        self.suppressed_groups = int(
            (self.group_sizes(df, by) < self.k).sum()
        )
        return df[mask].copy()

    def safe_aggregate(
        self,
        df: pd.DataFrame,
        by: list[str],
        value_cols: list[str],
        agg: str = "mean",
    ) -> pd.DataFrame:
        """Aggregate ``value_cols`` grouped by ``by``, masking groups with k<threshold.

        Returns a tidy dataframe where unsafe groups are dropped entirely (never
        shown as partial values), preserving the privacy guarantee.
        """
        grouped = df.groupby(by, observed=True)
        counts = grouped.size().rename("group_size")
        aggregated = grouped[value_cols].agg(agg)
        result = aggregated.join(counts)
        safe = result[result["group_size"] >= self.k].copy()
        self.suppressed_groups = int((result["group_size"] < self.k).sum())
        return safe.reset_index()
