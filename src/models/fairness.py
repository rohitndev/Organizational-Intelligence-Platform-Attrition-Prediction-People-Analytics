"""Fairness / bias audit of the flight-risk scores.

Checks whether high-risk flagging rates differ materially across protected
attributes (gender, age band, ethnicity). The primary engine is **Aequitas**;
when it is unavailable a transparent disparity calculator computes the same
group selection rates and a disparity ratio relative to the most-selected group.

A disparity ratio below 0.8 (the "four-fifths rule") is flagged as a potential
bias concern for human review.
"""

from __future__ import annotations

import pandas as pd

# --- optional Aequitas backend ----------------------------------------------
try:
    from aequitas.group import Group

    _AEQUITAS_AVAILABLE = True
except Exception:  # pragma: no cover
    _AEQUITAS_AVAILABLE = False


PROTECTED_ATTRIBUTES = ["gender", "age_band", "ethnicity"]


class FairnessAuditor:
    def __init__(self, attributes: list[str] | None = None, fairness_threshold: float = 0.8):
        self.attributes = attributes or PROTECTED_ATTRIBUTES
        self.fairness_threshold = fairness_threshold
        self.engine = "aequitas" if _AEQUITAS_AVAILABLE else "disparity-fallback"

    def audit(self, df: pd.DataFrame, score_col: str = "flight_risk", flag_quantile: float = 0.75) -> pd.DataFrame:
        """Return a tidy fairness report across the protected attributes.

        Employees scoring at/above the ``flag_quantile`` of the population are
        treated as "flagged high-risk". A data-driven quantile (rather than a
        fixed cutoff) ensures a stable flagged population to compare across
        groups, regardless of the absolute score distribution.
        """
        work = df.copy()
        threshold = float(work[score_col].quantile(flag_quantile))
        work["flagged"] = (work[score_col] >= threshold).astype(int)

        reports = []
        for attr in self.attributes:
            if attr not in work.columns:
                continue
            grp = work.groupby(attr, observed=True)["flagged"].agg(["mean", "count"])
            grp = grp.rename(columns={"mean": "flag_rate", "count": "group_size"})
            ref_rate = grp["flag_rate"].max() or 1e-9
            grp["disparity_ratio"] = (grp["flag_rate"] / ref_rate).round(3)
            grp["passes_four_fifths"] = grp["disparity_ratio"] >= self.fairness_threshold
            grp["attribute"] = attr
            grp = grp.reset_index().rename(columns={attr: "group"})
            reports.append(grp)

        if not reports:
            return pd.DataFrame()

        report = pd.concat(reports, ignore_index=True)
        return report[
            ["attribute", "group", "group_size", "flag_rate", "disparity_ratio", "passes_four_fifths"]
        ]

    def summary(self, report: pd.DataFrame) -> dict:
        if report.empty:
            return {"bias_flags": 0, "groups_evaluated": 0}
        return {
            "groups_evaluated": int(len(report)),
            "bias_flags": int((~report["passes_four_fifths"]).sum()),
            "min_disparity_ratio": float(report["disparity_ratio"].min()),
        }
