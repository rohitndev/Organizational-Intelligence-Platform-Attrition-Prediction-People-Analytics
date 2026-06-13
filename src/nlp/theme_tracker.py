"""Theme & sentiment trend tracking over time.

Tracks how the four engagement-dimension sentiments evolve quarter over quarter
so HR can see, for example, manager-trust eroding before attrition spikes. All
outputs are k-anonymity friendly aggregates (quarter-level means), never
individual rows.
"""

from __future__ import annotations

import pandas as pd

from .sentiment import DIMENSIONS


class ThemeTracker:
    def __init__(self, quarter_col: str = "survey_quarter"):
        self.quarter_col = quarter_col

    def sentiment_trend(self, df: pd.DataFrame) -> pd.DataFrame:
        """Mean sentiment per dimension per quarter (long format for plotting)."""
        cols = [f"sentiment_{d}" for d in DIMENSIONS if f"sentiment_{d}" in df.columns]
        if not cols or self.quarter_col not in df.columns:
            return pd.DataFrame()

        trend = (
            df.groupby(self.quarter_col, observed=True)[cols]
            .mean()
            .sort_index()
            .reset_index()
        )
        return trend

    def emerging_concerns(self, df: pd.DataFrame, threshold: float = -0.1) -> pd.DataFrame:
        """Return dimensions whose latest-quarter mean is below ``threshold``."""
        trend = self.sentiment_trend(df)
        if trend.empty:
            return pd.DataFrame()

        latest = trend.iloc[-1]
        concerns = []
        for d in DIMENSIONS:
            col = f"sentiment_{d}"
            if col in trend.columns and latest[col] < threshold:
                concerns.append({"dimension": d, "latest_score": round(float(latest[col]), 3),
                                 "quarter": latest[self.quarter_col]})
        return pd.DataFrame(concerns)
