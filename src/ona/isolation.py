"""Isolation detection.

Combines centrality metrics into a single ``isolation_score`` in [0, 1] where
1 == maximally isolated (low degree, low betweenness, low eigenvector
centrality). Employees above a percentile threshold are flagged as isolated —
an early, leading indicator of attrition risk.
"""

from __future__ import annotations

import pandas as pd


def _minmax_invert(s: pd.Series) -> pd.Series:
    """Scale to [0,1] then invert so that *low* centrality -> *high* isolation."""
    lo, hi = s.min(), s.max()
    if hi == lo:
        return pd.Series(0.0, index=s.index)
    scaled = (s - lo) / (hi - lo)
    return 1.0 - scaled


def detect_isolation(centrality_df: pd.DataFrame, flag_percentile: float = 0.80) -> pd.DataFrame:
    """Add ``isolation_score`` and ``is_isolated`` columns to the centrality df."""
    if centrality_df.empty:
        out = centrality_df.copy()
        out["isolation_score"] = []
        out["is_isolated"] = []
        return out

    out = centrality_df.copy()
    iso = (
        0.45 * _minmax_invert(out["degree_centrality"])
        + 0.35 * _minmax_invert(out["betweenness_centrality"])
        + 0.20 * _minmax_invert(out["eigenvector_centrality"])
    )
    out["isolation_score"] = iso.round(4)
    threshold = out["isolation_score"].quantile(flag_percentile)
    out["is_isolated"] = (out["isolation_score"] >= threshold).astype(int)
    return out
