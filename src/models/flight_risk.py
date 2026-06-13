"""Org Health Score computation.

Combines flight risk, sentiment, and ONA isolation into a single team-level
**Org Health Score** (0-100, higher is healthier). All team aggregates are
produced through the k-anonymity enforcer so no team smaller than ``k`` is ever
exposed.
"""

from __future__ import annotations

import pandas as pd

from src.ingestion.k_anonymity import KAnonymityEnforcer


def compute_org_health(
    df: pd.DataFrame,
    enforcer: KAnonymityEnforcer,
    group_col: str = "department",
) -> pd.DataFrame:
    """Return a per-team Org Health Score table (k-anonymized)."""
    needed = {"flight_risk", "sentiment_overall", "isolation_score"}
    if not needed.issubset(df.columns) or group_col not in df.columns:
        return pd.DataFrame()

    work = df.copy()
    # normalize each component to a 0..1 "health" contribution (higher=better)
    work["_risk_health"] = 1.0 - work["flight_risk"].clip(0, 1)
    work["_sent_health"] = (work["sentiment_overall"].clip(-1, 1) + 1) / 2
    work["_iso_health"] = 1.0 - work["isolation_score"].clip(0, 1)

    safe = enforcer.safe_aggregate(
        work,
        by=[group_col],
        value_cols=["_risk_health", "_sent_health", "_iso_health", "flight_risk"],
        agg="mean",
    )
    if safe.empty:
        return safe

    safe["org_health_score"] = (
        100 * (0.4 * safe["_risk_health"] + 0.3 * safe["_sent_health"] + 0.3 * safe["_iso_health"])
    ).round(1)
    safe["avg_flight_risk"] = safe["flight_risk"].round(4)
    safe = safe.rename(columns={"group_size": "headcount"})
    return safe[[group_col, "headcount", "org_health_score", "avg_flight_risk"]].sort_values(
        "org_health_score"
    )
