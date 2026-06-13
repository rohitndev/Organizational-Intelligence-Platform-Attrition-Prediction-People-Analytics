"""Cox Proportional Hazard survival model for time-to-resign prediction.

The model predicts *when* an employee is likely to leave (not just whether),
enabling intervention weeks before a predicted departure. It is trained on
tenure (duration) + attrition (event) using covariates that blend HRIS
features, ONA isolation, and survey sentiment.

The primary engine is **lifelines** ``CoxPHFitter``. If lifelines is not
installed, a logistic-regression hazard surrogate (scikit-learn) provides an
equivalent 90-day flight-risk probability so the pipeline still runs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# --- optional lifelines backend ---------------------------------------------
try:
    from lifelines import CoxPHFitter

    _LIFELINES_AVAILABLE = True
except Exception:  # pragma: no cover
    _LIFELINES_AVAILABLE = False

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


# Covariates fed to the survival model (must be numeric & present post-merge)
COVARIATES = [
    "job_level",
    "monthly_income",
    "distance_from_home",
    "overtime",
    "num_companies_worked",
    "years_since_promotion",
    "job_satisfaction",
    "work_life_balance",
    "isolation_score",
    "sentiment_overall",
]


class CoxFlightRiskModel:
    def __init__(self, penalizer: float = 0.1, horizon_days: int = 90, random_state: int = 42):
        self.penalizer = penalizer
        self.horizon_days = horizon_days
        self.random_state = random_state
        self.engine = "lifelines-coxph" if _LIFELINES_AVAILABLE else "logistic-surrogate"
        self.concordance_: float | None = None
        self._model = None
        self._scaler: StandardScaler | None = None
        self._features: list[str] = []

    # -- helpers ------------------------------------------------------------
    def _prepare(self, df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
        feats = [c for c in COVARIATES if c in df.columns]
        frame = df[feats + ["duration_months", "attrition"]].copy()
        frame = frame.fillna(frame.median(numeric_only=True))
        return frame, feats

    # -- fit ----------------------------------------------------------------
    def fit(self, df: pd.DataFrame) -> "CoxFlightRiskModel":
        frame, feats = self._prepare(df)
        self._features = feats

        if self.engine == "lifelines-coxph":
            try:
                cph = CoxPHFitter(penalizer=self.penalizer)
                cph.fit(frame, duration_col="duration_months", event_col="attrition")
                self._model = cph
                self.concordance_ = float(cph.concordance_index_)
                return self
            except Exception:
                self.engine = "logistic-surrogate"

        # logistic-regression surrogate hazard model
        X = frame[feats].to_numpy(dtype=float)
        y = frame["attrition"].to_numpy(dtype=int)
        self._scaler = StandardScaler().fit(X)
        clf = LogisticRegression(max_iter=1000, random_state=self.random_state)
        clf.fit(self._scaler.transform(X), y)
        self._model = clf
        # crude concordance proxy via AUC-like ranking on training set
        proba = clf.predict_proba(self._scaler.transform(X))[:, 1]
        self.concordance_ = _rank_concordance(proba, y)
        return self

    # -- predict ------------------------------------------------------------
    def predict_flight_risk(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return df with a ``flight_risk`` probability in [0,1] for the horizon."""
        frame, feats = self._prepare(df)
        out = df.copy()

        if self.engine == "lifelines-coxph" and self._model is not None:
            # Conditional hazard over the horizon: scale the per-employee relative
            # hazard by the population base rate so the score is an interpretable
            # 90-day flight-risk probability with a meaningful spread (rather than
            # the near-1 survival probability everyone shares at month 3).
            partial_hazard = self._model.predict_partial_hazard(frame).to_numpy(dtype=float).ravel()
            base_rate = float(frame["attrition"].mean()) or 0.1
            horizon_factor = self.horizon_days / 30.0  # months in the horizon
            risk = 1.0 - np.exp(-base_rate * partial_hazard * horizon_factor)
            out["flight_risk"] = np.clip(risk, 0.0, 1.0).round(4)
        else:
            X = frame[feats].to_numpy(dtype=float)
            assert self._scaler is not None and self._model is not None
            proba = self._model.predict_proba(self._scaler.transform(X))[:, 1]
            out["flight_risk"] = np.clip(proba, 0.0, 1.0).round(4)

        out["risk_band"] = pd.cut(
            out["flight_risk"],
            bins=[-0.01, 0.33, 0.66, 1.01],
            labels=["Low", "Medium", "High"],
        ).astype(str)
        return out

    def survival_curve(self, df: pd.DataFrame, max_months: int = 60) -> pd.DataFrame:
        """Return an average survival curve for plotting (months vs survival prob)."""
        frame, _ = self._prepare(df)
        months = np.arange(1, max_months + 1)

        if self.engine == "lifelines-coxph" and self._model is not None:
            surv = self._model.predict_survival_function(frame, times=months)
            avg = surv.mean(axis=1).to_numpy()
        else:
            # derive a population-level curve from a baseline hazard proxy
            base = float(frame["attrition"].mean())
            avg = np.exp(-base * months / 12.0)

        return pd.DataFrame({"month": months, "survival_probability": np.round(avg, 4)})


def _rank_concordance(scores: np.ndarray, events: np.ndarray) -> float:
    """A lightweight concordance proxy (fraction of correctly ordered pairs)."""
    pos = scores[events == 1]
    neg = scores[events == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # sample to keep it fast on large data
    rng = np.random.default_rng(0)
    n = min(2000, len(pos) * len(neg))
    p = rng.choice(pos, size=n, replace=True)
    q = rng.choice(neg, size=n, replace=True)
    return float((p > q).mean())
