"""HR Intelligence Agent.

Synthesizes flight risk, ONA isolation, and survey sentiment themes into a
**confidential, evidence-based manager coaching brief** per team. When a Groq
API key is configured the agent uses the LLM (Mixtral via LangChain/Groq) to
draft the narrative; otherwise it composes the brief from the bundled
evidence-based templates. Either way the output is built only from k-anonymized
team-level signals — individual records are never placed in a brief.
"""

from __future__ import annotations

import hashlib

import pandas as pd

from .groq_client import GroqClient
from .templates import COACHING_EMAIL_TEMPLATE, INTERVENTIONS
from src.nlp.sentiment import DIMENSIONS


class HRCoachingAgent:
    def __init__(self):
        self.groq = GroqClient()
        self.engine = "groq-mixtral" if self.groq.enabled else "template-fallback"

    # -- evidence assembly --------------------------------------------------
    def _team_signals(self, team_df: pd.DataFrame) -> dict:
        signals = {
            "avg_flight_risk": float(team_df["flight_risk"].mean()),
            "high_risk_share": float((team_df["flight_risk"] >= 0.66).mean()),
            "isolation_share": float(team_df.get("is_isolated", pd.Series(dtype=int)).mean() or 0.0),
            "headcount": int(len(team_df)),
        }
        for d in DIMENSIONS:
            col = f"sentiment_{d}"
            if col in team_df.columns:
                signals[col] = float(team_df[col].mean())
        return signals

    def _select_interventions(self, signals: dict) -> list[str]:
        chosen: list[str] = []
        if signals["high_risk_share"] >= 0.25 or signals["avg_flight_risk"] >= 0.5:
            chosen.append(INTERVENTIONS["high_flight_risk"])
        if signals.get("isolation_share", 0) >= 0.2:
            chosen.append(INTERVENTIONS["isolation"])
        if signals.get("sentiment_manager_trust", 0) < -0.05:
            chosen.append(INTERVENTIONS["low_manager_trust"])
        if signals.get("sentiment_growth", 0) < -0.05:
            chosen.append(INTERVENTIONS["low_growth"])
        if signals.get("sentiment_inclusion", 0) < -0.05:
            chosen.append(INTERVENTIONS["low_inclusion"])
        if signals.get("sentiment_burnout", 0) < -0.05:
            chosen.append(INTERVENTIONS["burnout"])
        if not chosen:
            chosen.append("Signals are healthy. Maintain current cadence and keep reinforcing "
                          "recognition and growth conversations.")
        return chosen

    @staticmethod
    def _cohort_ref(team: str) -> str:
        return "COHORT-" + hashlib.sha256(team.encode()).hexdigest()[:8].upper()

    # -- public API ---------------------------------------------------------
    def generate_brief(self, team: str, team_df: pd.DataFrame) -> str:
        signals = self._team_signals(team_df)
        recommendations = self._select_interventions(signals)

        evidence_lines = [
            f"- Average 90-day flight risk: {signals['avg_flight_risk']:.0%}",
            f"- Share of high-risk team members: {signals['high_risk_share']:.0%}",
            f"- Collaboration-isolation share: {signals.get('isolation_share', 0):.0%}",
        ]
        for d in DIMENSIONS:
            col = f"sentiment_{d}"
            if col in signals:
                evidence_lines.append(f"- Sentiment · {d.replace('_', ' ')}: {signals[col]:+.2f}")
        evidence = "\n".join(evidence_lines)
        rec_text = "\n".join(f"{i+1}. {r}" for i, r in enumerate(recommendations))

        # try LLM narrative first
        llm_summary = None
        if self.groq.enabled:
            prompt = (
                f"Write a 3-sentence confidential retention summary for team '{team}'. "
                f"Use only these aggregated signals (no names): {signals}. "
                "Be specific, supportive, and action-oriented."
            )
            llm_summary = self.groq.generate(prompt)

        summary = llm_summary or (
            f"Team '{team}' shows an average 90-day flight risk of "
            f"{signals['avg_flight_risk']:.0%} with {signals['high_risk_share']:.0%} of members in the "
            f"high-risk band. The signals below point to specific, addressable drivers — early, "
            f"confidential intervention now can prevent avoidable departures."
        )

        return COACHING_EMAIL_TEMPLATE.format(
            team=team,
            cohort_ref=self._cohort_ref(team),
            summary=summary,
            evidence=evidence,
            recommendations=rec_text,
        )

    def generate_all(self, df: pd.DataFrame, group_col: str = "department", min_team: int = 5) -> dict[str, str]:
        """Generate a brief per team that satisfies the k-anonymity floor."""
        briefs: dict[str, str] = {}
        for team, team_df in df.groupby(group_col, observed=True):
            if len(team_df) < min_team:
                continue  # respect k-anonymity: never brief on tiny teams
            briefs[str(team)] = self.generate_brief(str(team), team_df)
        return briefs
