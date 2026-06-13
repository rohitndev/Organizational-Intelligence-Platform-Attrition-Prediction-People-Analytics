"""Coaching recommendation templates.

Evidence-based intervention snippets keyed by the signal that triggered them.
Used by the template fallback (and as few-shot guidance for the LLM) so every
recommendation is specific and actionable rather than generic.
"""

from __future__ import annotations

INTERVENTIONS = {
    "high_flight_risk": (
        "Schedule a confidential stay-conversation within the next two weeks. "
        "Focus on career aspirations and any unspoken blockers rather than recent deliverables."
    ),
    "isolation": (
        "This team member is peripheral in the collaboration network. "
        "Pair them on a cross-functional initiative and include them in key planning forums "
        "to rebuild connection and visibility."
    ),
    "low_manager_trust": (
        "Survey signals indicate eroding trust in management. "
        "Adopt a lighter-touch, outcome-based check-in cadence and explicitly delegate ownership "
        "of a visible deliverable."
    ),
    "low_growth": (
        "Growth is the leading concern. Co-create a 90-day development plan with a concrete "
        "stretch assignment and a named mentor."
    ),
    "low_inclusion": (
        "Inclusion signals are low. Actively solicit this person's input in meetings and "
        "credit their contributions publicly."
    ),
    "burnout": (
        "Burnout risk is elevated. Review workload and on-call/overtime load this sprint, "
        "and protect focus time before adding new commitments."
    ),
}

COACHING_EMAIL_TEMPLATE = """\
CONFIDENTIAL — Manager Coaching Brief
=====================================
Team: {team}
Anonymized cohort reference: {cohort_ref}
Prepared by: HR Intelligence Agent (data-driven, individual data not exposed)

Summary
-------
{summary}

Evidence (k-anonymized signals)
-------------------------------
{evidence}

Recommended interventions
-------------------------
{recommendations}

Note: This brief is derived from aggregated, anonymized signals. It is intended
to support proactive retention conversations and must be handled per the
company's data ethics and privacy policy.
"""
