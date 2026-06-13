"""End-to-end People Analytics pipeline orchestrator.

Runs the full workflow described in the architecture:

    HRIS + survey + calendar
        -> PII anonymization (Presidio)        [privacy layer]
        -> k-anonymity enforcement             [privacy layer]
        -> anonymized warehouse (BigQuery/S3/local)
        -> BERT survey sentiment (4 dimensions)
        -> BERTopic theme discovery
        -> NetworkX ONA: centrality + isolation
        -> Cox PH survival -> 90-day flight risk
        -> Org Health Score per team (k-anonymized)
        -> Aequitas fairness audit
        -> HR Intelligence Agent coaching briefs
        -> dashboards + privacy audit log

Every stage logs to the privacy audit trail and degrades gracefully when an
optional engine (Presidio, transformers, lifelines, Groq, cloud) is absent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

import pandas as pd

from src.config import CONFIG, REPORTS_DIR
from src.ingestion import load_hris, load_calendar, PIIAnonymizer, KAnonymityEnforcer
from src.storage import Warehouse
from src.nlp import SurveySentimentAnalyzer, ThemeDiscoverer, ThemeTracker
from src.ona import build_collaboration_graph, compute_centrality, detect_isolation
from src.models import CoxFlightRiskModel, compute_org_health, FairnessAuditor
from src.agent import HRCoachingAgent
from src.privacy import AuditLogger


@dataclass
class PipelineResult:
    n_employees: int
    pii_removed: int
    k_suppressed_rows: int
    warehouse_backend: str
    sentiment_engine: str
    topic_engine: str
    cox_engine: str
    concordance: float | None
    agent_engine: str
    isolated_count: int
    high_risk_count: int
    org_health: pd.DataFrame
    themes: pd.DataFrame
    fairness: pd.DataFrame
    fairness_summary: dict
    briefs: dict
    figures: dict = field(default_factory=dict)
    audit_summary: dict = field(default_factory=dict)


def run_pipeline(generate_dashboards: bool = True, verbose: bool = True) -> PipelineResult:
    run_ts = datetime.now(timezone.utc).isoformat()
    audit = AuditLogger(run_timestamp=run_ts)

    def say(msg: str) -> None:
        if verbose:
            print(msg)

    # 1) Ingestion --------------------------------------------------------
    say("[1/9] Ingesting HRIS, surveys, and calendar metadata...")
    raw = load_hris()
    calendar = load_calendar(raw)
    audit.log("data_access", "Loaded raw HRIS + calendar", rows=len(raw), meetings=int(calendar["meeting_id"].nunique()))

    # 2) Privacy: PII anonymization --------------------------------------
    say("[2/9] Removing PII (privacy layer)...")
    anonymizer = PIIAnonymizer(pii_columns=CONFIG.privacy.pii_fields)
    anon = anonymizer.anonymize(raw)
    calendar = calendar.copy()
    calendar["employee_id"] = calendar["employee_id"].map(anonymizer.pseudonymize_id)
    audit.log("pii_removal", f"PII removed via {anonymizer.engine}", items_removed=anonymizer.removed_count)

    # 3) Privacy: k-anonymity --------------------------------------------
    say("[3/9] Enforcing k-anonymity (k>=%d)..." % CONFIG.privacy.k_anonymity_threshold)
    enforcer = KAnonymityEnforcer(
        k=CONFIG.privacy.k_anonymity_threshold,
        quasi_identifiers=CONFIG.privacy.quasi_identifiers,
    )
    # we keep individual rows for HR-only modelling, but record the suppression
    # that *would* apply to any group-level report
    _ = enforcer.enforce(anon)
    audit.log("k_anonymity", "Computed k-anonymity suppression for group reports",
              suppressed_rows=enforcer.suppressed_rows, suppressed_groups=enforcer.suppressed_groups)

    # 4) Survey NLP: sentiment + themes ----------------------------------
    say("[4/9] Scoring survey sentiment (4 dimensions) + discovering themes...")
    sentiment = SurveySentimentAnalyzer()
    anon = sentiment.analyze(anon)
    discoverer = ThemeDiscoverer()
    themes = discoverer.discover_dataframe(anon)
    tracker = ThemeTracker()
    sentiment_trend = tracker.sentiment_trend(anon)
    audit.log("nlp", f"Sentiment via {sentiment.engine}; themes via {discoverer.engine}",
              themes_found=len(themes))

    # 5) ONA: graph + isolation ------------------------------------------
    say("[5/9] Building ONA collaboration graph + detecting isolation...")
    graph = build_collaboration_graph(calendar)
    centrality = compute_centrality(graph)
    isolation = detect_isolation(centrality)
    anon = anon.merge(isolation, on="employee_id", how="left")
    anon["isolation_score"] = anon["isolation_score"].fillna(anon["isolation_score"].median())
    anon["is_isolated"] = anon["is_isolated"].fillna(0).astype(int)
    isolated_count = int(anon["is_isolated"].sum())
    audit.log("ona", "Built collaboration graph + isolation scores",
              nodes=graph.number_of_nodes(), edges=graph.number_of_edges(), isolated=isolated_count)

    # 6) Survival model: Cox PH -> flight risk ---------------------------
    say("[6/9] Training Cox PH survival model + scoring 90-day flight risk...")
    cox = CoxFlightRiskModel(
        penalizer=CONFIG.model.cox_penalizer,
        horizon_days=CONFIG.model.flight_risk_horizon_days,
    )
    cox.fit(anon)
    scored = cox.predict_flight_risk(anon)
    survival_curve = cox.survival_curve(anon)
    high_risk_count = int((scored["risk_band"] == "High").sum())
    audit.log("model", f"Cox flight-risk via {cox.engine}",
              concordance=cox.concordance_, high_risk=high_risk_count)

    # 7) Org health (k-anonymized) + fairness ----------------------------
    say("[7/9] Computing Org Health Score + running fairness audit...")
    org_health = compute_org_health(scored, enforcer)
    auditor = FairnessAuditor()
    fairness = auditor.audit(scored)
    fairness_summary = auditor.summary(fairness)
    audit.log("fairness", f"Fairness audit via {auditor.engine}", **fairness_summary)

    # 8) Warehouse persistence (anonymized only) -------------------------
    say("[8/9] Writing anonymized tables to the analytics warehouse...")
    warehouse = Warehouse()
    warehouse.write("employee_scores", scored.drop(columns=["survey_response"], errors="ignore"))
    warehouse.write("org_health", org_health)
    warehouse.write("survey_themes", themes)
    warehouse.write("fairness_report", fairness)
    audit.log("warehouse", f"Persisted anonymized tables via {warehouse.backend}",
              tables=list(warehouse.written.keys()))

    # 9) HR Intelligence Agent -------------------------------------------
    say("[9/9] Generating confidential manager coaching briefs...")
    agent = HRCoachingAgent()
    briefs = agent.generate_all(scored)
    _write_briefs(briefs)
    audit.log("agent", f"Generated coaching briefs via {agent.engine}", briefs=len(briefs))

    # Dashboards ----------------------------------------------------------
    figures: dict[str, str] = {}
    if generate_dashboards:
        say("      Rendering dashboards + ONA network visualization...")
        from dashboards import generate_all_visuals

        figures = generate_all_visuals(
            {
                "survival_curve": survival_curve,
                "scored": scored,
                "sentiment_trend": sentiment_trend,
                "themes": themes,
                "fairness": fairness,
                "graph": graph,
                "isolation": isolation,
            }
        )
        audit.log("dashboard", "Rendered dashboard artefacts", artefacts=list(figures.keys()))

    audit.flush()

    return PipelineResult(
        n_employees=len(anon),
        pii_removed=anonymizer.removed_count,
        k_suppressed_rows=enforcer.suppressed_rows,
        warehouse_backend=warehouse.backend,
        sentiment_engine=sentiment.engine,
        topic_engine=discoverer.engine,
        cox_engine=cox.engine,
        concordance=cox.concordance_,
        agent_engine=agent.engine,
        isolated_count=isolated_count,
        high_risk_count=high_risk_count,
        org_health=org_health,
        themes=themes,
        fairness=fairness,
        fairness_summary=fairness_summary,
        briefs=briefs,
        figures=figures,
        audit_summary=audit.summary(),
    )


def _write_briefs(briefs: dict) -> None:
    for team, text in briefs.items():
        safe = "".join(c if c.isalnum() else "_" for c in team)
        (REPORTS_DIR / f"coaching_brief_{safe}.txt").write_text(text, encoding="utf-8")
