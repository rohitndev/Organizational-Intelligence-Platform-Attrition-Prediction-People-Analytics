"""Model behaviour: ONA isolation, Cox flight risk, org health."""

from src.ingestion import PIIAnonymizer, KAnonymityEnforcer
from src.nlp import SurveySentimentAnalyzer
from src.ona import build_collaboration_graph, compute_centrality, detect_isolation
from src.models import CoxFlightRiskModel, compute_org_health


def _enrich(hris, calendar):
    anon = PIIAnonymizer().anonymize(hris)
    cal = calendar.copy()
    pseudo = PIIAnonymizer()
    cal["employee_id"] = cal["employee_id"].map(pseudo.pseudonymize_id)
    anon["employee_id"] = anon["employee_id"]  # already pseudonymized above
    # re-map calendar ids to match the anonymized hris ids
    cal["employee_id"] = calendar["employee_id"].map(PIIAnonymizer().pseudonymize_id)
    anon = SurveySentimentAnalyzer().analyze(anon)
    graph = build_collaboration_graph(cal)
    iso = detect_isolation(compute_centrality(graph))
    anon = anon.merge(iso, on="employee_id", how="left")
    anon["isolation_score"] = anon["isolation_score"].fillna(anon["isolation_score"].median())
    anon["is_isolated"] = anon["is_isolated"].fillna(0).astype(int)
    return anon, graph


def test_ona_graph_has_nodes_and_edges(hris, calendar):
    cal = calendar.copy()
    graph = build_collaboration_graph(cal)
    assert graph.number_of_nodes() > 0
    assert graph.number_of_edges() > 0


def test_isolation_scores_in_range(hris, calendar):
    graph = build_collaboration_graph(calendar)
    iso = detect_isolation(compute_centrality(graph))
    assert iso["isolation_score"].between(0, 1).all()
    assert set(iso["is_isolated"].unique()).issubset({0, 1})


def test_flight_risk_is_probability(hris, calendar):
    anon, _ = _enrich(hris, calendar)
    cox = CoxFlightRiskModel().fit(anon)
    scored = cox.predict_flight_risk(anon)
    assert scored["flight_risk"].between(0, 1).all()
    assert set(scored["risk_band"].unique()).issubset({"Low", "Medium", "High"})


def test_survival_curve_is_monotonic_non_increasing(hris, calendar):
    anon, _ = _enrich(hris, calendar)
    cox = CoxFlightRiskModel().fit(anon)
    curve = cox.survival_curve(anon, max_months=36)
    diffs = curve["survival_probability"].diff().dropna()
    assert (diffs <= 1e-6).all(), "survival probability should not increase over time"


def test_org_health_respects_k_anonymity(hris, calendar):
    anon, _ = _enrich(hris, calendar)
    cox = CoxFlightRiskModel().fit(anon)
    scored = cox.predict_flight_risk(anon)
    enforcer = KAnonymityEnforcer(k=5)
    health = compute_org_health(scored, enforcer)
    if not health.empty:
        assert (health["headcount"] >= 5).all()
        assert health["org_health_score"].between(0, 100).all()
