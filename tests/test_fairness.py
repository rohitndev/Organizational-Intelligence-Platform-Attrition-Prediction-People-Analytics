"""Fairness audit and survey NLP sanity checks."""

from src.nlp import SurveySentimentAnalyzer, ThemeDiscoverer
from src.models import FairnessAuditor


def test_sentiment_dimensions_present(hris):
    scored = SurveySentimentAnalyzer().analyze(hris)
    for dim in ("manager_trust", "growth", "inclusion", "burnout"):
        col = f"sentiment_{dim}"
        assert col in scored.columns
        assert scored[col].between(-1, 1).all()


def test_theme_discovery_returns_themes(hris):
    themes = ThemeDiscoverer(n_topics=4).discover_dataframe(hris)
    assert not themes.empty
    assert {"topic_id", "size", "keywords"}.issubset(themes.columns)


def test_fairness_report_structure(hris):
    df = hris.copy()
    # synthetic flight_risk for the audit
    df["flight_risk"] = (df["overtime"] * 0.5 + df["job_level"].rsub(5) * 0.1).clip(0, 1)
    report = FairnessAuditor().audit(df)
    assert {"attribute", "group", "disparity_ratio", "passes_four_fifths"}.issubset(report.columns)
    assert report["disparity_ratio"].between(0, 1.0001).all()
