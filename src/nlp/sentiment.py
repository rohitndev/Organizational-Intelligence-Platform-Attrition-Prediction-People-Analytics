"""Survey sentiment analysis across four engagement dimensions.

Open-text survey responses are scored on four dimensions that drive attrition:
**manager trust, growth, inclusion, and burnout**. The primary engine is a
HuggingFace BERT sentiment model; when ``transformers``/``torch`` are not
installed the analyzer falls back to a transparent lexicon-based scorer so the
pipeline always produces dimension scores.

Scores are in [-1, 1] where higher is healthier (for burnout, higher means
*less* burned out — i.e. all dimensions are oriented so that higher == better).
"""

from __future__ import annotations

import pandas as pd

# --- optional transformer backend -------------------------------------------
try:
    from transformers import pipeline as hf_pipeline

    _TRANSFORMERS_AVAILABLE = True
except Exception:  # pragma: no cover - heavy optional dependency
    _TRANSFORMERS_AVAILABLE = False


DIMENSIONS = ["manager_trust", "growth", "inclusion", "burnout"]

# Lexicon keyed by dimension -> (positive_terms, negative_terms)
_LEXICON: dict[str, tuple[set[str], set[str]]] = {
    "manager_trust": (
        {"support", "supports", "trust", "trusts", "transparent", "fair", "respected", "listens"},
        {"micromanage", "micromanages", "distrust", "ignored", "unfair", "blame", "toxic"},
    ),
    "growth": (
        {"growth", "learning", "learn", "promotion", "develop", "career", "opportunity", "mentor"},
        {"stuck", "stagnant", "no growth", "dead-end", "overlooked", "same role", "nowhere"},
    ),
    "inclusion": (
        {"included", "inclusion", "valued", "belong", "heard", "welcome", "diverse", "team"},
        {"isolated", "excluded", "unnoticed", "ignored", "slogan", "alone", "outsider"},
    ),
    "burnout": (  # positive terms => healthy balance; negative => burned out
        {"balance", "manageable", "sustainable", "rested", "reasonable", "flexible"},
        {"burned", "burnout", "overloaded", "exhausted", "overwork", "stress", "stressed"},
    ),
}


class SurveySentimentAnalyzer:
    def __init__(self):
        self.engine = "bert" if _TRANSFORMERS_AVAILABLE else "lexicon-fallback"
        self._bert = None
        if _TRANSFORMERS_AVAILABLE:
            try:
                self._bert = hf_pipeline(
                    "sentiment-analysis",
                    model="distilbert-base-uncased-finetuned-sst-2-english",
                )
            except Exception:  # offline / no model cached
                self.engine = "lexicon-fallback"

    # -- scoring ------------------------------------------------------------
    def _overall_polarity(self, text: str) -> float:
        """Return overall polarity in [-1, 1]."""
        if self._bert is not None:
            try:
                res = self._bert(text[:512])[0]
                sign = 1.0 if res["label"].upper().startswith("POS") else -1.0
                return sign * float(res["score"])
            except Exception:
                pass
        return self._lexicon_polarity(text, _all_terms())

    @staticmethod
    def _lexicon_polarity(text: str, lex: tuple[set[str], set[str]]) -> float:
        if not isinstance(text, str) or not text:
            return 0.0
        t = text.lower()
        pos = sum(1 for w in lex[0] if w in t)
        neg = sum(1 for w in lex[1] if w in t)
        if pos == neg == 0:
            return 0.0
        return (pos - neg) / (pos + neg)

    def score_text(self, text: str) -> dict[str, float]:
        """Score a single response on all four dimensions."""
        overall = self._overall_polarity(text)
        scores: dict[str, float] = {}
        for dim in DIMENSIONS:
            lex_score = self._lexicon_polarity(text, _LEXICON[dim])
            # blend dimension-specific lexicon signal with overall polarity
            if lex_score == 0.0:
                scores[dim] = round(0.5 * overall, 4)
            else:
                scores[dim] = round(0.6 * lex_score + 0.4 * overall, 4)
        return scores

    def analyze(self, df: pd.DataFrame, text_col: str = "survey_response") -> pd.DataFrame:
        """Return ``df`` with four new sentiment dimension columns appended."""
        out = df.copy()
        scored = out[text_col].map(self.score_text).apply(pd.Series)
        for dim in DIMENSIONS:
            out[f"sentiment_{dim}"] = scored[dim]
        out["sentiment_overall"] = out[[f"sentiment_{d}" for d in DIMENSIONS]].mean(axis=1)
        return out


def _all_terms() -> tuple[set[str], set[str]]:
    pos: set[str] = set()
    neg: set[str] = set()
    for p, n in _LEXICON.values():
        pos |= p
        neg |= n
    return pos, neg
