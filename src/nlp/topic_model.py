"""Unsupervised theme discovery on open-text survey responses.

Identifies emerging concern themes (e.g. a growing "compensation unfairness"
cluster). The primary engine is **BERTopic**; when it is not installed the
discoverer falls back to a TF-IDF + KMeans topic model using scikit-learn, which
yields the same shape of output (topic id, size, top keywords) so downstream
code and dashboards are unaffected.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

# --- optional BERTopic backend ----------------------------------------------
try:
    from bertopic import BERTopic

    _BERTOPIC_AVAILABLE = True
except Exception:  # pragma: no cover - heavy optional dependency
    _BERTOPIC_AVAILABLE = False


_STOPWORDS = "english"


@dataclass
class Theme:
    topic_id: int
    size: int
    keywords: list[str]
    label: str


class ThemeDiscoverer:
    def __init__(self, n_topics: int = 6, random_state: int = 42):
        self.n_topics = n_topics
        self.random_state = random_state
        self.engine = "bertopic" if _BERTOPIC_AVAILABLE else "tfidf-kmeans-fallback"

    def discover(self, texts: list[str]) -> list[Theme]:
        texts = [t for t in texts if isinstance(t, str) and t.strip()]
        if not texts:
            return []

        if _BERTOPIC_AVAILABLE:
            try:
                return self._discover_bertopic(texts)
            except Exception:
                self.engine = "tfidf-kmeans-fallback"
        return self._discover_tfidf(texts)

    # -- BERTopic -----------------------------------------------------------
    def _discover_bertopic(self, texts: list[str]) -> list[Theme]:
        model = BERTopic(nr_topics=self.n_topics, verbose=False)
        topics, _ = model.fit_transform(texts)
        info = model.get_topic_info()
        themes: list[Theme] = []
        for _, row in info.iterrows():
            tid = int(row["Topic"])
            if tid == -1:  # outlier topic
                continue
            words = [w for w, _ in model.get_topic(tid)][:8]
            themes.append(
                Theme(topic_id=tid, size=int(row["Count"]), keywords=words, label=", ".join(words[:3]))
            )
        return themes

    # -- TF-IDF + KMeans fallback ------------------------------------------
    def _discover_tfidf(self, texts: list[str]) -> list[Theme]:
        n_topics = min(self.n_topics, max(2, len(set(texts))))
        vec = TfidfVectorizer(stop_words=_STOPWORDS, max_features=500, ngram_range=(1, 2))
        X = vec.fit_transform(texts)
        n_topics = min(n_topics, X.shape[0])

        km = KMeans(n_clusters=n_topics, random_state=self.random_state, n_init=10)
        labels = km.fit_predict(X)

        terms = vec.get_feature_names_out()
        centroids = km.cluster_centers_
        themes: list[Theme] = []
        for tid in range(n_topics):
            top_idx = centroids[tid].argsort()[::-1][:8]
            keywords = [str(terms[i]) for i in top_idx]
            size = int((labels == tid).sum())
            themes.append(
                Theme(topic_id=tid, size=size, keywords=keywords, label=", ".join(keywords[:3]))
            )
        themes.sort(key=lambda t: t.size, reverse=True)
        return themes

    def discover_dataframe(self, df: pd.DataFrame, text_col: str = "survey_response") -> pd.DataFrame:
        themes = self.discover(df[text_col].tolist())
        return pd.DataFrame(
            [{"topic_id": t.topic_id, "size": t.size, "label": t.label,
              "keywords": ", ".join(t.keywords)} for t in themes]
        )
