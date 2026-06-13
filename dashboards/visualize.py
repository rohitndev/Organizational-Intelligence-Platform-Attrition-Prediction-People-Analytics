"""Generate dashboard artefacts from pipeline outputs.

Produces the figures referenced by the README and the BI dashboards:

* Cox survival curve
* Flight-risk heatmap by department
* Survey sentiment trends by quarter
* BERTopic / theme bar chart
* Fairness (disparity ratio) chart
* Interactive ONA network visualization (pyvis HTML)

Matplotlib uses the non-interactive ``Agg`` backend so it works headless. If
pyvis is not installed the ONA visualization is skipped gracefully.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import FIGURES_DIR, DASHBOARD_DIR  # noqa: E402
from src.nlp.sentiment import DIMENSIONS  # noqa: E402

_BLUE = "#1f3b63"
_ACCENT = "#3a7ca5"


def _save(fig, name: str) -> str:
    path = FIGURES_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def plot_survival_curve(curve: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(curve["month"], curve["survival_probability"], color=_BLUE, lw=2.5)
    ax.fill_between(curve["month"], curve["survival_probability"], color=_ACCENT, alpha=0.12)
    ax.set_title("Cox Proportional Hazard — Employee Survival Curve")
    ax.set_xlabel("Tenure (months)")
    ax.set_ylabel("Probability of retention")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25)
    return _save(fig, "cox_survival_curve.png")


def plot_flight_risk_heatmap(df: pd.DataFrame) -> str:
    pivot = (
        df.pivot_table(index="department", columns="risk_band", values="employee_id",
                       aggfunc="count", observed=True, fill_value=0)
        .reindex(columns=["Low", "Medium", "High"], fill_value=0)
    )
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    im = ax.imshow(pivot.to_numpy(), cmap="OrRd", aspect="auto")
    ax.set_xticks(range(len(pivot.columns)), pivot.columns)
    ax.set_yticks(range(len(pivot.index)), pivot.index)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            ax.text(j, i, int(pivot.iat[i, j]), ha="center", va="center", color="black", fontsize=9)
    ax.set_title("Flight-Risk Heatmap by Department")
    fig.colorbar(im, ax=ax, label="Headcount")
    return _save(fig, "flight_risk_heatmap.png")


def plot_sentiment_trends(trend: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    if not trend.empty:
        for d in DIMENSIONS:
            col = f"sentiment_{d}"
            if col in trend.columns:
                ax.plot(trend["survey_quarter"], trend[col], marker="o", label=d.replace("_", " "))
    ax.axhline(0, color="grey", lw=0.8, ls="--")
    ax.set_title("Survey Sentiment Trends by Quarter")
    ax.set_xlabel("Quarter")
    ax.set_ylabel("Mean sentiment (higher = healthier)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    return _save(fig, "sentiment_trends.png")


def plot_themes(themes: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    if not themes.empty:
        top = themes.head(8).iloc[::-1]
        ax.barh(top["label"], top["size"], color=_ACCENT)
        ax.set_xlabel("Responses in theme")
    ax.set_title("BERTopic — Discovered Survey Themes")
    return _save(fig, "bertopic_themes.png")


def plot_fairness(report: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    if not report.empty:
        labels = report["attribute"] + " · " + report["group"].astype(str)
        colors = ["#2a9d8f" if ok else "#e76f51" for ok in report["passes_four_fifths"]]
        ax.barh(labels, report["disparity_ratio"], color=colors)
        ax.axvline(0.8, color="black", ls="--", lw=1, label="four-fifths threshold")
        ax.legend(fontsize=8)
    ax.set_title("Fairness Audit — Disparity Ratio by Group")
    ax.set_xlabel("Disparity ratio (>= 0.8 passes)")
    return _save(fig, "fairness_audit.png")


def plot_ona_network(graph, isolation_df: pd.DataFrame) -> str | None:
    """Render an interactive ONA network (pyvis). Falls back to a static plot."""
    iso_map = dict(zip(isolation_df["employee_id"], isolation_df.get("is_isolated", [])))

    try:
        from pyvis.network import Network

        net = Network(
            height="700px", width="100%", bgcolor="#ffffff", font_color="#222",
            cdn_resources="remote",  # avoid writing a local lib/ folder
        )
        # sample for readability on large graphs
        nodes = list(graph.nodes)
        if len(nodes) > 250:
            import random

            random.seed(42)
            nodes = set(random.sample(nodes, 250))
            sub = graph.subgraph(nodes)
        else:
            sub = graph
        for n in sub.nodes:
            isolated = iso_map.get(n, 0) == 1
            net.add_node(
                n,
                label=" ",
                color="#e76f51" if isolated else "#3a7ca5",
                size=14 if isolated else 8,
                title=f"{'Isolated' if isolated else 'Connected'}",
            )
        for a, b, data in sub.edges(data=True):
            net.add_edge(a, b, value=data.get("weight", 1))
        path = DASHBOARD_DIR / "ona_network.html"
        net.write_html(str(path), notebook=False)
        return str(path)
    except Exception:
        # static fallback using networkx + matplotlib
        try:
            import networkx as nx

            fig, ax = plt.subplots(figsize=(8, 8))
            nodes = list(graph.nodes)[:200]
            sub = graph.subgraph(nodes)
            pos = nx.spring_layout(sub, seed=42)
            colors = ["#e76f51" if iso_map.get(n, 0) == 1 else "#3a7ca5" for n in sub.nodes]
            nx.draw_networkx_nodes(sub, pos, node_color=colors, node_size=40, ax=ax)
            nx.draw_networkx_edges(sub, pos, alpha=0.15, ax=ax)
            ax.set_title("Organizational Network Analysis — Collaboration Graph")
            ax.axis("off")
            return _save(fig, "ona_network.png")
        except Exception:
            return None


def generate_all_visuals(artifacts: dict) -> dict[str, str]:
    """Generate every dashboard artefact from a dict of pipeline outputs."""
    produced: dict[str, str] = {}

    if "survival_curve" in artifacts:
        produced["survival_curve"] = plot_survival_curve(artifacts["survival_curve"])
    if "scored" in artifacts:
        produced["flight_risk_heatmap"] = plot_flight_risk_heatmap(artifacts["scored"])
    if "sentiment_trend" in artifacts:
        produced["sentiment_trends"] = plot_sentiment_trends(artifacts["sentiment_trend"])
    if "themes" in artifacts:
        produced["themes"] = plot_themes(artifacts["themes"])
    if "fairness" in artifacts:
        produced["fairness"] = plot_fairness(artifacts["fairness"])
    if "graph" in artifacts and "isolation" in artifacts:
        ona = plot_ona_network(artifacts["graph"], artifacts["isolation"])
        if ona:
            produced["ona_network"] = ona

    return produced
