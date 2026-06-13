"""Centrality metrics for the collaboration graph.

Computes degree, betweenness, and eigenvector centrality per employee. Low
centrality is the core ONA signal that predicts attrition: an employee who is
peripheral to the collaboration network is at elevated flight risk.
"""

from __future__ import annotations

import networkx as nx
import pandas as pd


def compute_centrality(graph: nx.Graph) -> pd.DataFrame:
    """Return a dataframe of centrality metrics indexed by employee_id."""
    if graph.number_of_nodes() == 0:
        return pd.DataFrame(
            columns=["employee_id", "degree_centrality", "betweenness_centrality",
                     "eigenvector_centrality", "weighted_degree"]
        )

    degree = nx.degree_centrality(graph)
    # exact betweenness is O(V*E); on large graphs approximate it with k-sampling
    n = graph.number_of_nodes()
    if n > 400:
        k = min(n, 200)
        betweenness = nx.betweenness_centrality(graph, k=k, weight="weight", normalized=True, seed=42)
    else:
        betweenness = nx.betweenness_centrality(graph, weight="weight", normalized=True)

    try:
        eigenvector = nx.eigenvector_centrality_numpy(graph, weight="weight")
    except Exception:
        # disconnected / convergence issues -> default to zero
        eigenvector = {n: 0.0 for n in graph.nodes}

    weighted_degree = dict(graph.degree(weight="weight"))

    rows = []
    for node in graph.nodes:
        rows.append(
            {
                "employee_id": node,
                "degree_centrality": round(degree.get(node, 0.0), 6),
                "betweenness_centrality": round(betweenness.get(node, 0.0), 6),
                "eigenvector_centrality": round(float(eigenvector.get(node, 0.0)), 6),
                "weighted_degree": float(weighted_degree.get(node, 0.0)),
            }
        )
    return pd.DataFrame(rows)
