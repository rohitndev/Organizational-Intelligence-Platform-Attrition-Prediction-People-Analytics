"""Build the collaboration graph from calendar co-attendance metadata.

Nodes are (pseudonymized) employees; an edge connects two employees who
attended the same meeting, weighted by how many meetings they shared. No meeting
content is ever used — only co-attendance counts.
"""

from __future__ import annotations

from itertools import combinations

import networkx as nx
import pandas as pd


def build_collaboration_graph(calendar: pd.DataFrame) -> nx.Graph:
    """Return a weighted ``networkx.Graph`` of employee collaboration."""
    graph = nx.Graph()

    # ensure every employee is a node even if they attended nothing
    graph.add_nodes_from(calendar["employee_id"].unique())

    edge_weights: dict[tuple[str, str], int] = {}
    for _, attendees in calendar.groupby("meeting_id", observed=True)["employee_id"]:
        people = sorted(set(attendees.tolist()))
        for a, b in combinations(people, 2):
            key = (a, b)
            edge_weights[key] = edge_weights.get(key, 0) + 1

    for (a, b), w in edge_weights.items():
        graph.add_edge(a, b, weight=w)

    return graph
