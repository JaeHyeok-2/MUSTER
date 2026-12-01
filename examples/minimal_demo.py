#!/usr/bin/env python3
"""Synthetic end-to-end example of M=3/H=4/K=8 selection."""

from __future__ import annotations

import json

from residual_evidence_graph import run_muster_query


class Coverage:
    def __init__(self, support):
        self.support = support

    def score(self, pages):
        covered = set()
        for page in pages:
            covered.update(self.support.get(page, ()))
        return len(covered) / 6.0

    def query_neighbors(self, source, count):
        return []


def edge(source, target, kind, score=1.0):
    return {
        "source_page": source,
        "target_page": target,
        "edge_type": kind,
        "edge_score": score,
    }


def main():
    ranking = [f"manual::{index}" for index in range(1, 11)]
    relevance = {page: 1.0 / (index + 1) for index, page in enumerate(ranking)}
    graph = {
        "outgoing": {
            "manual::1": [edge("manual::1", "manual::11", "reference")],
            "manual::2": [edge("manual::2", "manual::12", "semantic", 0.8)],
            "manual::3": [edge("manual::3", "manual::4", "adjacent")],
        }
    }
    text = Coverage({"manual::1": {1}, "manual::11": {2, 3}, "manual::4": {4}})
    visual = Coverage({"manual::2": {1}, "manual::12": {5, 6}})
    result = run_muster_query(
        initial_ranking=ranking,
        relevance=relevance,
        graph=graph,
        text_state=text,
        visual_state=visual,
    )
    summary = {
        "seeds": result["seeds"],
        "routes": [route["pages"] for route in result["routes"]],
        "candidate_pool": result["candidate_pool"],
        "final_pages": result["final_pages"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
