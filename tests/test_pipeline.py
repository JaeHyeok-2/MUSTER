from __future__ import annotations

import unittest

from residual_evidence_graph import run_muster_query


class Coverage:
    def __init__(self, support):
        self.support = support

    def score(self, pages):
        covered = set()
        for page in pages:
            covered.update(self.support.get(page, ()))
        return len(covered) / 8.0

    def query_neighbors(self, source, count):
        return []


class PipelineTest(unittest.TestCase):
    def test_three_shared_context_routes_and_strict_gain_final(self):
        ranking = [f"doc::{index}" for index in range(1, 11)]
        relevance = {page: 1.0 / (index + 1) for index, page in enumerate(ranking)}
        graph = {"outgoing": {}}
        for seed, target in zip(ranking[:3], ("doc::11", "doc::12", "doc::13")):
            graph["outgoing"][seed] = [{
                "source_page": seed,
                "target_page": target,
                "edge_type": "semantic",
                "edge_score": 0.9,
            }]
        text = Coverage({page: {index} for index, page in enumerate(ranking, 1)})
        visual = Coverage({"doc::11": {6}, "doc::12": {7}, "doc::13": {8}})
        result = run_muster_query(
            initial_ranking=ranking,
            relevance=relevance,
            graph=graph,
            text_state=text,
            visual_state=visual,
        )
        self.assertEqual(result["seeds"], ranking[:3])
        self.assertEqual(len(result["routes"]), 3)
        self.assertTrue(all(len(route["pages"]) <= 4 for route in result["routes"]))
        self.assertEqual(len(result["final_pages"]), 8)
        self.assertTrue(all(step["structural_prior"] == 0.0
                            for step in result["final_trace"]))


if __name__ == "__main__":
    unittest.main()
