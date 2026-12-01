"""Deterministic tests for the standalone evidence objective."""

from __future__ import annotations

import unittest

from residual_evidence_graph import (
    UnifiedObjective,
    greedy_select,
    beam_select,
    refine_selection,
    prefix_by_threshold,
    traverse_route,
)
from residual_evidence_graph.core import acquire_routes


class SetCoverage:
    def __init__(self, support):
        self.support = support

    def score(self, pages):
        covered = set()
        for page in pages:
            covered.update(self.support.get(page, ()))
        return len(covered) / 4.0


class NoVisualNeighbors:
    def query_neighbors(self, source, count):
        return []


class UnifiedObjectiveTest(unittest.TestCase):
    def setUp(self):
        self.text = SetCoverage({"a": {1}, "b": {2}, "c": {2, 3}, "d": {4}})
        self.visual = SetCoverage({"a": {1}, "b": {1, 2}, "c": {3}, "d": {4}})

    def test_residual_counts_only_uncovered_visual_mass(self):
        objective = UnifiedObjective()
        score, text, visual = objective.evidence_score(
            ("a",), self.text, self.visual
        )
        self.assertAlmostEqual(text, 0.25)
        self.assertAlmostEqual(visual, 0.25)
        self.assertAlmostEqual(score, 0.25 + 0.75 * 0.25)

    def test_utility_is_gain_plus_one_prior(self):
        objective = UnifiedObjective(structural_weight=0.10)
        row = objective.evaluate(["b"], ["a"], {"b": 0.5}, self.text, self.visual)
        expected_gain = (0.5 + 0.5 * 0.5) - (0.25 + 0.75 * 0.25)
        self.assertAlmostEqual(row["gain"], expected_gain)
        self.assertAlmostEqual(row["utility"], expected_gain + 0.05)

    def test_gain_gate_stops_redundant_route_despite_large_prior(self):
        text = SetCoverage({'a': {1}, 'b': {1}})
        visual = SetCoverage({})
        graph = {'outgoing': {'a': [{'source_page': 'a', 'target_page': 'b', 'edge_type': 'adjacent', 'edge_score': 1.}]}}
        options = dict(seed='a', seed_prior=1., context=[], graph=graph, objective=UnifiedObjective(structural_weight=1.), text_state=text, visual_state=visual, proposal_state=NoVisualNeighbors(), route_horizon=2, visual_neighbor_count=0)
        self.assertEqual(traverse_route(**options)['pages'], ['a', 'b'])
        self.assertEqual(traverse_route(**options, minimum_gain=1e-9)['pages'], ['a'])

    def test_acquisition_gain_gate_does_not_count_rejected_route_as_evidence(self):
        text = SetCoverage({'a': {1}, 'b': {1}, 'c': {2}})
        visual = SetCoverage({})
        routes = [{'seed': 'b', 'pages': ['b'], 'priors': {'b': 1.}}, {'seed': 'c', 'pages': ['c'], 'priors': {'c': 0.}}]
        options = dict(base_evidence=['a'], routes=routes, objective=UnifiedObjective(structural_weight=1.), text_state=text, visual_state=visual, max_routes=1)
        self.assertEqual(acquire_routes(**options)[0]['seed'], 'b')
        self.assertEqual(acquire_routes(**options, minimum_gain=.1)[0]['seed'], 'c')

    def test_final_selection_uses_unified_utility(self):
        selected, trace = greedy_select(
            ["a", "b", "c", "d"],
            {"a": 1.0, "b": 0.9, "c": 0.2, "d": 0.1},
            UnifiedObjective(structural_weight=0.10),
            self.text,
            self.visual,
            2,
        )
        self.assertEqual(len(selected), 2)
        self.assertEqual(len(trace), 2)

    def test_traversal_uses_same_utility(self):
        graph = {
            "outgoing": {
                "a": [
                    {
                        "source_page": "a",
                        "target_page": "b",
                        "edge_type": "adjacent",
                        "edge_score": 1.0,
                    },
                    {
                        "source_page": "a",
                        "target_page": "c",
                        "edge_type": "semantic",
                        "edge_score": 0.5,
                    },
                ]
            }
        }
        route = traverse_route(
            seed="a",
            seed_prior=1.0,
            context=[],
            graph=graph,
            objective=UnifiedObjective(structural_weight=0.0),
            text_state=self.text,
            visual_state=self.visual,
            proposal_state=NoVisualNeighbors(),
            route_horizon=2,
            visual_neighbor_count=0,
        )
        self.assertEqual(route["pages"], ["a", "c"])

    def test_threshold_is_prefix_stop(self):
        rows = [{"utility": 0.2}, {"utility": 0.1}, {"utility": 0.01}]
        self.assertEqual(len(prefix_by_threshold(rows, 0.05)), 2)

    def test_exchange_escapes_greedy_coverage_trap_without_changing_budget(self):
        text = SetCoverage({"a": {1, 2, 3, 4}, "b": {1, 2, 5}, "c": {3, 4, 6}})
        objective = UnifiedObjective(structural_weight=0, fusion="linear")
        initial, _ = greedy_select(["a", "b", "c"], {}, objective, text, self.visual, 2)
        refined, trace = refine_selection(initial, ["a", "b", "c"], {}, objective, text, self.visual, 4)
        self.assertEqual(set(initial), {"a", "b"})
        self.assertEqual(set(refined), {"b", "c"})
        self.assertEqual(len(refined), 2)
        self.assertEqual(len(trace), 1)
        self.assertGreater(trace[0]["objective_after"], trace[0]["objective_before"])
        self.assertEqual(initial, ["a", "b"])

    def test_exchange_respects_structural_prior_and_disabled_behavior(self):
        objective = UnifiedObjective(structural_weight=10, fusion="linear")
        initial = ["a", "b"]
        refined, trace = refine_selection(initial, ["a", "b", "c"], {"a": 1, "b": 1},
                                         objective, self.text, self.visual, 4)
        self.assertEqual(refined, initial)
        self.assertEqual(trace, [])
        disabled, trace = refine_selection(initial, ["a", "b", "c"], {},
                                          objective, self.text, self.visual, 0)
        self.assertEqual(disabled, initial)

    def test_beam_finds_complementary_pair_and_width_one_preserves_greedy(self):
        text = SetCoverage({"a": {1, 2, 3, 4}, "b": {1, 2, 5}, "c": {3, 4, 6}})
        objective = UnifiedObjective(structural_weight=0, fusion="linear")
        greedy, _ = greedy_select(["a", "b", "c"], {}, objective, text, self.visual, 2)
        narrow, _ = beam_select(["a", "b", "c"], {}, objective, text, self.visual, 2, width=1)
        wider, _ = beam_select(["a", "b", "c"], {}, objective, text, self.visual, 2, width=3)
        self.assertEqual(narrow, greedy)
        self.assertEqual(set(wider), {"b", "c"})
        self.assertEqual(len(wider), 2)

    def test_pointwise_selection_does_not_reward_complementarity(self):
        objective = UnifiedObjective(structural_weight=0.10, fusion="linear")
        residual, _ = greedy_select(
            ["a", "b", "c"],
            {"a": 0.0, "b": 1.0, "c": 0.0},
            objective,
            self.text,
            self.visual,
            2,
            decision_policy="residual",
        )
        pointwise, _ = greedy_select(
            ["a", "b", "c"],
            {"a": 0.0, "b": 1.0, "c": 0.0},
            objective,
            self.text,
            self.visual,
            2,
            decision_policy="pointwise",
        )
        self.assertNotEqual(residual, pointwise)
        self.assertEqual(pointwise, ["c", "b"])


if __name__ == "__main__":
    unittest.main()
