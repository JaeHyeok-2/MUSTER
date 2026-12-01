from __future__ import annotations

import unittest

import torch

from residual_evidence_graph.pdf_inference import build_graph


class PdfInferenceTest(unittest.TestCase):
    def test_graph_has_no_semantic_self_loops_and_keeps_reference_edge(self):
        rows = [
            {"page_id": "doc::1", "text": "See Table B-2."},
            {"page_id": "doc::2", "text": "Table B-2\nRequired support"},
            {"page_id": "doc::3", "text": "Other material"},
            {"page_id": "doc::4", "text": "More material"},
        ]
        vectors = torch.eye(4)
        graph = build_graph(rows, vectors, semantic_top_k=3)
        edges = [edge for values in graph["outgoing"].values() for edge in values]
        self.assertTrue(any(edge["source_page"] == "doc::1" and
                            edge["target_page"] == "doc::2" and
                            edge["edge_type"] == "reference" for edge in edges))
        self.assertFalse(any(edge["source_page"] == edge["target_page"] for edge in edges))
        semantic = [edge for edge in edges if edge["edge_type"] == "semantic"]
        self.assertEqual(len(semantic), 12)


if __name__ == "__main__":
    unittest.main()
