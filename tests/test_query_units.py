from __future__ import annotations

import unittest

from residual_evidence_graph.query_units import StructuredEvidence


class QueryUnitTest(unittest.TestCase):
    def test_constraints_relations_and_stopword_filtered_ngrams(self):
        question = "Which unit with C2 supports 3 brigades after deployment?"
        idf = {token: 1.0 for token in question.lower().replace("?", "").split()}
        state = StructuredEvidence(question, idf, texts={})
        units = {(kind, tokens) for kind, tokens, _ in state.units}
        # Constraint context checks the immediate left position first and then
        # the immediate right position; it does not scan past a stopword.
        self.assertIn(("constraint", ("c2", "supports")), units)
        self.assertIn(("constraint", ("3", "supports")), units)
        self.assertIn(("relation", ("brigades", "after", "deployment")), units)
        self.assertIn(("phrase", ("unit", "c2")), units)
        self.assertIn(("phrase", ("c2", "supports")), units)

    def test_exact_duplicate_keys_collapse(self):
        state = StructuredEvidence("alpha alpha alpha", {"alpha": 1.0}, texts={})
        keys = [(kind, tokens) for kind, tokens, _ in state.units]
        self.assertEqual(len(keys), len(set(keys)))


if __name__ == "__main__":
    unittest.main()
