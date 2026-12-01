from __future__ import annotations

import unittest

from residual_evidence_graph import DEFAULT_CONFIG


class ReleaseConfigTest(unittest.TestCase):
    def test_reported_protocol_is_m3_h4_k8(self):
        self.assertEqual(DEFAULT_CONFIG.initial_seeds, 3)
        self.assertEqual(DEFAULT_CONFIG.route_horizon, 4)
        self.assertEqual(DEFAULT_CONFIG.initial_pool_k, 8)
        self.assertEqual(DEFAULT_CONFIG.final_k, 8)
        self.assertEqual(DEFAULT_CONFIG.auxiliary_routes, 0)
        self.assertEqual(DEFAULT_CONFIG.final_structural_weight, 0.0)


if __name__ == "__main__":
    unittest.main()
