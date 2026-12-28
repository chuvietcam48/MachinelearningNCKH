"""
tests/test_quantile_table.py
============================
Unit tests for quantile table, Sleeping Dog detection, and BLP regression.
"""

import unittest
import numpy as np
import pandas as pd
from src.causal.quantile_table import (
    compute_quantile_table,
    compute_sleeping_dog_metrics,
    compute_blp_regression,
)


class TestQuantileTable(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.N = 10_000
        self.T = self.rng.integers(0, 2, self.N)
        self.tau = self.rng.uniform(-0.1, 0.3, self.N)
        p = np.clip(0.1 + self.T * self.tau, 0.0, 1.0)
        self.y = self.rng.binomial(1, p)
        # Add a bit of noise to tau_hat
        self.tau_hat = self.tau + self.rng.normal(0, 0.05, self.N)

    def test_quantile_table_structure(self):
        q_table = compute_quantile_table(self.y, self.T, self.tau_hat, n_quantiles=5)
        self.assertEqual(len(q_table), 5)
        self.assertIn("quantile", q_table.columns)
        self.assertIn("ate", q_table.columns)
        self.assertIn("se", q_table.columns)
        self.assertIn("ci_lower", q_table.columns)
        self.assertIn("ci_upper", q_table.columns)
        self.assertIn("is_negative_significant", q_table.columns)

        # Monotonicity check: Q1 (highest tau_hat) should have higher ATE than Q5
        ate_q1 = q_table.loc[q_table["quantile"] == "Q1", "ate"].values[0]
        ate_q5 = q_table.loc[q_table["quantile"] == "Q5", "ate"].values[0]
        self.assertGreater(ate_q1, ate_q5)

    def test_sleeping_dog_metrics(self):
        sd_metrics = compute_sleeping_dog_metrics(self.y, self.T, self.tau_hat, n_quantiles=5)
        self.assertIn("sd_rate_strict", sd_metrics)
        self.assertIn("sd_rate_loose", sd_metrics)
        self.assertIn("sd_effect_relative", sd_metrics)
        self.assertIsInstance(sd_metrics["sd_rate_strict"], float)
        self.assertIsInstance(sd_metrics["sd_rate_loose"], float)

        # sd_rate_loose should be approximately the fraction of negative tau
        self.assertGreater(sd_metrics["sd_rate_loose"], 0.1)

    def test_blp_regression(self):
        blp = compute_blp_regression(self.y, self.T, self.tau_hat)
        self.assertIn("beta_1_ate", blp)
        self.assertIn("beta_2_calibration", blp)
        # Calibration coefficient beta_2 should be positive and close to 1
        self.assertGreater(blp["beta_2_calibration"], 0.5)
        self.assertLess(blp["beta_2_calibration"], 1.5)


if __name__ == "__main__":
    unittest.main()
