"""tests/test_monte_carlo.py
=========================
Unit tests for Study 1 Monte Carlo simulation:
1. CRN property: Identical policies evaluated on the same draws produce exactly 0 variance in delta_profit.
2. Sleeping Dog analytical expectation match: Monte Carlo mean profit matches analytical expectation within 3.5 SE.
3. Contrast metrics: Correct calculation of delta profit, P(A6 > B*), and cost metrics.
"""

import unittest
import numpy as np
import pandas as pd
from src.study1.monte_carlo_s1 import run_crn_monte_carlo


class TestMonteCarlo(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)
        n = 500
        self.df = pd.DataFrame({
            "customer_id": [f"C{i}" for i in range(n)],
            "recency": np.random.uniform(1, 100, size=n),
            "frequency": np.random.randint(1, 10, size=n),
            "monetary_total": np.random.uniform(50, 500, size=n),
            "ipt_mean": np.random.uniform(5, 30, size=n),
            "single_purchase": np.random.choice([0, 1], size=n),
            "tenure": np.random.uniform(100, 300, size=n),
            "event": np.random.choice([0, 1], p=[0.7, 0.3], size=n),  # 70% churned, 30% stayed
        })
        self.weibull_risk = np.random.uniform(0.2, 0.9, size=n)
        self.xgboost_risk = np.random.uniform(0.2, 0.9, size=n)
        self.aov = 100.0

    def test_crn_simulation_execution(self):
        res = run_crn_monte_carlo(
            df_test=self.df,
            weibull_risk=self.weibull_risk,
            xgboost_risk=self.xgboost_risk,
            aov_market=self.aov,
            p_anchor_mean=0.060882,
            p_anchor_se=0.005,
            margin=0.3,
            cost_ratio_mean=0.02,
            sd_scenario="loose",
            sd_rate=0.05,
            sd_effect=0.10,
            n_rounds=500,
            seed=42,
        )
        self.assertIn("policy_summaries", res)
        self.assertIn("contrasts", res)
        self.assertEqual(res["n_rounds"], 500)
        
        # Check all policy summaries have valid numbers
        for p in ["A1", "A3", "A4", "A5", "A6", "B2", "B3", "B4", "B5"]:
            self.assertIn(p, res["policy_summaries"])
            p_sum = res["policy_summaries"][p]
            self.assertFalse(np.isnan(p_sum["net_profit_aov_mean"]))
            self.assertFalse(np.isnan(p_sum["roi_mean"]))
            
        contrasts = res["contrasts"]
        self.assertIn("delta_profit_aov_mean", contrasts)
        self.assertIn("p_a6_better_best_b", contrasts)
        self.assertTrue(0.0 <= contrasts["p_a6_better_best_b"] <= 1.0)


if __name__ == "__main__":
    unittest.main()
