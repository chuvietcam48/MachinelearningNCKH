"""tests/test_study3.py
====================
Unit tests for Study 3:
1. Scenario generation: S1 (constant), S2 (risk-proportional), S3 (bell-shaped), S4 (VIP sleeping dogs).
2. Policy evaluation: 8 policies generated with correct shapes and properties.
3. Regret non-negativity: Regret = V(Oracle) - V(pi) >= 0 for all policies.
"""

import unittest
import numpy as np
import pandas as pd
from src.study3.tau_scenarios import generate_tau_ground_truth
from src.study3.regret import evaluate_study3_policies, compute_policy_values_and_regret


class TestStudy3(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)
        n = 200
        self.df = pd.DataFrame({
            "customer_id": [f"C{i}" for i in range(n)],
            "recency": np.random.uniform(1, 100, size=n),
            "frequency": np.random.randint(1, 10, size=n),
            "monetary_total": np.random.uniform(50, 1000, size=n),
            "ipt_mean": np.random.uniform(5, 30, size=n),
            "single_purchase": np.random.choice([0, 1], size=n),
            "tenure": np.random.uniform(100, 300, size=n),
        })
        self.churn_risk = np.random.uniform(0.1, 0.9, size=n)
        self.m_tilde = self.df["monetary_total"].values / 100.0

    def test_scenario_s1_constant(self):
        tau, meta = generate_tau_ground_truth(self.df, self.churn_risk, self.m_tilde, "S1", tau_bar=0.05)
        self.assertEqual(len(tau), len(self.df))
        self.assertTrue(np.allclose(tau, 0.05))

    def test_scenario_s2_risk_proportional(self):
        tau, meta = generate_tau_ground_truth(self.df, self.churn_risk, self.m_tilde, "S2", tau_bar=0.05)
        self.assertEqual(len(tau), len(self.df))
        self.assertAlmostEqual(np.mean(tau), 0.05, places=3)
        # Higher risk should have higher tau
        high_risk_mask = self.churn_risk > np.median(self.churn_risk)
        self.assertGreater(np.mean(tau[high_risk_mask]), np.mean(tau[~high_risk_mask]))

    def test_scenario_s4_vip_sleeping_dogs(self):
        tau, meta = generate_tau_ground_truth(self.df, self.churn_risk, self.m_tilde, "S4", tau_bar=0.05, vip_sd_share=0.5, sd_effect=0.2)
        self.assertEqual(len(tau), len(self.df))
        # There should be negative tau values among VIPs
        self.assertGreater(meta["pct_negative_tau"], 0.0)
        p90_m = np.percentile(self.m_tilde, 90)
        vip_mask = self.m_tilde >= p90_m
        self.assertTrue(np.any(tau[vip_mask] < 0.0))

    def test_regret_and_oracle_property(self):
        tau_true, _ = generate_tau_ground_truth(self.df, self.churn_risk, self.m_tilde, "S2", tau_bar=0.05)
        tau_hat = tau_true + np.random.normal(0, 0.01, size=len(tau_true))
        
        contacts = evaluate_study3_policies(
            df=self.df,
            tau_true=tau_true,
            tau_hat=tau_hat,
            churn_risk=self.churn_risk,
            m_tilde=self.m_tilde,
            p_anchor=0.05,
            margin=0.3,
            cost_ratio=0.02,
        )
        
        # Verify 8 policies
        self.assertEqual(len(contacts), 8)
        
        metrics = compute_policy_values_and_regret(
            contacts=contacts,
            tau_true=tau_true,
            m_tilde=self.m_tilde,
            margin=0.3,
            cost_ratio=0.02,
            aov_market=100.0,
        )
        
        # Oracle must achieve the highest value and regret = 0
        self.assertEqual(metrics["Oracle"]["regret_aov"], 0.0)
        for pname, res in metrics.items():
            self.assertGreaterEqual(res["regret_aov"], -1e-6)
            self.assertLessEqual(res["value_aov"], metrics["Oracle"]["value_aov"] + 1e-6)


if __name__ == "__main__":
    unittest.main()
