"""tests/test_policies.py
======================
Unit tests for Study 1 policies:
1. Policy selection logic: A1, A3, A4, A5, A6, B2, B3, B4, B5.
2. Budget matching: B2, B3, B4, B5 must have exactly k = k* = |INTERVENE(A6)| contacts.
3. Degenerate case handling: When k* = 0, group B selects 0 customers without error.
4. Composite RFM ranking properties.
"""

import unittest
import numpy as np
import pandas as pd
from src.study1.policies_s1 import compute_rfm_score, evaluate_policies


class TestPolicies(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)
        n = 100
        self.df = pd.DataFrame({
            "customer_id": [f"C{i}" for i in range(n)],
            "recency": np.random.uniform(1, 100, size=n),
            "frequency": np.random.randint(1, 10, size=n),
            "monetary_total": np.random.uniform(50, 1000, size=n),
            "ipt_mean": np.random.uniform(5, 30, size=n),
            "single_purchase": np.random.choice([0, 1], size=n),
            "tenure": np.random.uniform(100, 300, size=n),
            "event": np.random.choice([0, 1], size=n),
        })
        self.weibull_risk = np.random.uniform(0.1, 0.99, size=n)
        self.xgboost_risk = np.random.uniform(0.1, 0.99, size=n)
        self.aov = 100.0

    def test_rfm_score_range(self):
        rfm = compute_rfm_score(self.df)
        self.assertEqual(len(rfm), len(self.df))
        self.assertTrue(np.all(rfm >= 0.0) and np.all(rfm <= 1.0))

    def test_policy_budget_matching(self):
        p_anchor = 0.060882
        margin = 0.3
        cost_ratio = 0.02
        
        contacts = evaluate_policies(
            df=self.df,
            weibull_risk=self.weibull_risk,
            xgboost_risk=self.xgboost_risk,
            aov_market=self.aov,
            p_anchor=p_anchor,
            margin=margin,
            cost_ratio=cost_ratio,
            theta_low=0.3,
            theta_lost=0.95,
        )
        
        # Verify all 9 policy keys exist
        for k in ["A1", "A3", "A4", "A5", "A6", "B2", "B3", "B4", "B5"]:
            self.assertIn(k, contacts)
            
        k_star = int(np.sum(contacts["A6"]))
        
        # A1 is always 0
        self.assertEqual(np.sum(contacts["A1"]), 0)
        # A3 is ~40%
        self.assertEqual(np.sum(contacts["A3"]), 40)
        
        # B2, B3, B4, B5 must have exactly k_star contacts (or bounded by available in window for B5)
        self.assertEqual(np.sum(contacts["B2"]), k_star)
        self.assertEqual(np.sum(contacts["B3"]), k_star)
        self.assertEqual(np.sum(contacts["B4"]), k_star)
        self.assertLessEqual(np.sum(contacts["B5"]), k_star)

    def test_degenerate_zero_budget(self):
        # High cost_ratio making EVI universally negative -> k* = 0
        contacts = evaluate_policies(
            df=self.df,
            weibull_risk=self.weibull_risk,
            xgboost_risk=self.xgboost_risk,
            aov_market=self.aov,
            p_anchor=0.0001,
            margin=0.01,
            cost_ratio=10.0,
            theta_low=0.5,
            theta_lost=0.95,
        )
        self.assertEqual(np.sum(contacts["A6"]), 0)
        self.assertEqual(np.sum(contacts["B2"]), 0)
        self.assertEqual(np.sum(contacts["B3"]), 0)
        self.assertEqual(np.sum(contacts["B4"]), 0)
        self.assertEqual(np.sum(contacts["B5"]), 0)


if __name__ == "__main__":
    unittest.main()
