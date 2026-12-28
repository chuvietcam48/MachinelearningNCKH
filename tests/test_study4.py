"""tests/test_study4.py
====================
Unit tests for Study 4 (Value of LLM Voice & Decision Equivalence):
1. Partition integrity: Descriptors form a disjoint partition of exactly 33 features.
2. Equal contact volume: Both Model A and Model C contact the exact same number of customers.
3. TOST equivalence: Two One-Sided Tests calculation.
4. Random-effects meta-analysis: DerSimonian-Laird pooling and I^2 heterogeneity.
"""

import unittest
import numpy as np
import pandas as pd
from src.study4.prediction_models import (
    BEHAVIORAL_FEATURES,
    DESCRIPTOR_PARTITIONS,
    ALL_DESCRIPTORS,
    evaluate_tost_equivalence,
)
from src.study4.decision_equiv import compute_equal_volume_comparison, compute_breakeven_clv
from src.study4.meta_analysis import run_random_effects_meta_analysis


class TestStudy4(unittest.TestCase):
    def test_descriptor_partition_integrity(self):
        # Assert exactly 33 descriptors in total
        self.assertEqual(len(ALL_DESCRIPTORS), 33)
        self.assertEqual(len(set(ALL_DESCRIPTORS)), 33)
        
        # Verify all 6 group keys
        expected_groups = [
            "aspect_sentiment",
            "temporal_streak",
            "product_engagement",
            "review_depth",
            "customer_volatility",
            "complaint_intensity",
        ]
        for g in expected_groups:
            self.assertIn(g, DESCRIPTOR_PARTITIONS)
            
        # Verify group counts: 16, 7, 4, 3, 2, 1 = 33
        self.assertEqual(len(DESCRIPTOR_PARTITIONS["aspect_sentiment"]), 16)
        self.assertEqual(len(DESCRIPTOR_PARTITIONS["temporal_streak"]), 7)
        self.assertEqual(len(DESCRIPTOR_PARTITIONS["product_engagement"]), 4)
        self.assertEqual(len(DESCRIPTOR_PARTITIONS["review_depth"]), 3)
        self.assertEqual(len(DESCRIPTOR_PARTITIONS["customer_volatility"]), 2)
        self.assertEqual(len(DESCRIPTOR_PARTITIONS["complaint_intensity"]), 1)

    def test_equal_volume_comparison(self):
        np.random.seed(42)
        n = 1000
        durations = np.random.uniform(1, 271, size=n)
        events = (durations <= 270).astype(int)
        risk_a = np.random.uniform(0.1, 0.9, size=n)
        risk_c = risk_a + np.random.normal(0, 0.05, size=n)
        
        df_res = compute_equal_volume_comparison(
            y_true_duration=durations,
            y_true_event=events,
            risk_model_a=risk_a,
            risk_model_c=risk_c,
            contact_fractions=[0.05, 0.10, 0.20],
        )
        
        self.assertEqual(len(df_res), 3)
        # Check that k_contacted equals 50, 100, 200
        self.assertEqual(df_res.iloc[0]["k_contacted"], 50)
        self.assertEqual(df_res.iloc[1]["k_contacted"], 100)
        self.assertEqual(df_res.iloc[2]["k_contacted"], 200)
        
        # Jaccard similarity must be in [0, 1]
        for _, row in df_res.iterrows():
            self.assertTrue(0.0 <= row["jaccard_similarity"] <= 1.0)
            self.assertTrue(0.0 <= row["pct_customers_changed"] <= 1.0)

    def test_breakeven_clv(self):
        be_clv = compute_breakeven_clv(
            delta_churners_per_customer=0.01,
            c_llm_per_customer=0.005,
            p_resp=0.060882,
            margin=0.30,
        )
        self.assertGreater(be_clv, 0.0)
        self.assertLess(be_clv, 100.0)

    def test_tost_equivalence(self):
        rng = np.random.default_rng(42)
        # Tight bootstrap distribution strictly within [-0.03, +0.03]
        diffs_tight = rng.normal(0.005, 0.004, size=500)
        res_tight = evaluate_tost_equivalence(diffs_tight, margin=0.03)
        self.assertIn("p_tost", res_tight)
        self.assertIn("is_equivalent", res_tight)
        self.assertTrue(res_tight["is_equivalent"])
        self.assertLess(res_tight["p_tost"], 0.05)
        self.assertLess(res_tight["ci_lower"], res_tight["mean_diff"])
        self.assertGreater(res_tight["ci_upper"], res_tight["mean_diff"])
        # Verify CI width reflects true bootstrap SD (~4 * 0.004 = 0.016), NOT divided by sqrt(500)
        self.assertGreater(res_tight["ci_upper"] - res_tight["ci_lower"], 0.010)

        # Wide bootstrap distribution spanning outside [-0.03, +0.03] (e.g. Olist SE ~ 0.048)
        diffs_wide = rng.normal(0.033, 0.048, size=500)
        res_wide = evaluate_tost_equivalence(diffs_wide, margin=0.03)
        self.assertFalse(res_wide["is_equivalent"])
        self.assertGreater(res_wide["p_tost"], 0.40)

    def test_meta_analysis(self):
        effects = np.array([0.015, 0.012, 0.018])
        ses = np.array([0.003, 0.004, 0.003])
        meta = run_random_effects_meta_analysis(effects, ses)
        self.assertAlmostEqual(meta["pooled_effect"], 0.015, places=2)
        self.assertIn("ci_lower", meta)
        self.assertIn("ci_upper", meta)


if __name__ == "__main__":
    unittest.main()
