"""tests/test_landmark.py
======================
Unit tests for Study 1 landmark rolling-origin feature extraction:
1. Temporal integrity: All features strictly derived from dates < cutoff.
2. Target integrity: Event and duration derived strictly from [cutoff, cutoff + W).
3. Purged rolling-origin folds: train cutoffs c_i must satisfy c_i + W <= c_test.
4. Single-purchase handling: IPT mean imputed and single_purchase flag set.
"""

import unittest
import numpy as np
import pandas as pd
from src.study1.landmark import (
    adapt_market_transactions,
    compute_ipt_p95,
    estimate_horizon_w,
    generate_cutoffs,
    extract_snapshot_features,
    prepare_rolling_origin_folds,
)


class TestLandmark(unittest.TestCase):
    def setUp(self):
        # Create a synthetic transaction stream for 10 customers over 120 days
        np.random.seed(42)
        base_date = pd.Timestamp("2020-01-01")
        records = []
        
        # Cust 1: Regular customer with 4 purchases
        for d in [5, 25, 45, 75]:
            records.append({"CustomerID": "C1", "InvoiceDate": base_date + pd.Timedelta(days=d), "TotalSpend": 100.0})
        # Cust 2: Single purchase on day 10
        records.append({"CustomerID": "C2", "InvoiceDate": base_date + pd.Timedelta(days=10), "TotalSpend": 50.0})
        # Cust 3: Churned early (days 2, 12), no purchase after day 50
        records.append({"CustomerID": "C3", "InvoiceDate": base_date + pd.Timedelta(days=2), "TotalSpend": 80.0})
        records.append({"CustomerID": "C3", "InvoiceDate": base_date + pd.Timedelta(days=12), "TotalSpend": 70.0})
        # Cust 4: First purchase late (day 60)
        records.append({"CustomerID": "C4", "InvoiceDate": base_date + pd.Timedelta(days=60), "TotalSpend": 120.0})
        
        self.df_raw = pd.DataFrame(records)
        self.base_date = base_date
        self.df_std = adapt_market_transactions(self.df_raw, market="uci")

    def test_schema_adaptation(self):
        self.assertIn("customer_id", self.df_std.columns)
        self.assertIn("date", self.df_std.columns)
        self.assertIn("amount", self.df_std.columns)
        self.assertEqual(len(self.df_std), len(self.df_raw))

    def test_horizon_w_estimation(self):
        cutoff_test = self.base_date + pd.Timedelta(days=60)
        W, meta = estimate_horizon_w(self.df_std, cutoff_test)
        self.assertGreaterEqual(W, 7)
        self.assertLessEqual(W, 30)  # bounded by 50% of window (60 days)
        self.assertIn("p95_ipt_raw", meta)

    def test_snapshot_temporal_integrity(self):
        cutoff = self.base_date + pd.Timedelta(days=50)
        W = 30
        sn = extract_snapshot_features(self.df_std, cutoff, W)
        
        # Cust 4 has first purchase on day 60 (after cutoff 50) -> should NOT be in snapshot
        self.assertNotIn("C4", sn["customer_id"].values)
        
        # Cust 1, 2, 3 should be eligible
        self.assertIn("C1", sn["customer_id"].values)
        self.assertIn("C2", sn["customer_id"].values)
        self.assertIn("C3", sn["customer_id"].values)
        
        # Check C1: purchases at days 5, 25, 45 before cutoff 50.
        # Recency = 50 - 45 = 5 days. Frequency = 3. Single purchase = 0.
        c1_row = sn[sn["customer_id"] == "C1"].iloc[0]
        self.assertEqual(c1_row["recency"], 5.0)
        self.assertEqual(c1_row["frequency"], 3)
        self.assertEqual(c1_row["single_purchase"], 0)
        # Purchase at day 75 is in [50, 80) -> event = 1, duration = (75 - 50) + 1 = 26
        self.assertEqual(c1_row["event"], 1)
        self.assertEqual(c1_row["duration"], 26)
        self.assertEqual(c1_row["churn"], 0)
        
        # Check C2: single purchase at day 10.
        c2_row = sn[sn["customer_id"] == "C2"].iloc[0]
        self.assertEqual(c2_row["frequency"], 1)
        self.assertEqual(c2_row["single_purchase"], 1)
        self.assertTrue(np.isnan(c2_row["ipt_mean"]))
        # No purchase in [50, 80) -> event = 0, churn = 1, duration = W + 1 = 31
        self.assertEqual(c2_row["event"], 0)
        self.assertEqual(c2_row["churn"], 1)
        self.assertEqual(c2_row["duration"], 31)

    def test_purged_rolling_origin_folds(self):
        W = 20
        min_d = self.df_std["date"].min()
        max_d = self.df_std["date"].max()
        cutoffs = generate_cutoffs(min_d, max_d, W=W, n_cutoffs=4)
        
        self.assertGreaterEqual(len(cutoffs), 2)
        folds = prepare_rolling_origin_folds(self.df_std, W=W, cutoffs=cutoffs)
        
        for fold in folds:
            c_test = fold["test_cutoff"]
            for c_train in fold["train_cutoffs"]:
                # Purge condition: c_train + W <= c_test
                self.assertLessEqual(c_train + pd.Timedelta(days=W), c_test)
            # Ensure no NaNs in ipt_mean after imputation
            self.assertFalse(fold["df_train"]["ipt_mean"].isna().any())
            self.assertFalse(fold["df_test"]["ipt_mean"].isna().any())


if __name__ == "__main__":
    unittest.main()
