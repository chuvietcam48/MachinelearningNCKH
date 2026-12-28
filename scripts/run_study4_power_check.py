"""
scripts/run_study4_power_check.py
=================================
Statistical Power & Equivalence Evaluation under the Null Hypothesis (Step D).
Runs on Grocery_and_Gourmet_Food and CDs_and_Vinyl cohorts.

For N in {5k, 10k, 20k}:
- 60/20/20 chronological split by f_i.
- Model A vs. Model A + 33 Gaussian noise features N(0, 1) (seed 42).
- Reports:
  * Number of test events (E_test)
  * Point estimate of Delta C
  * Customer-cluster bootstrap 95% CI (B = 500)
  * Standard Error (SE) and MDE (2.8 * SE)
  * Binary equivalence test: Is 95% CI within [-0.03, +0.03]?
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.metrics import concordance_index_censored

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("power_check")

ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT_DIR / "outputs" / "study4"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def run_power_check_for_category(cat_name: str, B_boot: int = 500) -> Dict[str, Any]:
    parquet_path = OUTPUT_DIR / f"eligible_cohort_{cat_name}.parquet"
    if not parquet_path.exists():
        raise FileNotFoundError(f"Missing cohort parquet: {parquet_path}")

    logger.info(f"=== Running Null-Power Check for {cat_name} ===")
    df_all = pd.read_parquet(parquet_path)
    logger.info(f"Loaded {len(df_all):,} eligible episodes.")

    base_features = ["prior_rev_count", "cur_ep_rev_count", "prior_ep_count"]
    results = {}

    for N in [5000, 10000, 20000]:
        logger.info(f"--- Testing N = {N:,} ---")
        if len(df_all) < N:
            sample_df = df_all.copy()
            actual_n = len(df_all)
        else:
            np.random.seed(42)
            sample_idx = np.random.choice(len(df_all), size=N, replace=False)
            sample_df = df_all.iloc[sample_idx].copy()
            actual_n = N

        # 60/20/20 chronological split by f_i
        sample_df = sample_df.sort_values("f_i").reset_index(drop=True)
        n = len(sample_df)
        n_train = int(0.60 * n)
        n_val = int(0.20 * n)

        train_df = sample_df.iloc[:n_train].copy()
        val_df = sample_df.iloc[n_train:n_train + n_val].copy()
        test_df = sample_df.iloc[n_train + n_val:].copy().reset_index(drop=True)

        n_test = len(test_df)
        e_test = int(test_df["event"].sum())
        event_rate_test = float(test_df["event"].mean())
        unique_test_cust = int(test_df["uid"].nunique())

        logger.info(f"Test Set: N={n_test:,}, Events={e_test:,} ({event_rate_test:.2%}), Unique Customers={unique_test_cust:,}")

        # Standardize base features
        scaler = StandardScaler()
        X_train_base = scaler.fit_transform(train_df[base_features])
        X_test_base = scaler.transform(test_df[base_features])

        # Generate 33 Gaussian noise features N(0, 1)
        rng = np.random.RandomState(42)
        noise_train = rng.randn(len(train_df), 33)
        noise_test = rng.randn(len(test_df), 33)

        X_train_noisy = np.hstack([X_train_base, noise_train])
        X_test_noisy = np.hstack([X_test_base, noise_test])

        # Prepare structured survival targets
        # Censored duration = 270.0 for evaluation
        test_durations = test_df["duration"].copy().values.astype(float)
        test_durations[test_df["event"] == 0] = 270.0

        y_train = np.array(
            list(zip(train_df["event"].astype(bool), train_df["duration"].astype(float))),
            dtype=[("Event", "?"), ("Duration", "<f8")]
        )
        y_test = np.array(
            list(zip(test_df["event"].astype(bool), test_durations)),
            dtype=[("Event", "?"), ("Duration", "<f8")]
        )

        # Fit Model A
        cph_base = CoxPHSurvivalAnalysis(alpha=0.001)
        cph_base.fit(X_train_base, y_train)
        pred_test_base = cph_base.predict(X_test_base)

        # Fit Model A + 33 Noise
        cph_noisy = CoxPHSurvivalAnalysis(alpha=0.001)
        cph_noisy.fit(X_train_noisy, y_train)
        pred_test_noisy = cph_noisy.predict(X_test_noisy)

        # Point C-indices
        c_base = concordance_index_censored(y_test["Event"], y_test["Duration"], pred_test_base)[0]
        c_noisy = concordance_index_censored(y_test["Event"], y_test["Duration"], pred_test_noisy)[0]
        delta_c_point = float(c_noisy - c_base)

        logger.info(f"Point Estimates: C_base={c_base:.4f}, C_noisy={c_noisy:.4f}, Delta_C={delta_c_point:+.4f}")

        # Customer-cluster bootstrap (B = 500)
        logger.info(f"Running customer-cluster bootstrap (B = {B_boot})...")
        boot_uids = test_df["uid"].unique()
        n_boot_uids = len(boot_uids)
        uid_to_indices = test_df.groupby("uid").indices

        boot_deltas = []
        rng_boot = np.random.RandomState(42)

        for b in range(B_boot):
            sampled_uids = rng_boot.choice(boot_uids, size=n_boot_uids, replace=True)
            # Gather row indices
            sample_rows = [idx for u in sampled_uids for idx in uid_to_indices[u]]
            sample_rows = np.array(sample_rows)

            y_b_event = y_test["Event"][sample_rows]
            y_b_duration = y_test["Duration"][sample_rows]
            pred_b_base = pred_test_base[sample_rows]
            pred_b_noisy = pred_test_noisy[sample_rows]

            # Require >= 2 events to compute C-index
            if np.sum(y_b_event) < 2 or len(np.unique(pred_b_base)) < 2 or len(np.unique(pred_b_noisy)) < 2:
                continue

            try:
                cb = concordance_index_censored(y_b_event, y_b_duration, pred_b_base)[0]
                cn = concordance_index_censored(y_b_event, y_b_duration, pred_b_noisy)[0]
                boot_deltas.append(cn - cb)
            except Exception:
                continue

        boot_deltas = np.array(boot_deltas)
        se = float(np.std(boot_deltas))
        ci_lower = float(np.percentile(boot_deltas, 2.5))
        ci_upper = float(np.percentile(boot_deltas, 97.5))
        mde = float(2.8 * se)
        is_equivalent = bool(ci_lower >= -0.03 and ci_upper <= 0.03)

        logger.info(f"Bootstrap Results: 95% CI = [{ci_lower:+.4f}, {ci_upper:+.4f}], SE={se:.4f}, MDE={mde:.4f}, Equivalent={is_equivalent}")

        results[f"N_{N}"] = {
            "requested_N": N,
            "actual_N": actual_n,
            "n_test": n_test,
            "e_test": e_test,
            "test_event_rate": event_rate_test,
            "unique_test_customers": unique_test_cust,
            "c_base": float(c_base),
            "c_noisy": float(c_noisy),
            "delta_c_point": delta_c_point,
            "se": se,
            "mde_2_8_se": mde,
            "ci_95_lower": ci_lower,
            "ci_95_upper": ci_upper,
            "ci_width": float(ci_upper - ci_lower),
            "equivalent_pm_0_03": is_equivalent,
        }

    out_file = OUTPUT_DIR / f"power_check_{cat_name}.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Saved power check to: {out_file}")

    return results


def main():
    logger.info("Starting Study 4 Null-Power Checks across Categories...")
    cats = ["Grocery_and_Gourmet_Food", "CDs_and_Vinyl"]
    all_power = {}
    for c in cats:
        all_power[c] = run_power_check_for_category(c, B_boot=500)

    master_power_file = OUTPUT_DIR / "study4_power_check_all.json"
    with open(master_power_file, "w", encoding="utf-8") as f:
        json.dump(all_power, f, indent=2)
    logger.info(f"Master power check saved to: {master_power_file}")


if __name__ == "__main__":
    main()
