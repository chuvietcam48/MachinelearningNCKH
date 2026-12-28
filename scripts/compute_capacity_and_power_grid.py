"""
scripts/compute_capacity_and_power_grid.py
==========================================
Capacity Calculation (Step 4) and Penalized Power Check with Validation-Tuned Lambda (Step 5).

Evaluates:
- Review counts for N in {1k, 2k, 5k, 10k} x K in {3, 5, 10, 20}.
- Chronological 60/20/20 train/val/test split.
- Regularization parameter lambda tuned on Validation fold via grid search.
- Customer-cluster bootstrap (B = 500) on Test fold to obtain:
  * Delta C point estimate
  * 95% CI of Delta C
  * SE and MDE (2.8 * SE)
  * Binary equivalence test within [-0.03, +0.03].
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.metrics import concordance_index_censored

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("capacity_power")

ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT_DIR / "outputs" / "study4"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LAMBDA_GRID = [1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0]


def tune_lambda_on_val(
    X_train: np.ndarray, y_train: np.ndarray,
    X_val: np.ndarray, y_val: np.ndarray,
    grid: List[float] = LAMBDA_GRID
) -> float:
    best_c = -1.0
    best_lam = grid[0]
    for lam in grid:
        try:
            model = CoxPHSurvivalAnalysis(alpha=lam)
            model.fit(X_train, y_train)
            pred_val = model.predict(X_val)
            c_val = concordance_index_censored(y_val["Event"], y_val["Duration"], pred_val)[0]
            if c_val > best_c:
                best_c = c_val
                best_lam = lam
        except Exception:
            continue
    return best_lam


def process_category(cat_name: str) -> Dict[str, Any]:
    parquet_path = OUTPUT_DIR / f"eligible_cohort_{cat_name}.parquet"
    if not parquet_path.exists():
        raise FileNotFoundError(f"Missing cohort parquet: {parquet_path}")

    logger.info(f"=== Processing Capacity & Tuned Power Check for {cat_name} ===")
    df_all = pd.read_parquet(parquet_path)
    logger.info(f"Total eligible episodes in cohort: {len(df_all):,}")

    base_features = ["prior_rev_count", "cur_ep_rev_count", "prior_ep_count"]

    capacity_grid = {}
    power_results = {}

    for N in [1000, 2000, 5000, 10000]:
        logger.info(f"--- Evaluating N = {N:,} ---")
        np.random.seed(42)
        if len(df_all) < N:
            sample_df = df_all.copy()
            actual_n = len(df_all)
        else:
            sample_idx = np.random.choice(len(df_all), size=N, replace=False)
            sample_df = df_all.iloc[sample_idx].copy()
            actual_n = N

        # Step 4: Review counts across K in {3, 5, 10, 20}
        k_counts = {}
        for K in [3, 5, 10, 20]:
            total_revs = int((sample_df["cur_ep_rev_count"] + np.minimum(sample_df["prior_rev_count"], K)).sum())
            k_counts[f"K_{K}"] = total_revs

        capacity_grid[f"N_{N}"] = {
            "requested_N": N,
            "actual_N": actual_n,
            "unique_customers": int(sample_df["uid"].nunique()),
            "sampled_events": int(sample_df["event"].sum()),
            "sampled_event_rate": float(sample_df["event"].mean()),
            "review_counts": k_counts,
        }

        # Step 5: Chronological 60/20/20 train/val/test split by f_i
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

        logger.info(f"Split: Train={len(train_df):,}, Val={len(val_df):,}, Test={n_test:,} (Events={e_test:,})")

        # Standardize features
        scaler = StandardScaler()
        X_train_base = scaler.fit_transform(train_df[base_features])
        X_val_base = scaler.transform(val_df[base_features])
        X_test_base = scaler.transform(test_df[base_features])

        # Generate 33 noise features N(0, 1) (seed 42)
        rng = np.random.RandomState(42)
        noise_train = rng.randn(len(train_df), 33)
        noise_val = rng.randn(len(val_df), 33)
        noise_test = rng.randn(len(test_df), 33)

        X_train_noisy = np.hstack([X_train_base, noise_train])
        X_val_noisy = np.hstack([X_val_base, noise_val])
        X_test_noisy = np.hstack([X_test_base, noise_test])

        # Structured survival targets
        # Censored duration = 270.0 for test evaluation
        val_durations = val_df["duration"].copy().values.astype(float)
        val_durations[val_df["event"] == 0] = 270.0

        test_durations = test_df["duration"].copy().values.astype(float)
        test_durations[test_df["event"] == 0] = 270.0

        y_train = np.array(
            list(zip(train_df["event"].astype(bool), train_df["duration"].astype(float))),
            dtype=[("Event", "?"), ("Duration", "<f8")]
        )
        y_val = np.array(
            list(zip(val_df["event"].astype(bool), val_durations)),
            dtype=[("Event", "?"), ("Duration", "<f8")]
        )
        y_test = np.array(
            list(zip(test_df["event"].astype(bool), test_durations)),
            dtype=[("Event", "?"), ("Duration", "<f8")]
        )

        # Tune lambda on validation fold
        lam_base = tune_lambda_on_val(X_train_base, y_train, X_val_base, y_val)
        lam_noisy = tune_lambda_on_val(X_train_noisy, y_train, X_val_noisy, y_val)

        logger.info(f"Validation tuned lambda: Base={lam_base}, Noisy={lam_noisy}")

        # Fit with tuned lambdas
        cph_base = CoxPHSurvivalAnalysis(alpha=lam_base)
        cph_base.fit(X_train_base, y_train)
        pred_test_base = cph_base.predict(X_test_base)

        cph_noisy = CoxPHSurvivalAnalysis(alpha=lam_noisy)
        cph_noisy.fit(X_train_noisy, y_train)
        pred_test_noisy = cph_noisy.predict(X_test_noisy)

        # Point estimates on test fold
        c_base = concordance_index_censored(y_test["Event"], y_test["Duration"], pred_test_base)[0]
        c_noisy = concordance_index_censored(y_test["Event"], y_test["Duration"], pred_test_noisy)[0]
        delta_c_point = float(c_noisy - c_base)

        # Customer-cluster bootstrap (B = 500)
        boot_uids = test_df["uid"].unique()
        n_boot_uids = len(boot_uids)
        uid_to_indices = test_df.groupby("uid").indices

        boot_deltas = []
        rng_boot = np.random.RandomState(42)

        for b in range(500):
            sampled_uids = rng_boot.choice(boot_uids, size=n_boot_uids, replace=True)
            sample_rows = np.array([idx for u in sampled_uids for idx in uid_to_indices[u]])

            y_b_event = y_test["Event"][sample_rows]
            y_b_duration = y_test["Duration"][sample_rows]
            pred_b_base = pred_test_base[sample_rows]
            pred_b_noisy = pred_test_noisy[sample_rows]

            if np.sum(y_b_event) < 2:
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

        logger.info(f"Results N={N}: Delta_C={delta_c_point:+.4f}, 95% CI=[{ci_lower:+.4f}, {ci_upper:+.4f}], SE={se:.4f}, MDE={mde:.4f}, Equiv={is_equivalent}")

        power_results[f"N_{N}"] = {
            "requested_N": N,
            "actual_N": actual_n,
            "n_test": n_test,
            "e_test": e_test,
            "test_event_rate": event_rate_test,
            "unique_test_customers": unique_test_cust,
            "tuned_lambda_base": lam_base,
            "tuned_lambda_noisy": lam_noisy,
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

    return {
        "category": cat_name,
        "capacity_grid": capacity_grid,
        "power_results": power_results,
    }


def main():
    logger.info("Starting Step 4 & 5: Capacity Grid & Tuned Power Checks...")
    cats = ["Grocery_and_Gourmet_Food", "CDs_and_Vinyl"]
    all_data = {}
    for c in cats:
        all_data[c] = process_category(c)

    out_file = OUTPUT_DIR / "capacity_and_tuned_power_grid.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(all_data, f, indent=2)
    logger.info(f"Master capacity and power grid saved to: {out_file}")


if __name__ == "__main__":
    main()
