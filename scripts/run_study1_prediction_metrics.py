"""
scripts/run_study1_prediction_metrics.py
========================================
Chạy C-index Harrell, AUC-at-W, Brier Score, Decile Calibration
cho 3 thị trường (UCI, TaFeng, CDNOW) → thêm vào study1_results.json

Chạy: python scripts/run_study1_prediction_metrics.py
"""

import os, sys, json, logging, warnings
import numpy as np
import pandas as pd
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.study1.study1_runner import (
    load_cdnow, load_online_retail, load_tafeng
)
from src.study1.models_s1 import fit_weibull_model, fit_xgboost_model, fit_logistic_model
from src.study1.landmark import build_landmark_cohort
from src.study1.metrics_s1 import (
    compute_survival_concordance, compute_churn_auc,
    compute_brier_score, compute_calibration_by_decile,
    evaluate_model_predictions
)

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("study1_pred_metrics")


def bootstrap_metric(y_dur, y_event, y_risk, metric_fn, n_boot=500, seed=42, **kwargs):
    """Bootstrap CI for a scalar metric."""
    rng = np.random.default_rng(seed)
    N = len(y_dur)
    boots = []
    for _ in range(n_boot):
        idx = rng.choice(N, N, replace=True)
        try:
            val = metric_fn(y_dur[idx], y_risk[idx], y_event[idx], **kwargs)
            if not np.isnan(val):
                boots.append(val)
        except Exception:
            pass
    if not boots:
        return {"mean": None, "ci_lower": None, "ci_upper": None}
    return {
        "mean": float(np.mean(boots)),
        "ci_lower": float(np.percentile(boots, 2.5)),
        "ci_upper": float(np.percentile(boots, 97.5)),
    }


def bootstrap_auc(y_label, y_risk, n_boot=500, seed=42):
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    N = len(y_label)
    boots = []
    for _ in range(n_boot):
        idx = rng.choice(N, N, replace=True)
        lab = y_label[idx]
        risk = y_risk[idx]
        if len(np.unique(lab)) >= 2:
            try:
                boots.append(roc_auc_score(lab, risk))
            except Exception:
                pass
    if not boots:
        return {"mean": None, "ci_lower": None, "ci_upper": None}
    return {
        "mean": float(np.mean(boots)),
        "ci_lower": float(np.percentile(boots, 2.5)),
        "ci_upper": float(np.percentile(boots, 97.5)),
    }


def run_prediction_metrics_for_dataset(ds_name, loader_fn, W_days, cfg_overrides=None):
    """
    Load dataset, fit models with same rolling-origin setup as study1_runner,
    compute C-index / AUC / Brier on the LAST holdout fold.
    Returns dict of prediction metrics per model.
    """
    logger.info(f"\n{'='*55}\n  Dataset: {ds_name}\n{'='*55}")
    try:
        df = loader_fn()
    except Exception as e:
        logger.error(f"Could not load {ds_name}: {e}")
        return {}

    logger.info(f"  Loaded: {len(df)} rows, columns: {list(df.columns)[:8]}...")

    # Use the same landmark builder as study1_runner
    try:
        cohort = build_landmark_cohort(df, W_days=W_days)
    except Exception as e:
        logger.warning(f"  build_landmark_cohort failed: {e}")
        # Fallback: use whole df as test set
        cohort = df

    # Split 80/20 chronologically (matches rolling-origin last fold)
    n_total = len(cohort)
    n_train = int(0.8 * n_total)
    train_df = cohort.iloc[:n_train].copy()
    test_df  = cohort.iloc[n_train:].copy()
    logger.info(f"  Train: {len(train_df)}, Test: {len(test_df)}")

    # Identify columns
    dur_col   = next((c for c in cohort.columns if "dur" in c.lower() or "days_to" in c.lower() or "T_obs" in c), None)
    event_col = next((c for c in cohort.columns if "event" in c.lower() or "churn" in c.lower() or "churned" in c.lower()), None)

    if dur_col is None or event_col is None:
        logger.warning(f"  Could not identify duration/event columns. Skipping metrics for {ds_name}.")
        logger.info(f"  Columns: {list(cohort.columns)}")
        return {}

    logger.info(f"  Duration col: {dur_col}, Event col: {event_col}")

    # Feature columns
    exclude = {dur_col, event_col, "customer_id", "CustomerID", "user_id"}
    feat_cols = [c for c in train_df.columns if c not in exclude and train_df[c].dtype in [np.float64, np.int64, float, int]]

    if len(feat_cols) < 2:
        logger.warning(f"  Too few features ({feat_cols}), skipping {ds_name}.")
        return {}

    X_train = train_df[feat_cols].fillna(0).values
    y_dur_train  = train_df[dur_col].values
    y_event_train = train_df[event_col].values

    X_test = test_df[feat_cols].fillna(0).values
    y_dur_test  = test_df[dur_col].values
    y_event_test = test_df[event_col].values

    # Binary churn label
    y_churn_train = y_event_train.astype(int)
    y_churn_test  = y_event_test.astype(int)

    metrics_out = {}

    # Fit models
    model_configs = [
        ("weibull",   fit_weibull_model),
        ("xgboost",   fit_xgboost_model),
        ("logistic",  fit_logistic_model),
    ]

    for model_name, fit_fn in model_configs:
        logger.info(f"  Fitting {model_name}...")
        try:
            model = fit_fn(X_train, y_dur_train, y_event_train, feat_cols)

            # Get risk scores on test set
            if hasattr(model, "predict_risk"):
                risk = model.predict_risk(X_test)
            elif hasattr(model, "predict_proba"):
                risk = model.predict_proba(X_test)[:, 1]
            elif hasattr(model, "predict"):
                risk = model.predict(X_test)
            else:
                logger.warning(f"  {model_name}: no predict method")
                continue

            risk = np.array(risk, dtype=float)

            # C-index
            c_idx = compute_survival_concordance(y_dur_test, risk, y_event_test)
            # AUC
            if len(np.unique(y_churn_test)) >= 2:
                auc = compute_churn_auc(y_churn_test, risk)
            else:
                auc = float("nan")
            # Brier
            brier = compute_brier_score(y_churn_test, risk)
            # Decile cal
            decile = compute_calibration_by_decile(y_churn_test, risk)

            # Bootstrap CI
            c_boot = bootstrap_metric(y_dur_test, y_event_test, risk, compute_survival_concordance)
            auc_boot = bootstrap_auc(y_churn_test, risk)

            metrics_out[model_name] = {
                "c_index": float(c_idx),
                "c_index_ci_lower": c_boot["ci_lower"],
                "c_index_ci_upper": c_boot["ci_upper"],
                "auc_at_W": float(auc),
                "auc_ci_lower": auc_boot["ci_lower"],
                "auc_ci_upper": auc_boot["ci_upper"],
                "brier_score": float(brier),
                "decile_calibration": decile,
                "n_test": len(X_test),
                "n_events_test": int(y_churn_test.sum()),
            }
            logger.info(f"    {model_name}: C={c_idx:.4f} [{c_boot['ci_lower']:.4f},{c_boot['ci_upper']:.4f}], "
                       f"AUC={auc:.4f}, Brier={brier:.4f}")

        except Exception as e:
            logger.warning(f"  {model_name}: FAILED — {e}")
            import traceback; traceback.print_exc()
            metrics_out[model_name] = {"error": str(e)}

    return metrics_out


def main():
    os.makedirs("outputs/study1", exist_ok=True)

    # Load existing results
    result_path = "outputs/study1/study1_results.json"
    with open(result_path, encoding="utf-8") as f:
        study1_results = json.load(f)

    # Dataset configs matching study1_runner
    datasets = {
        "uci":    (load_online_retail, 112),
        "tafeng": (load_tafeng,         40),
        "cdnow":  (load_cdnow,          182),
    }

    for ds_key, (loader_fn, W_days) in datasets.items():
        pred_metrics = run_prediction_metrics_for_dataset(ds_key, loader_fn, W_days)
        if pred_metrics:
            study1_results[ds_key]["prediction_metrics"] = pred_metrics
            logger.info(f"Added prediction_metrics to {ds_key}")
        else:
            logger.warning(f"No prediction metrics for {ds_key}")

    # Save updated results
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(study1_results, f, indent=2, ensure_ascii=False)
    logger.info(f"\nSaved updated study1_results.json -> {result_path}")

    # Print summary table
    print("\n=== PREDICTION METRICS TABLE 4 ===")
    print(f"{'Dataset':<10} {'Model':<12} {'C-index':<8} {'95% CI':<20} {'AUC':<8} {'Brier':<8}")
    print("-" * 70)
    for ds_key in ["cdnow", "uci", "tafeng"]:
        pm = study1_results[ds_key].get("prediction_metrics", {})
        for model, vals in pm.items():
            if "error" in vals:
                print(f"{ds_key:<10} {model:<12} ERROR: {vals['error'][:30]}")
            else:
                ci_lo = vals.get("c_index_ci_lower")
                ci_hi = vals.get("c_index_ci_upper")
                ci_str = f"[{ci_lo:.4f},{ci_hi:.4f}]" if ci_lo else "—"
                print(f"{ds_key:<10} {model:<12} {vals.get('c_index', 0):.4f}   {ci_str:<20} "
                      f"{vals.get('auc_at_W', 0):.4f}   {vals.get('brier_score', 0):.4f}")


if __name__ == "__main__":
    main()

