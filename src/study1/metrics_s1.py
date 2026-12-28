"""src/study1/metrics_s1.py
====================
Evaluation metrics for survival and churn prediction models in Study 1:
- Harrell C-index (aligned with survival: higher survival score -> longer duration)
- Time-dependent AUC / ROC-AUC for binary churn at W
- Integrated Brier Score / Brier Score at W
- Decile Calibration (observed churn vs predicted churn)
- Bootstrap CI calculation at customer level
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import logging
import numpy as np
import pandas as pd
from lifelines.utils import concordance_index
from sklearn.metrics import roc_auc_score, brier_score_loss

logger = logging.getLogger(__name__)


def compute_survival_concordance(
    durations: np.ndarray,
    churn_risks: np.ndarray,
    events: np.ndarray,
) -> float:
    """Compute Harrell C-index for survival concordance.
    Higher churn_risk predicts longer duration (or non-purchase censored at W+1).
    """
    try:
        c_idx = concordance_index(durations, churn_risks, events)
        return float(c_idx)
    except Exception as e:
        logger.warning(f"C-index calculation error: {e}")
        return float("nan")



def compute_churn_auc(
    churn_labels: np.ndarray,
    churn_risks: np.ndarray,
) -> float:
    """Compute binary classification ROC-AUC for churn at window W.
    churn_labels: 1 if churned (no purchase), 0 if repeat purchase.
    churn_risks: predicted P(churn=1).
    """
    try:
        if len(np.unique(churn_labels)) < 2:
            return float("nan")
        return float(roc_auc_score(churn_labels, churn_risks))
    except Exception as e:
        logger.warning(f"ROC-AUC calculation error: {e}")
        return float("nan")


def compute_brier_score(
    churn_labels: np.ndarray,
    churn_risks: np.ndarray,
) -> float:
    """Compute Brier Score for churn probabilities at window W."""
    try:
        return float(brier_score_loss(churn_labels, churn_risks))
    except Exception as e:
        logger.warning(f"Brier score error: {e}")
        return float("nan")


def compute_calibration_by_decile(
    churn_labels: np.ndarray,
    churn_risks: np.ndarray,
    n_bins: int = 10,
) -> List[Dict[str, float]]:
    """Compute decile calibration table comparing predicted risk with observed churn rate."""
    df_cal = pd.DataFrame({"label": churn_labels, "pred": churn_risks})
    df_cal["bin"] = pd.qcut(df_cal["pred"], q=n_bins, duplicates="drop")
    
    table = []
    for bin_val, group in df_cal.groupby("bin", observed=True):
        table.append({
            "bin": str(bin_val),
            "n": len(group),
            "pred_mean": float(group["pred"].mean()),
            "obs_rate": float(group["label"].mean()),
            "error": float(group["pred"].mean() - group["label"].mean()),
        })
    return table


def evaluate_model_predictions(
    df_test: pd.DataFrame,
    predicted_risks: Dict[str, np.ndarray],
) -> Dict[str, Dict[str, Any]]:
    """Evaluate all models on test set."""
    durations = df_test["duration"].values
    events = df_test["event"].values
    churn_labels = df_test["churn"].values
    
    results = {}
    for model_name, risks in predicted_risks.items():
        c_idx = compute_survival_concordance(durations, risks, events)
        auc = compute_churn_auc(churn_labels, risks)
        brier = compute_brier_score(churn_labels, risks)
        cal = compute_calibration_by_decile(churn_labels, risks, n_bins=10)
        
        results[model_name] = {
            "c_index": c_idx,
            "auc": auc,
            "brier_score": brier,
            "calibration": cal,
        }
    return results
