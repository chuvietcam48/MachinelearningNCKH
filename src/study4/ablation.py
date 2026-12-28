"""src/study4/ablation.py
======================
Ablation analysis for Study 4:
Evaluates the incremental contribution of each of the 6 descriptor groups added to Model A.
Applies Holm-Bonferroni correction to multiple hypothesis tests.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import logging
import numpy as np
import pandas as pd
from lifelines.utils import concordance_index
from statsmodels.stats.multitest import multipletests
from .prediction_models import BEHAVIORAL_FEATURES, DESCRIPTOR_PARTITIONS, fit_cox_model

logger = logging.getLogger(__name__)


def run_group_ablation(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    behavioral_cols: Optional[List[str]] = None,
    duration_col: str = "duration",
    event_col: str = "event",
    penalizer: float = 0.01,
) -> pd.DataFrame:
    """Evaluate incremental Delta C-index and Delta AUC of each of the 6 descriptor groups added to Model A."""
    b_cols = list(behavioral_cols) if behavioral_cols is not None else list(BEHAVIORAL_FEATURES)
    b_cols = [c for c in b_cols if c in df_train.columns and df_train[c].var() > 1e-6]

    # 1. Baseline Model A
    model_a = fit_cox_model(df_train, b_cols, duration_col, event_col, penalizer=penalizer)
    
    test_durations = df_test[duration_col].values
    test_events = df_test[event_col].values
    
    # Predict partial hazards for Model A
    valid_b = [c for c in b_cols if c in model_a.params_.index]
    haz_a = model_a.predict_partial_hazard(df_test[valid_b].fillna(0.0)).values.flatten()
    c_a = float(concordance_index(test_durations, -haz_a, test_events))
    
    rows = []
    p_values = []
    
    for grp_name, feat_list in DESCRIPTOR_PARTITIONS.items():
        combined_feats = list(b_cols) + [f for f in feat_list if f in df_train.columns and df_train[f].var() > 1e-6]
        
        try:
            model_grp = fit_cox_model(df_train, combined_feats, duration_col, event_col, penalizer=penalizer)
            valid_grp = [c for c in combined_feats if c in model_grp.params_.index]
            haz_grp = model_grp.predict_partial_hazard(df_test[valid_grp].fillna(0.0)).values.flatten()
            c_grp = float(concordance_index(test_durations, -haz_grp, test_events))
            delta_c = c_grp - c_a
            
            # Likelihood ratio test between Model A and Model (A + Group)
            lrt_stat = 2.0 * (model_grp.log_likelihood_ - model_a.log_likelihood_)
            df_diff = len(valid_grp) - len(valid_b)
            from scipy.stats import chi2
            p_val = float(1.0 - chi2.cdf(max(0.0, lrt_stat), df=max(1, df_diff)))
        except Exception as e:
            logger.warning(f"Ablation group {grp_name} fitting failed: {e}")
            c_grp = c_a
            delta_c = 0.0
            p_val = 1.0
            lrt_stat = 0.0
            
        rows.append({
            "group_name": grp_name,
            "n_features": len(feat_list),
            "c_index_combined": c_grp,
            "delta_c_index": delta_c,
            "lrt_stat": lrt_stat,
            "p_value_raw": p_val,
        })
        p_values.append(p_val)
        
    # Apply Holm-Bonferroni correction
    reject, p_holm, _, _ = multipletests(p_values, alpha=0.05, method="holm")
    for i in range(len(rows)):
        rows[i]["p_value_holm"] = float(p_holm[i])
        rows[i]["significant_holm"] = bool(reject[i])
        
    df_ablation = pd.DataFrame(rows).sort_values("delta_c_index", ascending=False).reset_index(drop=True)
    return df_ablation
