"""src/study4/decision_equiv.py
===========================
Decision Equivalence Analysis for Study 4 (Value of LLM Voice).
Implements:
1. Primary Analysis: Equal contact volume comparison across contact fractions f in {5%, 10%, 20%, f_intervene}.
   Measures ranking quality difference (Delta profit / 1k customers) without economic gating distortions.
2. Secondary Analysis: Full gated economic rule with parameter kappa_4 = (p * margin * CLV) / C_contact.
3. Decision similarity: Jaccard overlap and decision change percentage between Model A and Model C.
4. Break-even economics: Minimal kappa_4* and break-even CLV to cover LLM scoring cost C_LLM.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import logging
import numpy as np
import pandas as pd
from src.study1.evi_s1 import compute_evi, make_evi_decision, DECISION_INTERVENE

logger = logging.getLogger(__name__)


def compute_equal_volume_comparison(
    y_true_duration: np.ndarray,
    y_true_event: np.ndarray,
    risk_model_a: np.ndarray,
    risk_model_c: np.ndarray,
    contact_fractions: Optional[List[float]] = None,
    p_resp: float = 0.060882,
    margin: float = 0.30,
    clv_usd: float = 50.0,
    c_contact_usd: float = 1.0,
) -> pd.DataFrame:
    """Primary Analysis: Compare Model A vs Model C at identical contact volumes f."""
    if contact_fractions is None:
        contact_fractions = [0.05, 0.10, 0.20]
        
    n = len(risk_model_a)
    events = np.asarray(y_true_event, dtype=int)  # 1 = purchased / engaged, 0 = churned
    churners = (events == 0)
    
    records = []
    for f in contact_fractions:
        k = max(1, int(np.round(f * n)))
        
        # Top-k under Model A
        idx_a = np.argsort(-risk_model_a)[:k]
        mask_a = np.zeros(n, dtype=bool)
        mask_a[idx_a] = True
        
        # Top-k under Model C
        idx_c = np.argsort(-risk_model_c)[:k]
        mask_c = np.zeros(n, dtype=bool)
        mask_c[idx_c] = True
        
        # Jaccard similarity & change rate
        intersection = np.sum(mask_a & mask_c)
        union = np.sum(mask_a | mask_c)
        jaccard = float(intersection / max(1, union))
        diff_count = np.sum(mask_a != mask_c)
        pct_changed = float(diff_count / n)
        
        # Rescued customers: churners who are contacted and respond
        # Expected value under policy = k_contacted * ( -c_contact + p_resp * margin * CLV * (churners_in_pi / k) )
        n_churn_a = np.sum(churners[mask_a])
        n_churn_c = np.sum(churners[mask_c])
        
        profit_a = n_churn_a * p_resp * margin * clv_usd - k * c_contact_usd
        profit_c = n_churn_c * p_resp * margin * clv_usd - k * c_contact_usd
        delta_profit = profit_c - profit_a
        delta_per_1k = float((delta_profit / n) * 1000.0)
        
        records.append({
            "contact_fraction": f,
            "k_contacted": k,
            "jaccard_similarity": jaccard,
            "pct_customers_changed": pct_changed,
            "churners_captured_model_a": int(n_churn_a),
            "churners_captured_model_c": int(n_churn_c),
            "delta_churners_captured": int(n_churn_c - n_churn_a),
            "profit_model_a_usd": float(profit_a),
            "profit_model_c_usd": float(profit_c),
            "delta_profit_usd": float(delta_profit),
            "delta_profit_per_1k_usd": delta_per_1k,
        })
        
    return pd.DataFrame(records)


def compute_breakeven_clv(
    delta_churners_per_customer: float,
    c_llm_per_customer: float = 0.005,
    p_resp: float = 0.060882,
    margin: float = 0.30,
) -> float:
    """Calculate minimal CLV (in USD) such that Delta profit from LLM features covers LLM scoring cost.
    Delta profit = N * delta_churners_per_cust * p_resp * margin * CLV >= N * c_llm_per_cust
    => CLV* = c_llm_per_cust / (delta_churners_per_cust * p_resp * margin).
    """
    denom = delta_churners_per_customer * p_resp * margin
    if denom <= 0:
        return float("inf")
    return float(c_llm_per_customer / denom)
