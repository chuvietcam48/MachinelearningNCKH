"""src/study1/policies_s1.py
======================
Implementation of the 9 re-engagement policies for Study 1:
- A1: No-contact (everyone WAIT)
- A3: RFM top-40%
- A4: Churn threshold (XGBoost p_churn > 0.5)
- A5: Survival-only (theta_low < risk <= theta_lost, no EVI filter)
- A6: Weibull + EVI (theta_low < risk <= theta_lost AND EVI > 0), k* = |INTERVENE|
- B2: Random (k = k*)
- B3: RFM top-k*
- B4: XGBoost top-k*
- B5: Survival-only top-k* (top-k* by risk in (theta_low, theta_lost])
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from .evi_s1 import compute_evi, make_evi_decision, DECISION_INTERVENE, DECISION_LOST, DECISION_WAIT


def compute_rfm_score(df: pd.DataFrame) -> np.ndarray:
    """Compute normalized composite RFM score in [0, 1].
    R: lower recency is better (more recent).
    F: higher frequency is better.
    M: higher monetary_total is better.
    """
    n = len(df)
    if n <= 1:
        return np.ones(n, dtype=float)
        
    r_rank = df["recency"].rank(ascending=False, pct=True).values  # low recency -> high score
    f_rank = df["frequency"].rank(ascending=True, pct=True).values
    m_rank = df["monetary_total"].rank(ascending=True, pct=True).values
    
    composite = (r_rank + f_rank + m_rank) / 3.0
    return composite


def evaluate_policies(
    df: pd.DataFrame,
    weibull_risk: np.ndarray,
    xgboost_risk: np.ndarray,
    aov_market: float,
    p_anchor: float,
    margin: float = 0.3,
    cost_ratio: float = 0.02,
    theta_low: float = 0.5,
    theta_lost: float = 0.95,
    rng: Optional[np.random.Generator] = None,
    logistic_risk: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Generate binary contact decisions (1=contact/INTERVENE, 0=no contact/WAIT)
    for all 9 policies on df.
    
    Returns dict: policy_id -> 1D boolean array of shape (N,) indicating contact.
    """
    if rng is None:
        rng = np.random.default_rng(42)
        
    n = len(df)
    if n == 0:
        return {}
        
    # 1. Compute M_tilde
    m_total = df["monetary_total"].values
    m_tilde = m_total / max(1e-6, aov_market)
    
    # 2. RFM composite scores
    rfm_scores = compute_rfm_score(df)
    
    # -------------------------------------------------------------
    # Policy A6: Weibull + EVI (Primary Policy)
    # -------------------------------------------------------------
    evi_scores = compute_evi(
        churn_risk=weibull_risk,
        m_tilde=m_tilde,
        p_anchor=p_anchor,
        margin=margin,
        cost_ratio=cost_ratio,
    )
    decisions_a6 = make_evi_decision(
        churn_risk=weibull_risk,
        evi=evi_scores,
        theta_low=theta_low,
        theta_lost=theta_lost,
    )
    a6_contact = (decisions_a6 == DECISION_INTERVENE)
    k_star = int(np.sum(a6_contact))
    
    # -------------------------------------------------------------
    # Policy A1: No-contact
    # -------------------------------------------------------------
    a1_contact = np.zeros(n, dtype=bool)
    
    # -------------------------------------------------------------
    # Policy A3: RFM top-40%
    # -------------------------------------------------------------
    k_rfm_40 = max(1, int(np.round(0.40 * n)))
    top_rfm_indices = np.argsort(-rfm_scores)[:k_rfm_40]
    a3_contact = np.zeros(n, dtype=bool)
    a3_contact[top_rfm_indices] = True
    
    # -------------------------------------------------------------
    # Policy A4: Churn threshold (XGBoost p_churn > 0.5)
    # -------------------------------------------------------------
    a4_contact = (xgboost_risk > 0.5)
    
    # -------------------------------------------------------------
    # Policy A5: Survival-only (theta_low < risk <= theta_lost, no EVI filter)
    # -------------------------------------------------------------
    a5_contact = (weibull_risk > theta_low) & (weibull_risk <= theta_lost)
    
    # -------------------------------------------------------------
    # Group B: Budget-matched policies (k = k*)
    # -------------------------------------------------------------
    if k_star == 0:
        b2_contact = np.zeros(n, dtype=bool)
        b3_contact = np.zeros(n, dtype=bool)
        b4_contact = np.zeros(n, dtype=bool)
        b5_contact = np.zeros(n, dtype=bool)
    else:
        # B2: Random k*
        b2_contact = np.zeros(n, dtype=bool)
        rand_indices = rng.choice(n, size=min(k_star, n), replace=False)
        b2_contact[rand_indices] = True
        
        # B3: RFM top-k*
        b3_contact = np.zeros(n, dtype=bool)
        b3_indices = np.argsort(-rfm_scores)[:min(k_star, n)]
        b3_contact[b3_indices] = True
        
        # B4: XGBoost top-k*
        b4_contact = np.zeros(n, dtype=bool)
        b4_indices = np.argsort(-xgboost_risk)[:min(k_star, n)]
        b4_contact[b4_indices] = True
        
        # B5: Survival-only top-k* (within window (theta_low, theta_lost])
        b5_contact = np.zeros(n, dtype=bool)
        in_window = np.where((weibull_risk > theta_low) & (weibull_risk <= theta_lost))[0]
        if len(in_window) <= k_star:
            b5_contact[in_window] = True
        else:
            # Sort by risk descending among those in window
            sorted_in_window = in_window[np.argsort(-weibull_risk[in_window])]
            b5_contact[sorted_in_window[:k_star]] = True
            
    # -------------------------------------------------------------
    # Group C: Alternative Risk Models under Same EVI Economic Gate
    # -------------------------------------------------------------
    # C1: XGBoost + EVI (same gate, same thresholds, XGBoost risk)
    evi_c1 = compute_evi(
        churn_risk=xgboost_risk,
        m_tilde=m_tilde,
        p_anchor=p_anchor,
        margin=margin,
        cost_ratio=cost_ratio,
    )
    decisions_c1 = make_evi_decision(
        churn_risk=xgboost_risk,
        evi=evi_c1,
        theta_low=theta_low,
        theta_lost=theta_lost,
    )
    c1_contact = (decisions_c1 == DECISION_INTERVENE)
    
    # C2: Logistic Regression + EVI (same gate, same thresholds, LR risk)
    if logistic_risk is not None:
        evi_c2 = compute_evi(
            churn_risk=logistic_risk,
            m_tilde=m_tilde,
            p_anchor=p_anchor,
            margin=margin,
            cost_ratio=cost_ratio,
        )
        decisions_c2 = make_evi_decision(
            churn_risk=logistic_risk,
            evi=evi_c2,
            theta_low=theta_low,
            theta_lost=theta_lost,
        )
        c2_contact = (decisions_c2 == DECISION_INTERVENE)
    else:
        c2_contact = np.zeros(n, dtype=bool)

    return {
        "A1": a1_contact,
        "A3": a3_contact,
        "A4": a4_contact,
        "A5": a5_contact,
        "A6": a6_contact,
        "B2": b2_contact,
        "B3": b3_contact,
        "B4": b4_contact,
        "B5": b5_contact,
        "C1": c1_contact,
        "C2": c2_contact,
    }
