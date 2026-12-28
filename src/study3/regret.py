"""src/study3/regret.py
=====================
Policy definitions, value functions, and regret evaluation for Study 3:
Implements 8 policies:
1. RFM top-40%
2. Churn top-k (budget matched to Constant EVI)
3. Survival-only (theta_low < risk <= theta_lost)
4. Constant EVI (Weibull + EVI using p_anchor)
5. Constant EVI + VIP Guard (Constant EVI with VIP tau_hat < 0 filter)
6. Uplift-only (tau_hat > 0)
7. Personalised EVI (margin * M_tilde * tau_hat - cost_ratio > 0)
8. Oracle (margin * M_tilde * tau_true - cost_ratio > 0)

Computes V(pi), Regret = V(Oracle) - V(pi), Sleeping Dog exposure, and P(Personalised > Constant EVI).
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from src.study1.evi_s1 import compute_evi, make_evi_decision, DECISION_INTERVENE
from src.study1.policies_s1 import compute_rfm_score


def evaluate_study3_policies(
    df: pd.DataFrame,
    tau_true: np.ndarray,
    tau_hat: np.ndarray,
    churn_risk: np.ndarray,
    m_tilde: np.ndarray,
    p_anchor: float,
    margin: float = 0.3,
    cost_ratio: float = 0.02,
    theta_low: float = 0.50,
    theta_lost: float = 0.95,
) -> Dict[str, np.ndarray]:
    """Generate binary contact vectors (shape N,) for all 8 Study 3 policies."""
    n = len(df)
    r = np.asarray(churn_risk, dtype=float)
    m = np.asarray(m_tilde, dtype=float)
    t_hat = np.asarray(tau_hat, dtype=float)
    t_true = np.asarray(tau_true, dtype=float)
    
    # -------------------------------------------------------------
    # 4. Constant EVI (Weibull + EVI gate)
    # -------------------------------------------------------------
    evi_const = compute_evi(churn_risk=r, m_tilde=m, p_resp=p_anchor, margin=margin, cost_ratio=cost_ratio)
    dec_const = make_evi_decision(churn_risk=r, evi=evi_const, theta_low=theta_low, theta_lost=theta_lost)
    c4_const_evi = (dec_const == DECISION_INTERVENE)
    k_star = int(np.sum(c4_const_evi))
    
    # -------------------------------------------------------------
    # 1. RFM top-40%
    # -------------------------------------------------------------
    rfm_scores = compute_rfm_score(df)
    k_rfm_40 = max(1, int(np.round(0.40 * n)))
    top_rfm_idx = np.argsort(-rfm_scores)[:k_rfm_40]
    c1_rfm = np.zeros(n, dtype=bool)
    c1_rfm[top_rfm_idx] = True
    
    # -------------------------------------------------------------
    # 2. Churn top-k* (budget-matched to Constant EVI)
    # -------------------------------------------------------------
    c2_churn_topk = np.zeros(n, dtype=bool)
    if k_star > 0:
        top_risk_idx = np.argsort(-r)[:min(k_star, n)]
        c2_churn_topk[top_risk_idx] = True
        
    # -------------------------------------------------------------
    # 3. Survival-only (no EVI filter)
    # -------------------------------------------------------------
    c3_survival = (r > theta_low) & (r <= theta_lost)
    
    # -------------------------------------------------------------
    # 5. Constant EVI + VIP Guard
    # -------------------------------------------------------------
    # Filter out VIPs (M_tilde >= P90) who have tau_hat < 0
    p90_m = float(np.percentile(m, 90))
    is_vip = (m >= p90_m)
    c5_vip_guard = c4_const_evi.copy()
    c5_vip_guard[is_vip & (t_hat < 0.0)] = False
    
    # -------------------------------------------------------------
    # 6. Uplift-only (tau_hat > 0)
    # -------------------------------------------------------------
    c6_uplift_only = (t_hat > 0.0)
    
    # -------------------------------------------------------------
    # 7. Personalised EVI (margin * M_tilde * tau_hat - cost_ratio > 0)
    # -------------------------------------------------------------
    pers_evi_score = margin * m * t_hat - cost_ratio
    c7_pers_evi = (pers_evi_score > 0.0)
    
    # -------------------------------------------------------------
    # 8. Oracle (margin * M_tilde * tau_true - cost_ratio > 0)
    # -------------------------------------------------------------
    oracle_score = margin * m * t_true - cost_ratio
    c8_oracle = (oracle_score > 0.0)
    
    return {
        "RFM_top40": c1_rfm,
        "Churn_top_k": c2_churn_topk,
        "Survival_only": c3_survival,
        "Constant_EVI": c4_const_evi,
        "VIP_Guard": c5_vip_guard,
        "Uplift_only": c6_uplift_only,
        "Personalised_EVI": c7_pers_evi,
        "Oracle": c8_oracle,
    }


def compute_policy_values_and_regret(
    contacts: Dict[str, np.ndarray],
    tau_true: np.ndarray,
    m_tilde: np.ndarray,
    margin: float = 0.3,
    cost_ratio: float = 0.02,
    aov_market: float = 100.0,
) -> Dict[str, Dict[str, Any]]:
    """Compute realized value V(pi) = sum_{i in pi} [ margin * M_tilde_i * tau_true_i - cost_ratio ]
    and regret = V(Oracle) - V(pi).
    """
    m = np.asarray(m_tilde, dtype=float)
    t_true = np.asarray(tau_true, dtype=float)
    n_total = len(m)
    
    # Individual true value per contact
    val_per_contact_aov = margin * m * t_true - cost_ratio
    
    # Compute Oracle value
    oracle_contacts = contacts["Oracle"]
    v_oracle_aov = float(np.sum(val_per_contact_aov[oracle_contacts]))
    
    results = {}
    for pname, mask in contacts.items():
        k = int(np.sum(mask))
        if k == 0:
            v_aov = 0.0
            sd_exposed = 0
        else:
            v_aov = float(np.sum(val_per_contact_aov[mask]))
            # Sleeping Dog exposure: contacted customers with negative true tau
            sd_exposed = int(np.sum(t_true[mask] < 0.0))
            
        regret_aov = max(0.0, v_oracle_aov - v_aov)
        
        results[pname] = {
            "contact_count": k,
            "contact_rate": float(k / n_total) if n_total > 0 else 0.0,
            "value_aov": v_aov,
            "value_curr": float(v_aov * aov_market),
            "regret_aov": regret_aov,
            "regret_curr": float(regret_aov * aov_market),
            "sd_exposed_count": sd_exposed,
            "sd_exposed_rate": float(sd_exposed / max(1, k)),
        }
        
    return results
