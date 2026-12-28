"""src/study3/tau_scenarios.py
==========================
Ground-truth heterogeneous treatment effect scenarios for Study 3:
- S1: Constant treatment effect tau_bar.
- S2: Risk-proportional treatment effect (matches constant EVI premise: tau_i ~ p * risk_i).
- S3: Bell-shaped treatment effect on risk percentiles (highest lift at moderate risk).
- S4: Risk-proportional with VIP Sleeping Dog hazards (tau_i < 0 on top 10% monetary customers).
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd


def generate_tau_ground_truth(
    df: pd.DataFrame,
    churn_risk: np.ndarray,
    m_tilde: np.ndarray,
    scenario: str,
    tau_bar: float,
    vip_sd_share: float = 0.50,
    sd_effect: float = 0.20,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Generate ground-truth individual treatment effects tau_i for each customer.
    
    Parameters
    ----------
    df : pd.DataFrame
    churn_risk : np.ndarray
        Predicted or baseline churn risk S(W|x) in [0, 1].
    m_tilde : np.ndarray
        Normalized customer monetary value M / AOV.
    scenario : str
        'S1' (constant), 'S2' (risk_proportional), 'S3' (bell_shaped), 'S4' (vip_sleeping_dog).
    tau_bar : float
        Mean target treatment effect (e.g. p_conv, sqrt(p_conv*p_visit), p_visit).
    vip_sd_share : float
        Fraction of top 10% spenders that become Sleeping Dogs in S4.
    sd_effect : float
        Fractional damage to organic repeat probability r0 in S4.
    rng : Optional[np.random.Generator]
    
    Returns
    -------
    (tau_array, meta_dict)
    """
    if rng is None:
        rng = np.random.default_rng(42)
        
    n = len(churn_risk)
    r = np.clip(np.asarray(churn_risk, dtype=float), 0.0, 1.0)
    r0 = 1.0 - r  # Organic probability of repeat purchase
    scen = scenario.upper()
    
    meta = {
        "scenario": scen,
        "tau_bar": float(tau_bar),
        "vip_sd_share": float(vip_sd_share),
        "sd_effect": float(sd_effect),
    }
    
    if scen == "S1":
        # Constant treatment effect
        tau = np.full(n, tau_bar, dtype=float)
        
    elif scen == "S2":
        # Risk-proportional: lift proportional to churn risk
        mean_r = float(np.mean(r)) if np.mean(r) > 1e-6 else 1.0
        tau = tau_bar * (r / mean_r)
        
    elif scen == "S3":
        # Bell-shaped on risk percentiles u in [0, 1]
        # Moderate churn risk customers respond strongest
        ranks = pd.Series(r).rank(pct=True).values
        # Gaussian bell centered at 0.5 with width 0.2
        bell = np.exp(-0.5 * ((ranks - 0.5) / 0.20) ** 2)
        mean_bell = float(np.mean(bell)) if np.mean(bell) > 1e-6 else 1.0
        tau = tau_bar * (bell / mean_bell)
        
    elif scen == "S4":
        # S2 base + VIP Sleeping Dog hazard on top 10% M_tilde
        mean_r = float(np.mean(r)) if np.mean(r) > 1e-6 else 1.0
        tau = tau_bar * (r / mean_r)
        
        # Identify VIPs (top 10% M_tilde)
        p90_m = float(np.percentile(m_tilde, 90))
        vip_indices = np.where(m_tilde >= p90_m)[0]
        
        if len(vip_indices) > 0:
            n_sd = max(1, int(np.round(vip_sd_share * len(vip_indices))))
            chosen_sd = rng.choice(vip_indices, size=min(n_sd, len(vip_indices)), replace=False)
            # Tag selected VIPs as Sleeping Dogs: negative treatment effect
            tau[chosen_sd] = -sd_effect * r0[chosen_sd]
            meta["n_vip_total"] = len(vip_indices)
            meta["n_sleeping_dogs"] = len(chosen_sd)
            meta["sd_fraction_overall"] = float(len(chosen_sd) / n)
            
    else:
        raise ValueError(f"Unknown scenario: {scenario}. Must be S1, S2, S3, or S4.")
        
    meta["mean_tau_actual"] = float(np.mean(tau))
    meta["min_tau"] = float(np.min(tau))
    meta["max_tau"] = float(np.max(tau))
    meta["pct_negative_tau"] = float(np.mean(tau < 0.0))
    
    return tau, meta
