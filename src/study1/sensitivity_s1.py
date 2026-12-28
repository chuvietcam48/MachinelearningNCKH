"""src/study1/sensitivity_s1.py
========================
Sensitivity analysis modules for Study 1:
1. Analytical (kappa, omega) grid computation.
2. Tornado parameter sweep around reference configuration.
3. Alternative customer value proxy sensitivity (M_tilde_alt).
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import logging
import numpy as np
import pandas as pd
from .evi_s1 import compute_evi_normalized, make_evi_decision, DECISION_INTERVENE

logger = logging.getLogger(__name__)


def compute_analytical_kappa_omega_grid(
    df: pd.DataFrame,
    weibull_risk: np.ndarray,
    aov_market: float,
    kappa_grid: Optional[List[float]] = None,
    omega_grid: Optional[List[float]] = None,
    theta_low: float = 0.5,
    theta_lost: float = 0.95,
) -> pd.DataFrame:
    """Compute normalized expected profit on 2D (kappa, omega) grid.
    
    Formula:
    profit / cost_ratio = sum_{i in INTERVENE} [ kappa * M_tilde_i * (r_i - (1-r_i)*omega) - 1 ]
    where INTERVENE is defined by theta_low < r_i <= theta_lost AND kappa * M_tilde_i * r_i > 1.
    """
    if kappa_grid is None:
        kappa_grid = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0]
    if omega_grid is None:
        omega_grid = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]
        
    m_total = df["monetary_total"].values
    m_tilde = m_total / max(1e-6, aov_market)
    r = weibull_risk
    n_cust = len(df)
    
    records = []
    for kap in kappa_grid:
        # Economic gate at this kappa: kappa * m_tilde * r - 1 > 0
        evi_norm = kap * m_tilde * r - 1.0
        decisions = make_evi_decision(r, evi_norm, theta_low=theta_low, theta_lost=theta_lost)
        intervene_mask = (decisions == DECISION_INTERVENE)
        k_star = int(np.sum(intervene_mask))
        
        for omg in omega_grid:
            if k_star == 0:
                expected_norm_profit = 0.0
                mean_profit_per_contact = 0.0
            else:
                # Per contacted customer: kappa * m_tilde * [ r - (1-r)*omega ] - 1
                gains = kap * m_tilde[intervene_mask] * (r[intervene_mask] - (1.0 - r[intervene_mask]) * omg) - 1.0
                expected_norm_profit = float(np.sum(gains))
                mean_profit_per_contact = float(np.mean(gains))
                
            records.append({
                "kappa": kap,
                "omega": omg,
                "k_star": k_star,
                "contact_rate": float(k_star / n_cust) if n_cust > 0 else 0.0,
                "expected_norm_profit": expected_norm_profit,
                "mean_profit_per_contact": mean_profit_per_contact,
            })
            
    return pd.DataFrame(records)


def compute_tornado_sensitivity(
    df: pd.DataFrame,
    weibull_risk: np.ndarray,
    aov_market: float,
    ref_params: Dict[str, float],
    param_ranges: Dict[str, Tuple[float, float]],
) -> pd.DataFrame:
    """Evaluate one-at-a-time parameter changes (Tornado diagram data) relative to reference config."""
    m_total = df["monetary_total"].values
    m_tilde = m_total / max(1e-6, aov_market)
    r = weibull_risk
    n_cust = len(df)
    
    def eval_profit(p_val, margin_val, cost_ratio_val, t_low_val, t_lost_val, s_val, eff_val):
        kap = (p_val * margin_val) / max(1e-6, cost_ratio_val)
        omg = (s_val * eff_val) / max(1e-6, p_val)
        evi_norm = kap * m_tilde * r - 1.0
        dec = make_evi_decision(r, evi_norm, theta_low=t_low_val, theta_lost=t_lost_val)
        intervene = (dec == DECISION_INTERVENE)
        if not np.any(intervene):
            return 0.0, 0
        gains = kap * m_tilde[intervene] * (r[intervene] - (1.0 - r[intervene]) * omg) - 1.0
        # return profit in currency = (profit/cost_ratio) * cost_ratio * aov
        profit_curr = float(np.sum(gains) * cost_ratio_val * aov_market)
        return profit_curr, int(np.sum(intervene))
        
    # Baseline profit
    base_p = ref_params.get("p_anchor", 0.060882)
    base_m = ref_params.get("margin", 0.3)
    base_c = ref_params.get("cost_ratio", 0.02)
    base_tl = ref_params.get("theta_low", 0.5)
    base_th = ref_params.get("theta_lost", 0.95)
    base_s = ref_params.get("sd_rate", 0.0)
    base_eff = ref_params.get("sd_effect", 0.0)
    
    baseline_profit, baseline_k = eval_profit(base_p, base_m, base_c, base_tl, base_th, base_s, base_eff)
    
    rows = []
    for param_name, (low_val, high_val) in param_ranges.items():
        # Low eval
        p, m, c, tl, th, s, eff = base_p, base_m, base_c, base_tl, base_th, base_s, base_eff
        if param_name == "p_anchor": p = low_val
        elif param_name == "margin": m = low_val
        elif param_name == "cost_ratio": c = low_val
        elif param_name == "theta_low": tl = low_val
        elif param_name == "theta_lost": th = low_val
        elif param_name == "sd_rate": s = low_val
        elif param_name == "sd_effect": eff = low_val
        prof_low, k_low = eval_profit(p, m, c, tl, th, s, eff)
        
        # High eval
        p, m, c, tl, th, s, eff = base_p, base_m, base_c, base_tl, base_th, base_s, base_eff
        if param_name == "p_anchor": p = high_val
        elif param_name == "margin": m = high_val
        elif param_name == "cost_ratio": c = high_val
        elif param_name == "theta_low": tl = high_val
        elif param_name == "theta_lost": th = high_val
        elif param_name == "sd_rate": s = high_val
        elif param_name == "sd_effect": eff = high_val
        prof_high, k_high = eval_profit(p, m, c, tl, th, s, eff)
        
        rows.append({
            "parameter": param_name,
            "low_val": low_val,
            "high_val": high_val,
            "profit_low": prof_low,
            "profit_high": prof_high,
            "delta_low": prof_low - baseline_profit,
            "delta_high": prof_high - baseline_profit,
            "swing": abs(prof_high - prof_low),
            "baseline_profit": baseline_profit,
        })
        
    df_tornado = pd.DataFrame(rows).sort_values("swing", ascending=False).reset_index(drop=True)
    return df_tornado


def compute_tornado_realized_sensitivity(
    m_tilde: np.ndarray,
    actual_event: np.ndarray,
    churn_risk: np.ndarray,
    ref_params: Dict[str, float],
    param_ranges: Dict[str, Tuple[float, float]],
) -> pd.DataFrame:
    """Evaluate one-at-a-time parameter changes (Tornado) on REALIZED out-of-sample profit
    in normalized AOV units (and AOV per 1,000 customers), guaranteeing 100% alignment with Table 5.
    """
    n_cust = len(m_tilde)
    r = np.asarray(churn_risk, dtype=float)
    mt = np.asarray(m_tilde, dtype=float)
    ev = np.asarray(actual_event, dtype=int)

    def eval_realized(p_val: float, margin_val: float, cost_ratio_val: float, t_low_val: float, t_lost_val: float) -> Tuple[float, float, int]:
        evi = p_val * margin_val * mt * r - cost_ratio_val
        dec = make_evi_decision(r, evi, theta_low=t_low_val, theta_lost=t_lost_val)
        intervene = (dec == DECISION_INTERVENE)
        k_cnt = int(np.sum(intervene))
        if k_cnt == 0:
            return 0.0, 0.0, 0
        unit_gain_realized = np.where(ev == 0, p_val * margin_val * mt - cost_ratio_val, -cost_ratio_val)
        realized_aov = float(np.sum(unit_gain_realized[intervene]))
        expected_aov = float(np.sum(evi[intervene]))
        return realized_aov, expected_aov, k_cnt

    base_p = ref_params.get("p_anchor", 0.060882)
    base_m = ref_params.get("margin", 0.30)
    base_c = ref_params.get("cost_ratio", 0.02)
    base_tl = ref_params.get("theta_low", 0.50)
    base_th = ref_params.get("theta_lost", 0.95)

    base_real_aov, base_exp_aov, base_k = eval_realized(base_p, base_m, base_c, base_tl, base_th)
    scale_1k = 1000.0 / n_cust if n_cust > 0 else 0.0

    rows = []
    for param_name, (low_val, high_val) in param_ranges.items():
        # Low eval
        p, m, c, tl, th = base_p, base_m, base_c, base_tl, base_th
        if param_name == "p_anchor": p = low_val
        elif param_name == "margin": m = low_val
        elif param_name == "cost_ratio": c = low_val
        elif param_name == "theta_low": tl = low_val
        elif param_name == "theta_lost": th = low_val
        low_real, low_exp, k_low = eval_realized(p, m, c, tl, th)

        # High eval
        p, m, c, tl, th = base_p, base_m, base_c, base_tl, base_th
        if param_name == "p_anchor": p = high_val
        elif param_name == "margin": m = high_val
        elif param_name == "cost_ratio": c = high_val
        elif param_name == "theta_low": tl = high_val
        elif param_name == "theta_lost": th = high_val
        high_real, high_exp, k_high = eval_realized(p, m, c, tl, th)

        swing_aov = abs(high_real - low_real)
        rows.append({
            "parameter": param_name,
            "low_val": float(low_val),
            "high_val": float(high_val),
            "baseline_k": base_k,
            "k_low": k_low,
            "k_high": k_high,
            "baseline_profit_aov": base_real_aov,
            "profit_low_aov": low_real,
            "profit_high_aov": high_real,
            "delta_low_aov": low_real - base_real_aov,
            "delta_high_aov": high_real - base_real_aov,
            "swing_aov": swing_aov,
            "baseline_profit_per_1k": base_real_aov * scale_1k,
            "profit_low_per_1k": low_real * scale_1k,
            "profit_high_per_1k": high_real * scale_1k,
            "swing_per_1k": swing_aov * scale_1k,
            "baseline_expected_aov": base_exp_aov,
        })

    df_tornado = pd.DataFrame(rows).sort_values("swing_aov", ascending=False).reset_index(drop=True)
    return df_tornado
