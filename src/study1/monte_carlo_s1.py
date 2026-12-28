"""src/study1/monte_carlo_s1.py
==========================
Monte Carlo simulation using Common Random Numbers (CRN) for Study 1.
Simulates 1,000 rounds per market and evaluates all 9 policies.
Calculates net profit, ROI, profit/1k customers, contact rate, cost per retained customer,
and P(A6 > B*) probability.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import logging
import numpy as np
import pandas as pd
from .policies_s1 import evaluate_policies

logger = logging.getLogger(__name__)


def run_crn_monte_carlo(
    df_test: pd.DataFrame,
    weibull_risk: np.ndarray,
    xgboost_risk: np.ndarray,
    aov_market: float,
    p_anchor_mean: float,
    p_anchor_se: float,
    margin: float = 0.3,
    cost_ratio_mean: float = 0.02,
    sd_scenario: str = "none",  # "none", "loose", "strict"
    sd_rate: float = 0.0,
    sd_effect: float = 0.0,
    theta_low: float = 0.5,
    theta_lost: float = 0.95,
    n_rounds: int = 1000,
    seed: int = 42,
    logistic_risk: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Run 1,000 Monte Carlo rounds with Common Random Numbers across all policies (including C1, C2)."""
    rng = np.random.default_rng(seed)
    n_cust = len(df_test)
    if n_cust == 0:
        return {}
        
    m_total = df_test["monetary_total"].values
    m_tilde = m_total / max(1e-6, aov_market)
    events = df_test["event"].values  # 1 = purchased in window, 0 = churned
    
    # 1. Deterministic policy decisions at reference parameters
    policy_contacts = evaluate_policies(
        df=df_test,
        weibull_risk=weibull_risk,
        xgboost_risk=xgboost_risk,
        aov_market=aov_market,
        p_anchor=p_anchor_mean,
        margin=margin,
        cost_ratio=cost_ratio_mean,
        theta_low=theta_low,
        theta_lost=theta_lost,
        rng=rng,
        logistic_risk=logistic_risk,
    )
    
    # Pre-allocate arrays for round results: shape (n_rounds, n_policies)
    policy_names = list(policy_contacts.keys())
    round_profits_aov = {p: np.zeros(n_rounds) for p in policy_names}
    round_retained = {p: np.zeros(n_rounds) for p in policy_names}
    round_costs_curr = {p: np.zeros(n_rounds) for p in policy_names}
    
    # 2. Monte Carlo loop with Common Random Numbers
    for r in range(n_rounds):
        # Sample parameters for this round
        p_r = max(0.0, rng.normal(p_anchor_mean, max(1e-5, p_anchor_se)))
        c_r = max(1e-5, rng.normal(cost_ratio_mean, 0.1 * cost_ratio_mean))
        
        # Sample Sleeping Dog params based on scenario
        if sd_scenario == "none" or sd_rate <= 0:
            s_r = 0.0
            eff_r = 0.0
        elif sd_scenario == "loose":
            s_r = max(0.0, min(1.0, rng.uniform(0.5 * sd_rate, 1.5 * sd_rate)))
            eff_r = max(0.0, rng.uniform(0.5 * sd_effect, 1.5 * sd_effect))
        else:
            s_r = max(0.0, min(1.0, rng.normal(sd_rate, 0.2 * sd_rate)))
            eff_r = max(0.0, rng.normal(sd_effect, 0.2 * sd_effect))
            
        # Common random draws per customer
        u_resp = rng.uniform(0.0, 1.0, size=n_cust)
        u_sd = rng.uniform(0.0, 1.0, size=n_cust)
        
        # Customer outcomes if contacted
        # If event == 0 (churned): responds if u_resp < p_r -> gain = margin * m_tilde
        is_retained = (events == 0) & (u_resp < p_r)
        gain_retained = np.where(is_retained, margin * m_tilde, 0.0)
        
        # If event == 1 (would purchase anyway): alienated if u_sd < s_r -> loss = margin * m_tilde * eff_r
        is_alienated = (events == 1) & (u_sd < s_r)
        loss_sd = np.where(is_alienated, margin * m_tilde * eff_r, 0.0)
        
        # Net outcome per customer if contacted (in AOV units)
        net_cust = gain_retained - loss_sd - c_r
        
        # Evaluate each policy
        for pname, contact_mask in policy_contacts.items():
            if not np.any(contact_mask):
                round_profits_aov[pname][r] = 0.0
                round_retained[pname][r] = 0
                round_costs_curr[pname][r] = 0.0
            else:
                round_profits_aov[pname][r] = float(np.sum(net_cust[contact_mask]))
                round_retained[pname][r] = int(np.sum(is_retained[contact_mask]))
                round_costs_curr[pname][r] = float(np.sum(contact_mask) * c_r * aov_market)
                
    # 3. Summary statistics per policy
    policy_summaries = {}
    for pname in policy_names:
        prof_arr = round_profits_aov[pname]
        ret_arr = round_retained[pname]
        cost_arr = round_costs_curr[pname]
        k_count = int(np.sum(policy_contacts[pname]))
        
        mean_prof = float(np.mean(prof_arr))
        p5_prof = float(np.percentile(prof_arr, 5))
        p95_prof = float(np.percentile(prof_arr, 95))
        
        total_costs = np.maximum(1e-5, cost_arr)
        roi_arr = np.where(cost_arr > 0, (prof_arr * aov_market) / total_costs, 0.0)
        
        cost_per_ret_arr = np.divide(cost_arr, ret_arr, out=np.zeros_like(cost_arr), where=ret_arr > 0)

        
        policy_summaries[pname] = {
            "contact_count": k_count,
            "contact_rate": float(k_count / n_cust),
            "net_profit_aov_mean": mean_prof,
            "net_profit_aov_p5": p5_prof,
            "net_profit_aov_p95": p95_prof,
            "net_profit_curr_mean": float(mean_prof * aov_market),
            "profit_per_1k_mean": float((mean_prof / n_cust) * 1000.0),
            "roi_mean": float(np.mean(roi_arr)),
            "cost_per_retained_mean": float(np.mean(cost_per_ret_arr[cost_per_ret_arr > 0])) if np.any(cost_per_ret_arr > 0) else 0.0,
        }
        
    # 4. Primary Contrasts: Δ = profit(A6) - profit(best budget-matched policy among B3, B4, B5)
    prof_a6 = round_profits_aov["A6"]
    # Find best budget-matched policy on mean
    b_candidates = ["B3", "B4", "B5"]
    b_means = {b: policy_summaries[b]["net_profit_aov_mean"] for b in b_candidates}
    best_b = max(b_means, key=b_means.get)
    prof_best_b = round_profits_aov[best_b]
    
    delta_arr = prof_a6 - prof_best_b
    delta_mean = float(np.mean(delta_arr))
    delta_p5 = float(np.percentile(delta_arr, 5))
    delta_p95 = float(np.percentile(delta_arr, 95))
    p_a6_better_best_b = float(np.mean(delta_arr > 0))
    
    # Also contrast vs A3 (RFM top 40%) and A4 (Churn top threshold)
    p_a6_better_a3 = float(np.mean(prof_a6 > round_profits_aov["A3"]))
    p_a6_better_a4 = float(np.mean(prof_a6 > round_profits_aov["A4"]))
    
    contrasts = {
        "best_budget_matched_policy": best_b,
        "delta_profit_aov_mean": delta_mean,
        "delta_profit_aov_p5": delta_p5,
        "delta_profit_aov_p95": delta_p95,
        "p_a6_better_best_b": p_a6_better_best_b,
        "p_a6_better_a3": p_a6_better_a3,
        "p_a6_better_a4": p_a6_better_a4,
    }
    
    return {
        "policy_summaries": policy_summaries,
        "contrasts": contrasts,
        "sd_scenario": sd_scenario,
        "n_rounds": n_rounds,
        "n_customers": n_cust,
        "aov_market": aov_market,
    }


def run_crn_monte_carlo_from_masks(
    m_tilde: np.ndarray,
    events: np.ndarray,
    policy_masks: Dict[str, np.ndarray],
    aov_market: float,
    p_anchor_mean: float,
    p_anchor_se: float,
    margin: float = 0.30,
    cost_ratio_mean: float = 0.02,
    sd_scenario: str = "study2_strict",
    sd_rate: float = 0.0,
    sd_effect: float = 0.0,
    n_rounds: int = 1000,
    seed: int = 42,
    primary_policy: str = "A6_Pure",
) -> Dict[str, Any]:
    """Run CRN Monte Carlo uncertainty propagation directly from precomputed policy contact masks.

    Propagates:
      - p_r ~ max(0, Normal(p_anchor_mean, p_anchor_se))
      - c_r ~ max(1e-5, Normal(cost_ratio_mean, 0.1 * cost_ratio_mean))
      - Sleeping Dog incidence s_r and penalty eff_r
    Reports P5-P95 percentile intervals, ROI, cost per retained customer,
    simulated Sleeping Dogs contacted, and P(primary > baseline) (no simulated p-values per A4).
    """
    rng = np.random.default_rng(seed)
    n_cust = len(m_tilde)
    if n_cust == 0:
        return {}

    mt = np.asarray(m_tilde, dtype=float)
    ev = np.asarray(events, dtype=int)
    pnames = list(policy_masks.keys())

    round_profits_aov = {p: np.zeros(n_rounds) for p in pnames}
    round_profits_1k = {p: np.zeros(n_rounds) for p in pnames}
    round_retained = {p: np.zeros(n_rounds) for p in pnames}
    round_sd_contacted = {p: np.zeros(n_rounds) for p in pnames}
    round_costs_aov = {p: np.zeros(n_rounds) for p in pnames}

    for r in range(n_rounds):
        p_r = max(0.0, float(rng.normal(p_anchor_mean, max(1e-6, p_anchor_se))))
        c_r = max(1e-5, float(rng.normal(cost_ratio_mean, 0.10 * cost_ratio_mean)))

        if sd_scenario in ("none", "study2_strict") or sd_rate <= 0.0:
            s_r = 0.0
            eff_r = 0.0
        elif sd_scenario == "study2_loose":
            s_r = max(0.0, min(1.0, float(rng.uniform(0.5 * sd_rate, 1.5 * sd_rate))))
            eff_r = max(0.0, float(rng.uniform(0.5 * sd_effect, 1.5 * sd_effect)))
        else:
            s_r = max(0.0, min(1.0, float(rng.normal(sd_rate, 0.20 * sd_rate))))
            eff_r = max(0.0, float(rng.normal(sd_effect, 0.20 * sd_effect)))

        u_resp = rng.uniform(0.0, 1.0, size=n_cust)
        u_sd = rng.uniform(0.0, 1.0, size=n_cust)

        is_retained = (ev == 0) & (u_resp < p_r)
        is_alienated = (ev == 1) & (u_sd < s_r)

        gain_retained = np.where(is_retained, margin * mt, 0.0)
        loss_sd = np.where(is_alienated, margin * mt * eff_r, 0.0)
        net_cust = gain_retained - loss_sd - c_r

        for pname, mask in policy_masks.items():
            cm = np.asarray(mask, dtype=bool)
            if not np.any(cm):
                continue
            prof = float(np.sum(net_cust[cm]))
            round_profits_aov[pname][r] = prof
            round_profits_1k[pname][r] = (prof / n_cust) * 1000.0
            round_retained[pname][r] = float(np.sum(is_retained[cm]))
            round_sd_contacted[pname][r] = float(np.sum(is_alienated[cm]))
            round_costs_aov[pname][r] = float(np.sum(cm)) * c_r

    policy_summaries: Dict[str, Any] = {}
    for pname in pnames:
        k_cnt = int(np.sum(policy_masks[pname]))
        prof_arr = round_profits_aov[pname]
        p1k_arr = round_profits_1k[pname]
        ret_arr = round_retained[pname]
        sd_arr = round_sd_contacted[pname]
        cost_arr = round_costs_aov[pname]

        roi_arr = np.where(cost_arr > 0, prof_arr / np.maximum(1e-9, cost_arr), 0.0)
        cpr_valid = cost_arr[ret_arr > 0] / ret_arr[ret_arr > 0] if np.any(ret_arr > 0) else np.array([0.0])

        policy_summaries[pname] = {
            "contact_count": k_cnt,
            "contact_rate": float(k_cnt / n_cust),
            "net_profit_aov_mean": float(np.mean(prof_arr)),
            "net_profit_aov_p5": float(np.percentile(prof_arr, 5)),
            "net_profit_aov_p95": float(np.percentile(prof_arr, 95)),
            "profit_per_1k_mean": float(np.mean(p1k_arr)),
            "profit_per_1k_p5": float(np.percentile(p1k_arr, 5)),
            "profit_per_1k_p95": float(np.percentile(p1k_arr, 95)),
            "roi_mean": float(np.mean(roi_arr)),
            "roi_p5": float(np.percentile(roi_arr, 5)),
            "roi_p95": float(np.percentile(roi_arr, 95)),
            "retained_mean": float(np.mean(ret_arr)),
            "cost_per_retained_mean": float(np.mean(cpr_valid)),
            "sleeping_dogs_contacted_mean": float(np.mean(sd_arr)),
            "sleeping_dogs_contacted_p5": float(np.percentile(sd_arr, 5)),
            "sleeping_dogs_contacted_p95": float(np.percentile(sd_arr, 95)),
            "sleeping_dogs_rate_among_contacts": float(np.mean(sd_arr) / k_cnt) if k_cnt > 0 else 0.0,
        }

    contrasts: Dict[str, Any] = {}
    if primary_policy in round_profits_1k:
        p1k_prim = round_profits_1k[primary_policy]
        b_cands = [b for b in ["B2", "B3", "B4", "B5"] if b in policy_summaries]
        if b_cands:
            best_b = max(b_cands, key=lambda b: policy_summaries[b]["profit_per_1k_mean"])
            diff_b = p1k_prim - round_profits_1k[best_b]
            contrasts["best_budget_matched_policy"] = best_b
            contrasts["primary_vs_best_B"] = {
                "delta_per_1k_mean": float(np.mean(diff_b)),
                "delta_per_1k_p5": float(np.percentile(diff_b, 5)),
                "delta_per_1k_p95": float(np.percentile(diff_b, 95)),
                "p_primary_better": float(np.mean(diff_b > 0)),
            }
        for other in ["A6_Band", "C1_Pure", "C3_Pure", "C4", "A3", "A4", "A5"]:
            if other in round_profits_1k:
                diff = p1k_prim - round_profits_1k[other]
                contrasts[f"primary_vs_{other}"] = {
                    "delta_per_1k_mean": float(np.mean(diff)),
                    "delta_per_1k_p5": float(np.percentile(diff, 5)),
                    "delta_per_1k_p95": float(np.percentile(diff, 95)),
                    "p_primary_better": float(np.mean(diff > 0)),
                }

    return {
        "sd_scenario": sd_scenario,
        "sd_rate_param": float(sd_rate),
        "sd_effect_param": float(sd_effect),
        "p_anchor_mean": float(p_anchor_mean),
        "p_anchor_se": float(p_anchor_se),
        "cost_ratio_mean": float(cost_ratio_mean),
        "n_rounds": int(n_rounds),
        "n_customers": int(n_cust),
        "aov_market": float(aov_market),
        "policy_summaries": policy_summaries,
        "contrasts": contrasts,
    }
