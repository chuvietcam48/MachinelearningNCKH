"""
src/study1/evi_s1.py
====================
Economic Value of Intervention (EVI) and Decision Rules for Study 1.
Master Plan Final — Section 6.2.

Mathematical formulas:
  M_tilde_i   = Monetary_i / AOV_market
  cost_ratio  = C_contact / AOV_market
  kappa       = (p * margin) / cost_ratio
  EVI_i       = p * margin * M_tilde_i * churn_risk_i - cost_ratio

Decision Gates:
  LOST      : churn_risk > theta_lost
  INTERVENE : (theta_low < churn_risk <= theta_lost) AND (EVI > 0)
  WAIT      : churn_risk <= theta_low  (or within (theta_low, theta_lost] with EVI <= 0)

Evaluation / Ground-Truth Net Profit:
  If E_i = 0 (actual churner rescued):  +margin * M_tilde_i * Bernoulli(p) - cost_ratio
  If E_i = 1 (organic, awakened SD):    -margin * M_tilde_i * effect - cost_ratio (with prob s)
  If E_i = 1 (organic, non-SD):         -cost_ratio
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, Optional, Union

DECISION_WAIT = "WAIT"
DECISION_INTERVENE = "INTERVENE"
DECISION_LOST = "LOST"


def compute_m_tilde(monetary: np.ndarray, aov_market: float) -> np.ndarray:
    """Compute normalized historical value M_tilde = Monetary / AOV."""
    if aov_market <= 0:
        raise ValueError(f"AOV must be positive, got {aov_market}")
    return np.asarray(monetary, dtype=float) / float(aov_market)


def compute_evi(
    churn_risk: np.ndarray,
    m_tilde: np.ndarray,
    p_resp: Optional[float] = None,
    margin: float = 0.3,
    cost_ratio: float = 0.02,
    p_anchor: Optional[float] = None,
) -> np.ndarray:
    """
    Compute individual Economic Value of Intervention (EVI).
    EVI = p_resp * margin * M_tilde * churn_risk - cost_ratio
    """
    if p_resp is None:
        p_resp = p_anchor if p_anchor is not None else 0.05
    m_tilde = np.asarray(m_tilde, dtype=float)
    risk = np.asarray(churn_risk, dtype=float)
    return float(p_resp) * margin * m_tilde * risk - cost_ratio



def compute_evi_normalized(
    churn_risk: np.ndarray,
    m_tilde: np.ndarray,
    kappa: float,
) -> np.ndarray:
    """Compute normalized EVI (EVI / cost_ratio) = kappa * M_tilde * churn_risk - 1."""
    return kappa * np.asarray(m_tilde, dtype=float) * np.asarray(churn_risk, dtype=float) - 1.0


def make_decision_rules(
    churn_risk: np.ndarray,
    evi: np.ndarray,
    theta_low: float = 0.50,
    theta_lost: float = 0.95,
) -> np.ndarray:

    """
    Assign decisions: 'WAIT', 'INTERVENE', or 'LOST'.
    
    Rules:
      - LOST: risk > theta_lost
      - INTERVENE: (theta_low < risk <= theta_lost) AND (evi > 0)
      - WAIT: otherwise (risk <= theta_low, or in band but evi <= 0)
    """
    risk = np.asarray(churn_risk, dtype=float)
    evi = np.asarray(evi, dtype=float)
    n = len(risk)
    
    decisions = np.full(n, "WAIT", dtype=object)
    
    # Lost segment: unrecoverable high risk
    mask_lost = risk > theta_lost
    decisions[mask_lost] = "LOST"
    
    # Intervene segment: actionable risk and positive expected economic return
    mask_intervene = (risk > theta_low) & (risk <= theta_lost) & (evi > 0)
    decisions[mask_intervene] = "INTERVENE"
    
    return decisions


def compute_expected_net_profit(
    m_tilde: np.ndarray,
    churn_risk: np.ndarray,
    p_resp: float,
    margin: float = 0.3,
    cost_ratio: float = 0.02,
    sd_rate: float = 0.0,
    sd_effect: float = 0.0,
) -> np.ndarray:
    """
    Analytical expected net profit per contacted customer:
      E[net] = p * margin * M_tilde * r - (1 - r) * sd_rate * sd_effect * margin * M_tilde - cost_ratio
    where r = churn_risk.
    """
    m_tilde = np.asarray(m_tilde, dtype=float)
    r = np.asarray(churn_risk, dtype=float)
    
    expected_gain = p_resp * margin * m_tilde * r
    expected_sd_loss = (1.0 - r) * sd_rate * sd_effect * margin * m_tilde
    return expected_gain - expected_sd_loss - cost_ratio


def evaluate_policy_realized_profit(
    m_tilde: np.ndarray,
    e_actual: np.ndarray,
    is_contacted: np.ndarray,
    p_resp: float,
    margin: float = 0.3,
    cost_ratio: float = 0.02,
    sd_rate: float = 0.0,
    sd_effect: float = 0.0,
    rng: np.random.Generator = None,
) -> Tuple[float, int, int]:
    """
    Evaluate realized economic net profit on test set using actual ground-truth E (0=churn, 1=stay).

    Parameters
    ----------
    m_tilde : np.ndarray (M / AOV)
    e_actual : np.ndarray (1 if repurchased naturally, 0 if churned)
    is_contacted : np.ndarray (boolean mask of targeted customers)
    p_resp : float (probability that intervention rescues a churner E=0)
    margin : float
    cost_ratio : float
    sd_rate : float (probability that an organic customer E=1 becomes alienated)
    sd_effect : float (fractional damage to value)
    rng : np.random.Generator

    Returns
    -------
    (total_net_profit, n_contacted, n_rescued)
    """
    if rng is None:
        rng = np.random.default_rng(42)

    m_tilde = np.asarray(m_tilde, dtype=float)
    e_actual = np.asarray(e_actual, dtype=int)
    contacted = np.asarray(is_contacted, dtype=bool)

    n_contacted = int(np.sum(contacted))
    if n_contacted == 0:
        return 0.0, 0, 0

    m_contacted = m_tilde[contacted]
    e_contacted = e_actual[contacted]

    # For churners (E=0): Bernoulli draw with prob p_resp
    is_churner = (e_contacted == 0)
    n_churners_contacted = int(np.sum(is_churner))
    rescued_draw = rng.binomial(1, p_resp, size=n_churners_contacted) if n_churners_contacted > 0 else np.array([])
    gain_churners = np.sum(rescued_draw * margin * m_contacted[is_churner])
    n_rescued = int(np.sum(rescued_draw))

    # For organic stayers (E=1): Bernoulli draw with prob sd_rate
    is_stayer = (e_contacted == 1)
    n_stayers_contacted = int(np.sum(is_stayer))
    sd_draw = rng.binomial(1, sd_rate, size=n_stayers_contacted) if (n_stayers_contacted > 0 and sd_rate > 0) else np.zeros(n_stayers_contacted)
    loss_stayers = np.sum(sd_draw * sd_effect * margin * m_contacted[is_stayer])

    # Contact costs
    total_cost = n_contacted * cost_ratio

    total_net = float(gain_churners - loss_stayers - total_cost)
    return total_net, n_contacted, n_rescued


# Aliases for naming compatibility
make_evi_decision = make_decision_rules

