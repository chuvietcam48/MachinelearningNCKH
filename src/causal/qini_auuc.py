"""
src/causal/qini_auuc.py
=======================
Defines standard, mathematically unified Qini and AUUC metrics
as specified in Master Plan Final (Section 5.2).

Formulas:
  Order individuals in descending order of score.
  N_t, N_c: Total treated, control individuals.
  Y_t(k), Y_c(k): Cumulative sum of outcomes for treated/control in top-k (k = phi * N).

  Q(phi)   = Y_t(k) - Y_c(k) * (N_t / N_c)
  ATE_hat  = Q(1) / N_t = (Y_t / N_t) - (Y_c / N_c)
  q        = integral_0^1 [ Q(phi) - phi * Q(1) ] dphi  (Qini score / coefficient)
  q_norm   = q / N_t                                    (Normalized Qini score)
  AUUC     = integral_0^1 [ Q(phi) / N_t ] dphi         (Area Under Cumulative Uplift Curve)

Exact relationship:
  q_norm = AUUC - (ATE_hat / 2)
"""

import numpy as np
import pandas as pd


def compute_qini_curve(
    y: np.ndarray,
    treatment: np.ndarray,
    score: np.ndarray,
    n_points: int = None,
) -> dict:
    """
    Compute Qini and Cumulative Uplift curves and their integrated metrics.

    Parameters
    ----------
    y : np.ndarray (1D binary or continuous outcome)
    treatment : np.ndarray (1D binary 0/1 indicator)
    score : np.ndarray (1D predicted uplift / CATE or targeting priority)
    n_points : int, optional
        If specified, downsamples the curve to n_points for plotting/reporting.
        If None, computes on all individuals.

    Returns
    -------
    dict with keys:
      'qini_curve': np.ndarray of Q(phi)
      'uplift_curve': np.ndarray of Q(phi) / N_t
      'phi': np.ndarray of population fractions [0, 1]
      'ate_hat': float (overall empirical ATE)
      'q_score': float (unnormalized Qini area)
      'q_norm': float (normalized Qini area: q / N_t)
      'auuc': float (Area Under Uplift Curve)
      'n_t': int (number of treated)
      'n_c': int (number of control)
    """
    y = np.asarray(y, dtype=float)
    treatment = np.asarray(treatment, dtype=int)
    score = np.asarray(score, dtype=float)

    n_total = len(y)
    if n_total == 0:
        raise ValueError("Inputs cannot be empty.")

    n_t = np.sum(treatment == 1)
    n_c = np.sum(treatment == 0)

    if n_t == 0 or n_c == 0:
        raise ValueError(f"Both treated (n_t={n_t}) and control (n_c={n_c}) must be > 0.")

    # Sort in descending order of predicted score
    order = np.argsort(-score)
    y_sorted = y[order]
    t_sorted = treatment[order]

    # Cumulative sums
    cum_yt = np.cumsum(y_sorted * t_sorted)
    cum_yc = np.cumsum(y_sorted * (1 - t_sorted))

    # Qini curve: Q(k) = cum_yt - cum_yc * (N_t / N_c)
    scaling_ratio = float(n_t) / float(n_c)
    q_curve = cum_yt - (cum_yc * scaling_ratio)

    # Prepend origin (0, 0)
    q_curve = np.insert(q_curve, 0, 0.0)
    phi = np.linspace(0.0, 1.0, n_total + 1)

    # If downsampling requested for plotting
    if n_points is not None and n_points < len(phi):
        idx = np.linspace(0, len(phi) - 1, n_points, dtype=int)
        phi_eval = phi[idx]
        q_curve_eval = q_curve[idx]
    else:
        phi_eval = phi
        q_curve_eval = q_curve

    # Total cumulative gain at 100% population
    q_final = q_curve_eval[-1]
    ate_hat = q_final / float(n_t)

    # Model AUC and Random AUC
    # Using trapezoidal integration
    auc_model = float(np.trapezoid(q_curve_eval, phi_eval))
    auc_random = 0.5 * q_final  # triangle area = 0.5 * base(1) * height(Q(1))

    q_score = auc_model - auc_random
    q_norm = q_score / float(n_t)
    auuc = float(np.trapezoid(q_curve_eval / float(n_t), phi_eval))

    uplift_curve = q_curve_eval / float(n_t)

    return {
        "qini_curve": q_curve_eval,
        "uplift_curve": uplift_curve,
        "phi": phi_eval,
        "ate_hat": ate_hat,
        "q_score": q_score,
        "q_norm": q_norm,
        "auuc": auuc,
        "n_t": int(n_t),
        "n_c": int(n_c),
    }


def compute_qini_norm(y: np.ndarray, treatment: np.ndarray, score: np.ndarray) -> float:
    """Convenience helper returning only q_norm."""
    res = compute_qini_curve(y, treatment, score)
    return res["q_norm"]
