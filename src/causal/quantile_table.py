"""
src/causal/quantile_table.py
============================
Computes quantile-based uplift evaluations, Sleeping Dog detection metrics,
and Best Linear Projection (BLP) calibration regressions.
Master Plan Final — Section 5.3 & 5.4.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm


def compute_quantile_table(
    y: np.ndarray,
    treatment: np.ndarray,
    tau_hat: np.ndarray,
    n_quantiles: int = 5,
) -> pd.DataFrame:
    """
    Partition individuals into n_quantiles based on predicted CATE (tau_hat).
    Compute empirical ATE, standard errors, and 95% CIs per bin.

    Parameters
    ----------
    y : np.ndarray (outcome)
    treatment : np.ndarray (binary treatment indicator)
    tau_hat : np.ndarray (predicted uplift)
    n_quantiles : int (default: 5 for quintiles, 10 for deciles)

    Returns
    -------
    pd.DataFrame
        Table with columns:
        [quantile, n_total, n_treated, n_control, mean_y_treated, mean_y_control,
         ate, se, ci_lower, ci_upper, p_value, is_negative_significant]
    """
    y = np.asarray(y, dtype=float)
    t = np.asarray(treatment, dtype=int)
    tau = np.asarray(tau_hat, dtype=float)

    # Assign quantiles based on descending tau_hat (Q1 = highest predicted uplift)
    # Using pandas qcut with rank method to handle duplicate tau values
    ranks = pd.Series(tau).rank(method="first", ascending=False)
    bins = pd.qcut(ranks, q=n_quantiles, labels=[f"Q{i+1}" for i in range(n_quantiles)])

    rows = []
    for q_label in [f"Q{i+1}" for i in range(n_quantiles)]:
        mask = (bins == q_label).values
        y_q = y[mask]
        t_q = t[mask]

        n_tot = len(y_q)
        n_t = np.sum(t_q == 1)
        n_c = np.sum(t_q == 0)

        if n_t == 0 or n_c == 0:
            ate = 0.0
            se = 0.0
            ci_l, ci_u = 0.0, 0.0
            p_val = 1.0
            mean_yt, mean_yc = 0.0, 0.0
        else:
            yt = y_q[t_q == 1]
            yc = y_q[t_q == 0]
            mean_yt = float(np.mean(yt))
            mean_yc = float(np.mean(yc))
            ate = mean_yt - mean_yc

            var_t = float(np.var(yt, ddof=1)) if n_t > 1 else 0.0
            var_c = float(np.var(yc, ddof=1)) if n_c > 1 else 0.0
            se = float(np.sqrt(var_t / n_t + var_c / n_c))

            ci_l = ate - 1.96 * se
            ci_u = ate + 1.96 * se

            # Two-sided z-test
            z = ate / se if se > 0 else 0.0
            from scipy.stats import norm
            p_val = float(2 * (1 - norm.cdf(abs(z))))

        is_neg_sig = bool(ate < 0 and ci_u < 0)

        rows.append({
            "quantile": q_label,
            "n_total": int(n_tot),
            "n_treated": int(n_t),
            "n_control": int(n_c),
            "mean_y_treated": float(mean_yt),
            "mean_y_control": float(mean_yc),
            "ate": float(ate),
            "se": float(se),
            "ci_lower": float(ci_l),
            "ci_upper": float(ci_u),
            "p_value": float(p_val),
            "is_negative_significant": is_neg_sig,
        })

    return pd.DataFrame(rows)


def compute_sleeping_dog_metrics(
    y: np.ndarray,
    treatment: np.ndarray,
    tau_hat: np.ndarray,
    n_quantiles: int = 5,
) -> dict:
    """
    Extract strict and loose Sleeping Dog rates and relative effect sizes.

    Parameters
    ----------
    y : np.ndarray
    treatment : np.ndarray
    tau_hat : np.ndarray

    Returns
    -------
    dict:
      'sd_rate_strict': fraction in quantiles with statistically significant negative ATE
      'sd_rate_loose': fraction of individuals with tau_hat < 0
      'sd_effect_relative': |mean ATE in negative bins| / baseline control mean
      'q_table': pd.DataFrame
    """
    q_table = compute_quantile_table(y, treatment, tau_hat, n_quantiles=n_quantiles)
    
    # Strict rate: proportion of population in bins that have statistically significant negative lift
    neg_sig_bins = q_table[q_table["is_negative_significant"]]
    total_n = len(y)
    sd_rate_strict = float(neg_sig_bins["n_total"].sum() / total_n) if total_n > 0 else 0.0

    # Loose rate: fraction with predicted tau_hat < 0
    sd_rate_loose = float(np.mean(tau_hat < 0))

    # Relative effect: |mean ATE of negative bins| / baseline control mean
    neg_bins = q_table[q_table["ate"] < 0]
    if len(neg_bins) > 0:
        mean_neg_ate = abs(float(neg_bins["ate"].mean()))
        mean_control_base = float(neg_bins["mean_y_control"].mean())
        sd_effect_rel = float(mean_neg_ate / mean_control_base) if mean_control_base > 0 else 0.0
    else:
        sd_effect_rel = 0.0

    return {
        "sd_rate_strict": sd_rate_strict,
        "sd_rate_loose": sd_rate_loose,
        "sd_effect_relative": sd_effect_rel,
        "q_table": q_table,
    }


def compute_blp_regression(
    y: np.ndarray,
    treatment: np.ndarray,
    tau_hat: np.ndarray,
) -> dict:
    """
    Best Linear Projection (BLP) calibration test (Chernozhukov et al.):
      y = alpha + beta_1 * T + beta_2 * T * (tau_hat - mean(tau_hat)) + beta_3 * (tau_hat - mean(tau_hat)) + eps
    Uses OLS with HC1 heteroskedasticity-robust standard errors.

    If the uplift model is well-calibrated, beta_2 ≈ 1.0.
    """
    y = np.asarray(y, dtype=float)
    t = np.asarray(treatment, dtype=float)
    tau = np.asarray(tau_hat, dtype=float)

    tau_demeaned = tau - np.mean(tau)
    t_inter_tau = t * tau_demeaned

    X = pd.DataFrame({
        "const": 1.0,
        "treatment": t,
        "t_inter_tau": t_inter_tau,
        "tau_demeaned": tau_demeaned,
    })

    model = sm.OLS(y, X).fit(cov_type="HC1")

    return {
        "beta_1_ate": float(model.params["treatment"]),
        "beta_1_se": float(model.bse["treatment"]),
        "beta_1_pval": float(model.pvalues["treatment"]),
        "beta_2_calibration": float(model.params["t_inter_tau"]),
        "beta_2_se": float(model.bse["t_inter_tau"]),
        "beta_2_pval": float(model.pvalues["t_inter_tau"]),
        "r2": float(model.rsquared),
        "n_obs": int(model.nobs),
    }
