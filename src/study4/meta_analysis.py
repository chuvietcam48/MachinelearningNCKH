"""src/study4/meta_analysis.py
============================
Random-effects meta-analysis (DerSimonian-Laird with Hartung-Knapp adjustment)
for pooling Delta C-index and Delta AUC across multiple categories in Study 4.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from scipy import stats


def run_random_effects_meta_analysis(
    effect_sizes: np.ndarray,
    standard_errors: np.ndarray,
    labels: Optional[List[str]] = None,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Perform DerSimonian-Laird random-effects meta-analysis with Hartung-Knapp SE adjustment.
    
    Parameters
    ----------
    effect_sizes : np.ndarray (e.g. Delta C across categories)
    standard_errors : np.ndarray (SE of Delta C)
    labels : Optional list of category names
    alpha : Significance level (default 0.05 for 95% CI)
    
    Returns
    -------
    Dict containing pooled effect, 95% CI, tau_squared (between-study variance),
    I_squared (heterogeneity percentage), Q-statistic, and p-value.
    """
    y = np.asarray(effect_sizes, dtype=float)
    se = np.asarray(standard_errors, dtype=float)
    k = len(y)
    
    if k < 2:
        return {
            "pooled_effect": float(y[0]) if k == 1 else float("nan"),
            "se_pooled": float(se[0]) if k == 1 else float("nan"),
            "ci_lower": float(y[0] - 1.96 * se[0]) if k == 1 else float("nan"),
            "ci_upper": float(y[0] + 1.96 * se[0]) if k == 1 else float("nan"),
            "i_squared": 0.0,
            "tau_squared": 0.0,
            "q_stat": 0.0,
            "p_value": float("nan"),
            "k_studies": k,
        }
        
    # 1. Fixed-effects inverse-variance weights
    w_fixed = 1.0 / np.maximum(1e-8, se ** 2)
    y_fixed_pooled = np.sum(w_fixed * y) / np.sum(w_fixed)
    
    # 2. Cochran's Q statistic
    q_stat = np.sum(w_fixed * (y - y_fixed_pooled) ** 2)
    df_q = k - 1
    p_q = 1.0 - stats.chi2.cdf(q_stat, df=df_q)
    
    # 3. DerSimonian-Laird between-study variance (tau^2)
    c_val = np.sum(w_fixed) - np.sum(w_fixed ** 2) / np.sum(w_fixed)
    tau_squared = max(0.0, (q_stat - df_q) / max(1e-8, c_val))
    
    # 4. Higgins & Thompson I^2 statistic
    i_squared = max(0.0, (q_stat - df_q) / max(1e-8, q_stat)) * 100.0
    
    # 5. Random-effects weights
    w_rand = 1.0 / (se ** 2 + tau_squared)
    y_rand_pooled = np.sum(w_rand * y) / np.sum(w_rand)
    
    # 6. Hartung-Knapp variance adjustment for small k
    q_hk = np.sum(w_rand * (y - y_rand_pooled) ** 2)
    var_hk = (1.0 / ((k - 1) * np.sum(w_rand))) * q_hk
    se_hk = np.sqrt(max(1e-8, var_hk))
    
    # t-distribution critical value with k-1 df
    t_crit = stats.t.ppf(1.0 - alpha / 2, df=k - 1)
    ci_lower = y_rand_pooled - t_crit * se_hk
    ci_upper = y_rand_pooled + t_crit * se_hk
    
    # p-value for test of H0: pooled effect = 0
    t_stat = y_rand_pooled / max(1e-8, se_hk)
    p_value = 2.0 * (1.0 - stats.t.cdf(abs(t_stat), df=k - 1))
    
    return {
        "pooled_effect": float(y_rand_pooled),
        "se_pooled": float(se_hk),
        "ci_lower": float(ci_lower),
        "ci_upper": float(ci_upper),
        "tau_squared": float(tau_squared),
        "i_squared": float(i_squared),
        "q_stat": float(q_stat),
        "p_q_heterogeneity": float(p_q),
        "p_value": float(p_value),
        "k_studies": k,
    }
