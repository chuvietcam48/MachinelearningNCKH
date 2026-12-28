"""src/study3/rct_simulator.py
===========================
RCT Simulation and Causal Learner evaluation for Study 3.
Implements non-replacement sampling from empirical train folds, treatment assignment,
binary outcome generation under counterfactuals, causal learner fitting, and test-set prediction.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import logging
import numpy as np
import pandas as pd
from src.causal.learners import SLearner, TLearner, XLearner, DRLearner

logger = logging.getLogger(__name__)


def simulate_rct_and_fit_learner(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    tau_train: np.ndarray,
    feature_cols: List[str],
    r0_train: np.ndarray,
    sample_size: int,
    learner_type: str = "t_learner",
    seed: int = 42,
) -> np.ndarray:
    """Simulate a randomized controlled trial of size `sample_size` from df_train,
    fit causal learner, and predict out-of-sample treatment effects tau_hat on df_test.
    """
    rng = np.random.default_rng(seed)
    n_available = len(df_train)
    actual_n = min(sample_size, n_available)
    
    # 1. Sample actual_n rows without replacement
    chosen_idx = rng.choice(n_available, size=actual_n, replace=False)
    
    X_sample = df_train.iloc[chosen_idx][feature_cols].copy()
    r0_sample = r0_train[chosen_idx]
    tau_sample = tau_train[chosen_idx]
    
    # 2. Randomized treatment assignment w ~ Bernoulli(0.5)
    w_sample = rng.binomial(1, 0.5, size=actual_n)
    
    # 3. Counterfactual outcome y ~ Bernoulli(clip(r0 + w * tau, 0, 1))
    p_success = np.clip(r0_sample + w_sample * tau_sample, 0.0, 1.0)
    y_sample = rng.binomial(1, p_success, size=actual_n)
    
    # 4. Fit causal learner
    from src.causal.learners import instantiate_learner
    
    try:
        model = instantiate_learner(learner_type)
        model.fit(X=X_sample.values, y=y_sample, T=w_sample)
        X_test = df_test[feature_cols].values
        tau_hat = model.predict(X_test)
    except Exception as e:

        logger.warning(f"Learner {learner_type} fit failed ({e}). Falling back to mean treatment difference.")
        mean_t = np.mean(y_sample[w_sample == 1]) if np.any(w_sample == 1) else 0.0
        mean_c = np.mean(y_sample[w_sample == 0]) if np.any(w_sample == 0) else 0.0
        tau_hat = np.full(len(df_test), mean_t - mean_c)
        
    return tau_hat
