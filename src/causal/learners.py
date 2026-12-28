"""
src/causal/learners.py
======================
Implements Causal Uplift / CATE Estimators with LightGBM base learners:
  1. SLearner (Single Learner)
  2. TLearner (Two Learners)
  3. XLearner (Künzel et al., PNAS 2019)
  4. DRLearner (Doubly Robust Learner)
  5. CausalForest (Random Forest / LightGBM ensemble for treatment effects)

Master Plan Final — Section 5.1
"""

import logging
import numpy as np
import pandas as pd
import yaml
import os
from typing import Dict, Any, Tuple
from lightgbm import LGBMRegressor, LGBMClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.base import BaseEstimator, clone

logger = logging.getLogger(__name__)


def load_study2_config(config_path: str = "config/study2.yaml") -> Dict[str, Any]:
    """Load fixed hyperparameters for Study 2."""
    if not os.path.exists(config_path):
        return {
            "seed": 42,
            "n_splits": 5,
            "lightgbm": {
                "n_estimators": 100,
                "max_depth": 5,
                "learning_rate": 0.05,
                "num_leaves": 31,
                "min_child_samples": 20,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "random_state": 42,
                "n_jobs": -1,
                "verbose": -1,
            }
        }
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_base_regressor(cfg: Dict[str, Any] = None) -> LGBMRegressor:
    """Build standardized LightGBM regressor with fixed hyperparameters."""
    if cfg is None:
        cfg = load_study2_config()
    lgb_params = cfg.get("lightgbm", {}).copy()
    return LGBMRegressor(**lgb_params)


def build_base_classifier(cfg: Dict[str, Any] = None) -> LGBMClassifier:
    """Build standardized LightGBM classifier with fixed hyperparameters."""
    if cfg is None:
        cfg = load_study2_config()
    lgb_params = cfg.get("lightgbm", {}).copy()
    return LGBMClassifier(**lgb_params)


class SLearnerNative(BaseEstimator):
    """Single Learner for CATE estimation."""
    def __init__(self, base_model=None):
        self.base_model = base_model if base_model is not None else build_base_regressor()

    def fit(self, X: np.ndarray, y: np.ndarray, T: np.ndarray):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        T = np.asarray(T, dtype=float).reshape(-1, 1)
        XT = np.hstack([X, T])
        self.model_ = clone(self.base_model)
        self.model_.fit(XT, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        N = len(X)
        X_t1 = np.hstack([X, np.ones((N, 1))])
        X_t0 = np.hstack([X, np.zeros((N, 1))])
        y1_pred = self.model_.predict(X_t1)
        y0_pred = self.model_.predict(X_t0)
        return y1_pred - y0_pred

    def effect(self, X: np.ndarray) -> np.ndarray:
        return self.predict(X)


class TLearnerNative(BaseEstimator):
    """Two Learners for CATE estimation."""
    def __init__(self, base_model_0=None, base_model_1=None):
        self.base_model_0 = base_model_0 if base_model_0 is not None else build_base_regressor()
        self.base_model_1 = base_model_1 if base_model_1 is not None else build_base_regressor()

    def fit(self, X: np.ndarray, y: np.ndarray, T: np.ndarray):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        T = np.asarray(T, dtype=int)

        self.model_0_ = clone(self.base_model_0)
        self.model_1_ = clone(self.base_model_1)

        self.model_0_.fit(X[T == 0], y[T == 0])
        self.model_1_.fit(X[T == 1], y[T == 1])
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        return self.model_1_.predict(X) - self.model_0_.predict(X)

    def effect(self, X: np.ndarray) -> np.ndarray:
        return self.predict(X)


class XLearnerNative(BaseEstimator):
    """X-Learner for CATE estimation (Künzel et al., 2019)."""
    def __init__(self, base_model=None, propensity: float = None):
        self.base_model = base_model if base_model is not None else build_base_regressor()
        self.propensity = propensity

    def fit(self, X: np.ndarray, y: np.ndarray, T: np.ndarray):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        T = np.asarray(T, dtype=int)

        # Stage 1: Response functions
        self.m0_ = clone(self.base_model).fit(X[T == 0], y[T == 0])
        self.m1_ = clone(self.base_model).fit(X[T == 1], y[T == 1])

        # Stage 2: Imputed effects
        D1 = y[T == 1] - self.m0_.predict(X[T == 1])
        D0 = self.m1_.predict(X[T == 0]) - y[T == 0]

        self.tau1_ = clone(self.base_model).fit(X[T == 1], D1)
        self.tau0_ = clone(self.base_model).fit(X[T == 0], D0)

        # Propensity score
        if self.propensity is not None:
            self.e_ = self.propensity
        else:
            self.e_ = float(np.mean(T))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        tau0_pred = self.tau0_.predict(X)
        tau1_pred = self.tau1_.predict(X)
        e = self.e_
        return e * tau0_pred + (1.0 - e) * tau1_pred

    def effect(self, X: np.ndarray) -> np.ndarray:
        return self.predict(X)


class DRLearnerNative(BaseEstimator):
    """Doubly Robust (DR) Learner for CATE estimation."""
    def __init__(self, base_model=None, propensity: float = None):
        self.base_model = base_model if base_model is not None else build_base_regressor()
        self.propensity = propensity

    def fit(self, X: np.ndarray, y: np.ndarray, T: np.ndarray):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        T = np.asarray(T, dtype=int)

        # 1. First stage models
        self.m0_ = clone(self.base_model).fit(X[T == 0], y[T == 0])
        self.m1_ = clone(self.base_model).fit(X[T == 1], y[T == 1])

        mu0_hat = self.m0_.predict(X)
        mu1_hat = self.m1_.predict(X)

        e_hat = self.propensity if self.propensity is not None else float(np.mean(T))
        e_hat = np.clip(e_hat, 0.01, 0.99)

        # 2. Pseudo-outcomes (Doubly Robust score)
        gamma = (
            mu1_hat - mu0_hat
            + (T * (y - mu1_hat)) / e_hat
            - ((1 - T) * (y - mu0_hat)) / (1.0 - e_hat)
        )

        # 3. Final model on pseudo-outcomes
        self.final_model_ = clone(self.base_model).fit(X, gamma)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        return self.final_model_.predict(X)

    def effect(self, X: np.ndarray) -> np.ndarray:
        return self.predict(X)


class CausalForestNative(BaseEstimator):
    """Causal Forest DML for CATE estimation using EconML with matched LightGBM nuisance models."""
    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 5,
        min_samples_leaf: int = 50,
        random_state: int = 42,
        cfg: Dict[str, Any] = None,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.cfg = cfg

    def fit(self, X: np.ndarray, y: np.ndarray, T: np.ndarray):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        T = np.asarray(T, dtype=int)
        from econml.dml import CausalForestDML
        model_y = build_base_regressor(self.cfg)
        model_t = build_base_classifier(self.cfg)
        self.model_ = CausalForestDML(
            model_y=model_y,
            model_t=model_t,
            discrete_treatment=True,
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            inference=False,
            random_state=self.random_state,
            n_jobs=1,
        )
        self.model_.fit(y, T, X=X)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        return np.squeeze(self.model_.effect(X))

    def effect(self, X: np.ndarray) -> np.ndarray:
        return self.predict(X)


def instantiate_learner(
    learner_name: str,
    propensity: float = None,
    cfg: Dict[str, Any] = None,
):
    """
    Instantiate a standardized causal learner.
    """
    if cfg is None:
        cfg = load_study2_config()
    base_reg = build_base_regressor(cfg)
    name = learner_name.lower().strip()

    if name in ("s_learner", "slearner"):
        return SLearnerNative(base_model=base_reg)

    elif name in ("t_learner", "tlearner"):
        return TLearnerNative(base_model_0=base_reg, base_model_1=base_reg)

    elif name in ("x_learner", "xlearner"):
        return XLearnerNative(base_model=base_reg, propensity=propensity)

    elif name in ("dr_learner", "drlearner"):
        return DRLearnerNative(base_model=base_reg, propensity=propensity)

    elif name in ("causal_forest", "causal_forest_dml", "causalforestdml"):
        cf_cfg = cfg.get("causal_forest", {})
        return CausalForestNative(
            n_estimators=cf_cfg.get("n_estimators", 100),
            max_depth=cf_cfg.get("max_depth", 5),
            min_samples_leaf=cf_cfg.get("min_samples_leaf", 50),
            random_state=cfg.get("seed", 42),
            cfg=cfg,
        )

    else:
        raise ValueError(f"Unknown learner name: {learner_name}")


def fit_and_predict_oof(
    X: np.ndarray,
    y: np.ndarray,
    T: np.ndarray,
    learner_name: str,
    n_splits: int = 5,
    propensity: float = None,
    cfg: Dict[str, Any] = None,
) -> np.ndarray:
    """
    Fit causal learner using n_splits Stratified K-Fold CV (stratified on (T, y))
    and return Out-Of-Fold (OOF) predicted treatment effects (tau_hat).
    """
    if cfg is None:
        cfg = load_study2_config()
    seed = cfg.get("seed", 42)

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    T = np.asarray(T, dtype=int)
    N = len(y)

    tau_hat_oof = np.zeros(N, dtype=float)

    is_binary_y = np.array_equal(y, y.astype(bool))
    if is_binary_y:
        strata = T * 2 + y.astype(int)
    else:
        strata = T

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, strata)):
        X_tr, y_tr, T_tr = X[train_idx], y[train_idx], T[train_idx]
        X_val = X[val_idx]

        model = instantiate_learner(learner_name, propensity=propensity, cfg=cfg)
        model.fit(X=X_tr, y=y_tr, T=T_tr)
        preds = model.predict(X_val)

        tau_hat_oof[val_idx] = np.squeeze(preds)

    return tau_hat_oof


# Aliases
SLearner = SLearnerNative
TLearner = TLearnerNative
XLearner = XLearnerNative
DRLearner = DRLearnerNative

