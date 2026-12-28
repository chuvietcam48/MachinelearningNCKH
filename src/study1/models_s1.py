"""src/study1/models_s1.py
===================
Model definitions and survival/classification training for Study 1.
Implements:
1. Weibull AFT (lifelines) -> churn_risk = S(W|x), reports rho parameter
2. Cox PH (lifelines) -> churn_risk = S(W|x)
3. Log-Normal AFT (lifelines) -> churn_risk = S(W|x)
4. RSF (RandomSurvivalForest or GradientBoostingSurvivalAnalysis via scikit-survival) -> churn_risk = S(W|x)
5. Logistic Regression (sklearn) -> churn_risk = P(churn=1)
6. XGBoost Classifier (xgboost) -> churn_risk = P(churn=1)

All models receive standardized features and output churn_risk in [0, 1].
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import logging
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# Tree classifier will be imported lazily inside fit() to prevent Windows OpenMP deadlocks

from lifelines import WeibullAFTFitter, CoxPHFitter, LogNormalAFTFitter

logger = logging.getLogger(__name__)

FEATURE_COLS = [
    "recency",
    "frequency",
    "monetary_total",
    "monetary_mean",
    "ipt_mean",
    "single_purchase",
    "tenure",
]


def filter_vif(
    df_features: pd.DataFrame,
    threshold: float = 5.0,
    protected_cols: Optional[List[str]] = None,
) -> List[str]:
    """Sequentially drop columns with VIF >= threshold on training data using pure numpy."""
    protected = set(protected_cols or ["recency", "frequency", "monetary_total"])
    cols = list(df_features.columns)
    
    while len(cols) > 2:
        X = df_features[cols].values
        try:
            corr = np.corrcoef(X, rowvar=False)
            inv_corr = np.linalg.pinv(corr)
            vifs = np.diag(inv_corr)
        except Exception:
            break
            
        max_vif = float(np.max(vifs))
        max_idx = int(np.argmax(vifs))
        worst_col = cols[max_idx]
        
        if max_vif > threshold and worst_col not in protected:
            logger.info(f"Dropping high-VIF feature: {worst_col} (VIF={max_vif:.2f})")
            cols.remove(worst_col)
        else:
            break
            
    return cols


class Study1ModelSuite:
    """Trains and predicts survival and classification models on landmark data."""
    
    def __init__(self, W: int, seed: int = 42):
        self.W = W
        self.seed = seed
        self.scaler = StandardScaler()
        self.feature_cols = list(FEATURE_COLS)
        self.models: Dict[str, Any] = {}
        self.meta: Dict[str, Any] = {}
        
    def fit(self, df_train: pd.DataFrame, apply_vif: bool = True) -> "Study1ModelSuite":
        """Fit all 6 models on df_train."""
        # 1. Feature selection via VIF on training set
        if apply_vif:
            self.feature_cols = filter_vif(df_train[FEATURE_COLS], threshold=5.0)
            
        logger.info(f"Final feature set ({len(self.feature_cols)}): {self.feature_cols}")
        
        X_train_raw = df_train[self.feature_cols].copy()
        X_train_scaled = self.scaler.fit_transform(X_train_raw)
        df_scaled = pd.DataFrame(X_train_scaled, columns=self.feature_cols, index=df_train.index)
        
        # Survival targets: duration (time to event), event (1=purchased, 0=censored)
        durations = df_train["duration"].clip(lower=1, upper=self.W + 1)
        events = df_train["event"].astype(int)
        
        # Classification target: churn (1=no purchase, 0=purchased)
        churn_labels = df_train["churn"].astype(int)
        
        # 1. Weibull AFT
        try:
            df_surv = df_scaled.copy()
            df_surv["duration"] = durations
            df_surv["event"] = events
            weibull = WeibullAFTFitter(penalizer=0.01)
            weibull.fit(df_surv, duration_col="duration", event_col="event")
            self.models["weibull"] = weibull
            
            # Extract rho (shape parameter)
            # In lifelines WeibullAFTFitter, lambda_ and rho_ parameters are estimated.
            # rho is the shape parameter.
            try:
                rho_val = float(np.exp(weibull.params_["rho_"]["Intercept"]))
            except Exception:
                rho_val = float(weibull.rho_) if hasattr(weibull, "rho_") else 1.0
            self.meta["weibull_rho"] = rho_val
            logger.info(f"Weibull fitted successfully. rho = {rho_val:.4f}")
        except Exception as e:
            logger.warning(f"Weibull AFT fitting failed: {e}")
            
        # 2. Cox PH
        try:
            df_cox = df_scaled.copy()
            df_cox["duration"] = durations
            df_cox["event"] = events
            cox = CoxPHFitter(penalizer=0.01)
            cox.fit(df_cox, duration_col="duration", event_col="event")
            self.models["cox"] = cox
            logger.info("Cox PH fitted successfully.")
        except Exception as e:
            logger.warning(f"Cox PH fitting failed: {e}")
            
        # 3. Log-Normal AFT
        try:
            df_ln = df_scaled.copy()
            df_ln["duration"] = durations
            df_ln["event"] = events
            ln = LogNormalAFTFitter(penalizer=0.01)
            ln.fit(df_ln, duration_col="duration", event_col="event")
            self.models["log_normal"] = ln
            logger.info("Log-Normal AFT fitted successfully.")
        except Exception as e:
            logger.warning(f"Log-Normal AFT fitting failed: {e}")
            
        # 4. RSF / Random Survival Forest
        try:
            from sksurv.ensemble import RandomSurvivalForest
            from sksurv.util import Surv
            
            y_surv = Surv.from_arrays(events.astype(bool).values, durations.values)
            rsf = RandomSurvivalForest(n_estimators=100, min_samples_split=10, min_samples_leaf=5, random_state=self.seed, n_jobs=-1)
            rsf.fit(df_scaled, y_surv)
            self.models["rsf"] = rsf
            logger.info("RSF fitted successfully.")
        except Exception as e:
            logger.info(f"scikit-survival RSF note: {e}")
            
        # 5. Logistic Regression (on churn label: 1=churn, 0=repeat)
        try:
            lr = LogisticRegression(C=1.0, max_iter=1000, random_state=self.seed)
            lr.fit(X_train_scaled, churn_labels)
            self.models["logistic"] = lr
            logger.info("Logistic Regression fitted successfully.")
        except Exception as e:
            logger.warning(f"Logistic fitting failed: {e}")
            
        # 6. XGBoost / Gradient Boosting (on churn label)
        try:
            try:
                from xgboost import XGBClassifier
                xgb = XGBClassifier(
                    n_estimators=100,
                    max_depth=4,
                    learning_rate=0.05,
                    random_state=self.seed,
                    n_jobs=1,
                )
            except Exception:
                from sklearn.ensemble import HistGradientBoostingClassifier as XGBClassifier
                xgb = XGBClassifier(
                    max_iter=100,
                    max_depth=4,
                    learning_rate=0.05,
                    random_state=self.seed,
                )
            xgb.fit(X_train_scaled, churn_labels)
            self.models["xgboost"] = xgb
            logger.info("Gradient Boosting fitted successfully.")
        except Exception as e:
            logger.warning(f"Tree classifier fitting failed: {e}")

            
        return self

    def predict_churn_risk(self, df_eval: pd.DataFrame) -> Dict[str, np.ndarray]:
        """Predict churn risk S(W|x) for each fitted model.
        Returns dict: model_name -> 1D array of churn_risk in [0, 1].
        """
        X_eval_raw = df_eval[self.feature_cols].copy()
        X_eval_scaled = self.scaler.transform(X_eval_raw)
        df_scaled = pd.DataFrame(X_eval_scaled, columns=self.feature_cols, index=df_eval.index)
        
        risks: Dict[str, np.ndarray] = {}
        
        # 1. Weibull
        if "weibull" in self.models:
            wb = self.models["weibull"]
            # predict_survival_function at time W gives S(W|x) = P(T > W) = churn_risk
            sf = wb.predict_survival_function(df_scaled, times=[self.W])
            risks["weibull"] = np.clip(sf.iloc[0].values, 0.0, 1.0)
            
        # 2. Cox
        if "cox" in self.models:
            cx = self.models["cox"]
            sf = cx.predict_survival_function(df_scaled, times=[self.W])
            risks["cox"] = np.clip(sf.iloc[0].values, 0.0, 1.0)
            
        # 3. Log-Normal
        if "log_normal" in self.models:
            ln = self.models["log_normal"]
            sf = ln.predict_survival_function(df_scaled, times=[self.W])
            risks["log_normal"] = np.clip(sf.iloc[0].values, 0.0, 1.0)
            
        # 4. RSF
        if "rsf" in self.models:
            rsf = self.models["rsf"]
            try:
                surv_fns = rsf.predict_survival_function(df_scaled)
                # evaluate step function at W
                r_rsf = np.array([fn(self.W) for fn in surv_fns])
                risks["rsf"] = np.clip(r_rsf, 0.0, 1.0)
            except Exception as e:
                logger.warning(f"RSF prediction error: {e}")
                
        # 5. Logistic Regression
        if "logistic" in self.models:
            lr = self.models["logistic"]
            # Class 1 is churn
            p_churn = lr.predict_proba(X_eval_scaled)[:, 1]
            risks["logistic"] = np.clip(p_churn, 0.0, 1.0)
            
        # 6. XGBoost
        if "xgboost" in self.models:
            xgb = self.models["xgboost"]
            p_churn = xgb.predict_proba(X_eval_scaled)[:, 1]
            risks["xgboost"] = np.clip(p_churn, 0.0, 1.0)
            
        return risks
