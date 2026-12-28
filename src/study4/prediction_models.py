"""src/study4/prediction_models.py
================================
Survival and classification models for Study 4 (LLM Voice Value):
- Model A: 12 behavioral features (Cox PH, penalizer=0.001)
- Model C: Model A + 33 semantic/LLM descriptors (Cox PH, penalizer=0.001)
- Single-source models: semantic-only (33), rating-only (4), temporal-only (7)
- Validates that the 33 descriptors form a disjoint partition of exactly 33 features.
- Evaluates Delta C-index, time-dependent Delta AUC at 270 days, TOST equivalence testing (+-0.03, +-0.04), and LRT.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import logging
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from sklearn.metrics import roc_auc_score
from scipy import stats

logger = logging.getLogger(__name__)

# Model A: 12 Baseline behavioral features (Master Plan Section 8.3)
BEHAVIORAL_FEATURES = [
    "episode_duration",
    "days_since_previous_episode",
    "prior_verified_episode_count",
    "prior_review_count",
    "review_frequency",
    "episode_min_rating",
    "episode_max_rating",
    "episode_mean_rating",
    "episode_review_count",
    "historical_mean_rating",
    "recent_low_rating_count",
    "customer_lifetime",
]

# 6 Descriptor Groups forming a clean partition of exactly 33 features
DESCRIPTOR_PARTITIONS = {
    "aspect_sentiment": [
        "Domain_Experience_Positive", "Domain_Experience_Negative",
        "Product_Performance_Usability_Positive", "Product_Performance_Usability_Negative",
        "Quality_Reliability_Positive", "Quality_Reliability_Negative",
        "Price_Value_Positive", "Price_Value_Negative",
        "Delivery_Packaging_Positive", "Delivery_Packaging_Negative",
        "Customer_Service_Support_Positive", "Customer_Service_Support_Negative",
        "Brand_Trust_Loyalty_Positive", "Brand_Trust_Loyalty_Negative",
        "Features_Design_Positive", "Features_Design_Negative",
    ],  # 16 features
    "temporal_streak": [
        "rolling_negative_ratio",
        "negative_streak",
        "positive_streak",
        "days_since_last_negative",
        "previous_negative_count",
        "previous_total_aspects",
        "aspect_entropy",
    ],  # 7 features
    "product_engagement": [
        "unique_aspect_count",
        "dominant_positive_aspect_id",
        "dominant_negative_aspect_id",
        "aspect_switch_rate",
    ],  # 4 features
    "review_depth": [
        "positive_aspect_count",
        "negative_aspect_count",
        "net_sentiment",
    ],  # 3 features
    "customer_volatility": [
        "sentiment_profile",
        "semantic_variance",
    ],  # 2 features
    "complaint_intensity": [
        "has_conflict",
    ],  # 1 feature
}

ALL_DESCRIPTORS = [feat for grp in DESCRIPTOR_PARTITIONS.values() for feat in grp]
assert len(ALL_DESCRIPTORS) == 33, f"Expected exactly 33 descriptors, got {len(ALL_DESCRIPTORS)}"
assert len(set(ALL_DESCRIPTORS)) == 33, "Descriptor partition contains duplicate features"


def fit_cox_model(
    df_train: pd.DataFrame,
    features: List[str],
    duration_col: str = "duration",
    event_col: str = "event",
    penalizer: float = 0.001,
) -> CoxPHFitter:
    """Fit Cox proportional hazards model on specified features with robust filtering."""
    cols = [c for c in features if c in df_train.columns]
    # Filter out columns with zero or near-zero variance
    valid_cols = []
    for c in cols:
        v = df_train[c].var()
        if not np.isnan(v) and v > 1e-6:
            valid_cols.append(c)
            
    data = df_train[valid_cols + [duration_col, event_col]].fillna(0.0).copy()
    cph = CoxPHFitter(penalizer=penalizer)
    try:
        cph.fit(data, duration_col=duration_col, event_col=event_col)
    except Exception as e:
        logger.warning(f"Cox PH fit with penalizer={penalizer} failed ({e}), falling back to penalizer=0.05")
        cph = CoxPHFitter(penalizer=0.05)
        cph.fit(data, duration_col=duration_col, event_col=event_col)
    return cph


def evaluate_tost_equivalence(
    diff_values: np.ndarray,
    margin: float = 0.03,
    alpha: float = 0.05,
    point_estimate: Optional[float] = None,
) -> Dict[str, Any]:
    """Perform Two One-Sided Tests (TOST) for equivalence within [-margin, +margin] using bootstrap replicates."""
    diffs = np.asarray(diff_values, dtype=float)
    diffs = diffs[~np.isnan(diffs)]
    n = len(diffs)
    if n < 10:
        return {
            "mean_diff": float(point_estimate) if point_estimate is not None else float("nan"),
            "se_diff": float("nan"),
            "margin": margin,
            "p_tost": 1.0,
            "ci_lower": float("nan"),
            "ci_upper": float("nan"),
            "ci90_lower": float("nan"),
            "ci90_upper": float("nan"),
            "is_equivalent": False,
        }

    mean_diff = float(point_estimate) if point_estimate is not None else float(np.mean(diffs))
    # diffs are bootstrap replicates of Delta C; their std is directly the bootstrap SE (do NOT divide by sqrt(n))
    se_diff = float(np.std(diffs, ddof=1))
    if se_diff < 1e-12:
        return {
            "mean_diff": mean_diff,
            "se_diff": 0.0,
            "margin": margin,
            "p_tost": 1.0,
            "ci_lower": float("nan"),
            "ci_upper": float("nan"),
            "ci90_lower": float("nan"),
            "ci90_upper": float("nan"),
            "is_equivalent": False,
        }

    z_lower = (mean_diff - (-margin)) / se_diff
    p_lower = float(1.0 - stats.norm.cdf(z_lower))

    z_upper = (mean_diff - margin) / se_diff
    p_upper = float(stats.norm.cdf(z_upper))

    p_tost = max(p_lower, p_upper)
    ci_lower = float(np.percentile(diffs, 2.5))
    ci_upper = float(np.percentile(diffs, 97.5))
    ci90_lower = float(np.percentile(diffs, 5.0))
    ci90_upper = float(np.percentile(diffs, 95.0))

    # Strict equivalence requires the 95% bootstrap CI to lie within [-margin, +margin]
    is_equiv = bool((ci_lower >= -margin) and (ci_upper <= margin))

    return {
        "mean_diff": mean_diff,
        "se_diff": se_diff,
        "margin": margin,
        "p_tost": p_tost,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "ci90_lower": ci90_lower,
        "ci90_upper": ci90_upper,
        "is_equivalent": is_equiv,
    }
