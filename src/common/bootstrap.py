"""Bootstrap utilities adhering to Master Plan conventions:
- Customer-level with replacement for Study 1 & Study 4.
- Row-level with replacement for Study 2.
"""
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd


def boot_by_customer(
    df: pd.DataFrame,
    rng: np.random.Generator,
    col: str = "customer_id",
) -> pd.DataFrame:
    """Bootstrap sample with replacement at customer level.
    Concatenates all rows of a customer by the number of times they were sampled.
    """
    idx = df.groupby(col).indices  # dict: id -> array of row indices
    ids = np.array(list(idx.keys()))
    if len(ids) == 0:
        return df.copy()
    drawn = rng.choice(ids, size=len(ids), replace=True)  # with replacement
    rows = np.concatenate([idx[c] for c in drawn])
    return df.iloc[rows].reset_index(drop=True)


def boot_by_row(
    df: pd.DataFrame,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Standard row-level bootstrap sample with replacement."""
    n = len(df)
    if n == 0:
        return df.copy()
    indices = rng.integers(0, n, size=n)
    return df.iloc[indices].reset_index(drop=True)


def compute_ci(
    values: Union[List[float], np.ndarray],
    alpha: float = 0.05,
) -> Tuple[float, float, float]:
    """Compute point estimate (mean) and percentile CI (P5-P95 or P2.5-P97.5).

    Returns (mean, lower, upper)
    """
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return float("nan"), float("nan"), float("nan")
    lower = float(np.percentile(arr, 100 * (alpha / 2)))
    upper = float(np.percentile(arr, 100 * (1 - alpha / 2)))
    mean = float(np.mean(arr))
    return mean, lower, upper
