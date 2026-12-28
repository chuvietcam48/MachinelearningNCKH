"""src/study1/landmark.py
=====================
Rolling-origin landmark design for customer re-engagement evaluation.
Strict adherence to Master Plan Section 6.1:
- Horizon W = P95(IPT) calculated strictly on data prior to first test cutoff.
- Purged rolling origin: train cutoffs c_i must satisfy c_i + W <= c_test.
- Strict temporal feature isolation: only transactions strictly before cutoff c.
- Event: repeat purchase in [c, c+W), T = (first_purchase - c).days + 1, censored T = W+1.
- churn_risk = S(W|x) = P(no purchase in W).
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import logging
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def adapt_market_transactions(df: pd.DataFrame, market: str) -> pd.DataFrame:
    """Adapt market dataset to standard schema:
    [customer_id (str), date (datetime), amount (float)]
    One row per order/invoice.
    """
    m = market.lower()
    out = pd.DataFrame()
    
    if m in ("uci", "online_retail", "online retail"):
        # UCI: Clean invoice level
        if "InvoiceDate" in df.columns:
            date_col = "InvoiceDate"
        elif "date" in df.columns:
            date_col = "date"
        else:
            raise ValueError(f"Unknown date column in UCI: {df.columns}")
        
        cust_col = "CustomerID" if "CustomerID" in df.columns else "customer_id"
        spend_col = "TotalSpend" if "TotalSpend" in df.columns else "amount"
        
        # Filter valid rows
        df_clean = df.dropna(subset=[cust_col, date_col, spend_col]).copy()
        if "InvoiceNo" in df_clean.columns:
            # Drop cancellations if not already dropped
            df_clean = df_clean[~df_clean["InvoiceNo"].astype(str).str.startswith("C")]
        
        # Group by customer and invoice to get invoice total
        if "InvoiceNo" in df_clean.columns:
            agg_df = df_clean.groupby([cust_col, "InvoiceNo"]).agg({
                date_col: "min",
                spend_col: "sum"
            }).reset_index()
            out["customer_id"] = agg_df[cust_col].astype(str)
            out["date"] = pd.to_datetime(agg_df[date_col])
            out["amount"] = agg_df[spend_col].astype(float)
        else:
            agg_df = df_clean.groupby([cust_col, date_col])[spend_col].sum().reset_index()
            out["customer_id"] = agg_df[cust_col].astype(str)
            out["date"] = pd.to_datetime(agg_df[date_col])
            out["amount"] = agg_df[spend_col].astype(float)

        
    elif m in ("tafeng", "ta_feng", "ta feng"):
        # Ta Feng: Synthetic daily invoice
        cust_col = "CUSTOMER_ID" if "CUSTOMER_ID" in df.columns else "CustomerID" if "CustomerID" in df.columns else "customer_id"
        date_col = "TRANSACTION_DT" if "TRANSACTION_DT" in df.columns else "InvoiceDate" if "InvoiceDate" in df.columns else "date"
        price_col = "SALES_PRICE" if "SALES_PRICE" in df.columns else "SalesAmount" if "SalesAmount" in df.columns else "amount" if "amount" in df.columns else "TotalSpend"
        
        df_clean = df.dropna(subset=[cust_col, date_col, price_col]).copy()
        df_clean["dt"] = pd.to_datetime(df_clean[date_col]).dt.normalize()
        
        # Collapse line items to customer x day
        daily = df_clean.groupby([cust_col, "dt"]).agg({price_col: "sum"}).reset_index()
        out["customer_id"] = daily[cust_col].astype(str)
        out["date"] = pd.to_datetime(daily["dt"])
        out["amount"] = daily[price_col].astype(float)
        
    elif m in ("cdnow",):
        # CDNOW: Customer x date or transaction level
        cust_col = "CustomerID" if "CustomerID" in df.columns else "customer_id"
        date_col = "InvoiceDate" if "InvoiceDate" in df.columns else "date" if "date" in df.columns else "DateStr"
        spend_col = "TotalSpend" if "TotalSpend" in df.columns else "SalesAmount" if "SalesAmount" in df.columns else "price" if "price" in df.columns else "amount"
        
        df_clean = df.dropna(subset=[cust_col, date_col, spend_col]).copy()
        out["customer_id"] = df_clean[cust_col].astype(str)
        out["date"] = pd.to_datetime(df_clean[date_col])
        out["amount"] = df_clean[spend_col].astype(float)
        
    else:
        # Generic fallback
        out["customer_id"] = df["customer_id"].astype(str)
        out["date"] = pd.to_datetime(df["date"])
        out["amount"] = df["amount"].astype(float)
        
    out = out[out["amount"] > 0].copy()
    out = out.sort_values(["customer_id", "date"]).reset_index(drop=True)
    return out


def compute_ipt_p95(df: pd.DataFrame) -> float:
    """Compute 95th percentile of inter-purchase times (in days) among repeat customers."""
    ipt_list = []
    for _, group in df.groupby("customer_id"):
        dates = group["date"].sort_values().drop_duplicates()
        if len(dates) >= 2:
            diffs = (dates.iloc[1:].values - dates.iloc[:-1].values) / np.timedelta64(1, "D")
            ipt_list.extend(diffs)
    if len(ipt_list) == 0:
        return 30.0
    return float(np.percentile(ipt_list, 95))


def estimate_horizon_w(
    df: pd.DataFrame,
    first_test_cutoff: pd.Timestamp,
    benchmark_w: Optional[int] = None,
) -> Tuple[int, Dict[str, Any]]:
    """Estimate horizon W strictly on data prior to the first test cutoff.
    W = min(P95(IPT), 0.5 * observation_window_days).
    """
    df_pre = df[df["date"] < first_test_cutoff].copy()
    if len(df_pre) == 0:
        w_val = benchmark_w if benchmark_w else 30
        return int(w_val), {"w_p95_raw": w_val, "w_final": int(w_val), "benchmark_w": benchmark_w}
    
    min_date = df_pre["date"].min()
    window_days = (first_test_cutoff - min_date).total_seconds() / 86400.0
    
    p95_ipt = compute_ipt_p95(df_pre)
    max_allowed = max(14, int(0.5 * window_days))
    w_final = max(7, min(int(np.round(p95_ipt)), max_allowed))
    
    meta = {
        "p95_ipt_raw": float(p95_ipt),
        "window_days": float(window_days),
        "max_allowed_50pct": int(max_allowed),
        "w_final": int(w_final),
        "benchmark_w": benchmark_w,
    }
    return w_final, meta


def generate_cutoffs(
    min_date: pd.Timestamp,
    max_date: pd.Timestamp,
    W: int,
    n_cutoffs: int = 5,
) -> List[pd.Timestamp]:
    """Generate rolling-origin cutoffs stepping backward from (max_date - W) by W days."""
    last_cutoff = max_date - pd.Timedelta(days=W)
    cutoffs = []
    curr = last_cutoff
    
    # We need at least some initial observation window (e.g. at least 14 days)
    min_cutoff = min_date + pd.Timedelta(days=max(14, int(0.3 * W)))
    
    while curr >= min_cutoff and len(cutoffs) < n_cutoffs:
        cutoffs.append(curr)
        curr = curr - pd.Timedelta(days=W)

        
    cutoffs.reverse()  # Chronological order: [c_1, c_2, ..., c_K]
    return cutoffs


def extract_snapshot_features(
    df: pd.DataFrame,
    cutoff: pd.Timestamp,
    W: int,
) -> pd.DataFrame:
    """Extract strictly historical features at cutoff and forward labels in [cutoff, cutoff + W).
    
    Features:
    - recency: days from last purchase before cutoff to cutoff
    - frequency: number of purchase orders before cutoff
    - monetary_total: sum of spend before cutoff
    - monetary_mean: mean spend per order before cutoff
    - ipt_mean: mean inter-purchase time (days) before cutoff (NaN for single-purchase)
    - single_purchase: binary flag (1 if frequency == 1, else 0)
    - tenure: days from first purchase before cutoff to cutoff
    
    Target:
    - event: 1 if repeat purchase occurred in [cutoff, cutoff + W), 0 otherwise
    - duration: days to first purchase in window + 1 (in [1, W]), or W+1 if censored
    - churn: 1 if event == 0 (no repeat purchase in window), 0 otherwise
    """
    # 1. Historical transactions strictly before cutoff
    df_hist = df[df["date"] < cutoff].copy()
    if len(df_hist) == 0:
        return pd.DataFrame()
    
    # Group by customer
    records = []
    cutoff_ts = pd.to_datetime(cutoff)
    
    # 2. Forward window transactions [cutoff, cutoff + W)
    end_window = cutoff_ts + pd.Timedelta(days=W)
    df_fwd = df[(df["date"] >= cutoff_ts) & (df["date"] < end_window)].copy()
    fwd_first = df_fwd.groupby("customer_id")["date"].min().to_dict()
    
    for cid, g in df_hist.groupby("customer_id"):
        dates = g["date"].sort_values().values
        amounts = g["amount"].values
        freq = len(dates)
        if freq == 0:
            continue
            
        last_d = pd.to_datetime(dates[-1])
        first_d = pd.to_datetime(dates[0])
        
        recency = max(0.0, (cutoff_ts - last_d).total_seconds() / 86400.0)
        tenure = max(0.0, (cutoff_ts - first_d).total_seconds() / 86400.0)
        m_total = float(np.sum(amounts))
        m_mean = float(np.mean(amounts))
        
        if freq >= 2:
            unique_dates = np.unique(dates)
            if len(unique_dates) >= 2:
                diffs = (unique_dates[1:] - unique_dates[:-1]) / np.timedelta64(1, "D")
                ipt_mean = float(np.mean(diffs))
            else:
                ipt_mean = 0.0
            single_p = 0
        else:
            ipt_mean = np.nan
            single_p = 1
            
        # Target evaluation
        if cid in fwd_first:
            first_fwd_d = pd.to_datetime(fwd_first[cid])
            dur = max(1, int(np.floor((first_fwd_d - cutoff_ts).total_seconds() / 86400.0)) + 1)
            dur = min(dur, W)
            event = 1
            churn = 0
        else:
            dur = W + 1
            event = 0
            churn = 1
            
        records.append({
            "customer_id": cid,
            "cutoff": cutoff_ts,
            "recency": recency,
            "frequency": freq,
            "monetary_total": m_total,
            "monetary_mean": m_mean,
            "ipt_mean": ipt_mean,
            "single_purchase": single_p,
            "tenure": tenure,
            "duration": dur,
            "event": event,
            "churn": churn,
        })
        
    return pd.DataFrame(records)


def prepare_rolling_origin_folds(
    df: pd.DataFrame,
    W: int,
    cutoffs: List[pd.Timestamp],
) -> List[Dict[str, Any]]:
    """Build purged rolling-origin train/test folds.
    For each test cutoff c_test (starting from fold 1 or 2):
      - Train snapshots: all cutoffs c_i where c_i + W <= c_test (purged).
      - Test snapshot: snapshot at c_test.
      - Train-median imputation for ipt_mean.
    """
    if len(cutoffs) < 2:
        raise ValueError(f"Need at least 2 cutoffs for train/test split, got {len(cutoffs)}")
    
    # Pre-extract all snapshots
    snapshots = {}
    for c in cutoffs:
        sn = extract_snapshot_features(df, c, W)
        snapshots[c] = sn
        logger.info(f"Snapshot at {c.date()}: {len(sn)} eligible customers, repeat purchase rate = {(1 - sn['churn'].mean()):.4f}")
        
    folds = []
    # Test cutoffs start from index where at least 1 training cutoff satisfies c_i + W <= c_test
    for test_idx in range(len(cutoffs)):
        c_test = cutoffs[test_idx]
        train_cutoffs = [c for c in cutoffs if (c + pd.Timedelta(days=W)) <= c_test]
        
        if len(train_cutoffs) == 0:
            continue
            
        train_dfs = [snapshots[c] for c in train_cutoffs if len(snapshots[c]) > 0]
        if len(train_dfs) == 0:
            continue
            
        df_train = pd.concat(train_dfs, ignore_index=True)
        df_test = snapshots[c_test].copy()
        
        if len(df_train) == 0 or len(df_test) == 0:
            continue
            
        # Median imputation of ipt_mean from train repeat customers
        train_repeat = df_train[df_train["single_purchase"] == 0]
        med_ipt = float(train_repeat["ipt_mean"].median()) if len(train_repeat) > 0 else float(W)
        if np.isnan(med_ipt):
            med_ipt = float(W)
            
        df_train["ipt_mean"] = df_train["ipt_mean"].fillna(med_ipt)
        df_test["ipt_mean"] = df_test["ipt_mean"].fillna(med_ipt)
        
        folds.append({
            "fold_idx": len(folds),
            "test_cutoff": c_test,
            "train_cutoffs": train_cutoffs,
            "df_train": df_train,
            "df_test": df_test,
            "med_ipt": med_ipt,
            "W": W,
        })
        
    return folds
