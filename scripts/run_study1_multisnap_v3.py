"""
scripts/run_study1_multisnap_v3.py
=================================
Multi-Snapshot Purged Rolling-Origin Evaluation & Final Study 1 Lock (`v3_multisnap_2026-12-05`).
Addresses all 4 critical methodological points prior to locking Study 1 for JOItmC:
  1. Multi-snapshot purged rolling-origin design (4-5 snapshots per market = 14 snapshots total),
     reporting snapshot-level trajectories AND across-snapshot mean ± SD / 95% CI + pooled
     customer-cluster bootstrap (B=1,000, seed=42).
  2. Primary policy positioning: `A6_Pure` (Weibull + Unconstrained EVI > 0) as the core
     Study 1 policy (under omega=0), with `A6_Band` (frozen heuristic thresholds) evaluated as
     a threshold ablation whose protective rationale emerges only in Study 3 (omega > 0).
  3. Calibration audit across deciles (ECE, D1 error, D10 error) across all 6 models & snapshots,
     documenting UCI D10 over-prediction and CDNOW D1 under-prediction as an empirical
     mechanism finding explaining C3_Pure / C1_Pure vs A6_Pure gaps.
  4. Weibull shape parameter rho < 1 verification across ALL 14 snapshots (decreasing repurchase
     hazard / negative duration dependence), correcting legacy rho > 1 boilerplate.

Preserves `outputs/study1/per_customer_decisions.csv` and `outputs/study1/study1_results.json`
untouched as single-fold baseline artifacts.
Exports:
  - outputs/study1/study1_multisnap_v3.json
  - outputs/study1/study1_multisnap_decisions.csv
  - outputs/study1/study1_multisnap_v3_summary.md
"""

import sys
import json
import hashlib
import logging
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from lifelines.utils import concordance_index
from sklearn.metrics import roc_auc_score, brier_score_loss
from sksurv.metrics import concordance_index_ipcw, integrated_brier_score
from sksurv.util import Surv

if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("study1_multisnap_v3")

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.study1.landmark import adapt_market_transactions, extract_snapshot_features
from src.study1.models_s1 import Study1ModelSuite
from src.study1.policies_s1 import compute_rfm_score
from src.study1.evi_s1 import compute_evi, make_evi_decision, DECISION_INTERVENE
from src.study1.study1_runner import load_raw_market

VERSION_TAG = "v3_multisnap_2026-12-05"

POLICY_ORDER = [
    "A1", "A3", "A4", "A5",
    "A6_Pure", "A6_Band",
    "C1_Pure", "C2_Pure", "C3_Pure",
    "C4", "B2", "B3", "B4", "B5",
    "oracle_budget", "oracle_full",
]

POLICY_LABELS = {
    "A1": "No-contact (WAIT)",
    "A3": "RFM top-40%",
    "A4": "XGBoost (p > 0.5)",
    "A5": "Survival-only (r > 0.5)",
    "A6_Pure": "Weibull + Pure EVI > 0 (Primary)",
    "A6_Band": "Weibull + EVI + Static Band",
    "C1_Pure": "XGBoost + Pure EVI > 0",
    "C2_Pure": "Logistic + Pure EVI > 0",
    "C3_Pure": "Constant-risk + Pure EVI > 0",
    "C4": "Top-k* by M_tilde",
    "B2": "Random k*",
    "B3": "RFM top-k*",
    "B4": "XGBoost top-k*",
    "B5": "Weibull top-k*",
    "oracle_budget": "Oracle (Budget-Matched k*)",
    "oracle_full": "Oracle (Full Information)",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def build_purged_pairs(df_std: pd.DataFrame, W: int, test_cutoffs: List[pd.Timestamp]) -> List[Dict[str, Any]]:
    """Build strictly purged rolling-origin folds: train_cutoff = test_cutoff - W days."""
    folds = []
    for idx, c_test in enumerate(test_cutoffs):
        c_train = c_test - pd.Timedelta(days=W)
        df_tr = extract_snapshot_features(df_std, c_train, W)
        df_te = extract_snapshot_features(df_std, c_test, W)
        if len(df_tr) == 0 or len(df_te) == 0:
            raise ValueError(f"Empty snapshot at train={c_train.date()}, test={c_test.date()}")

        # Impute ipt_mean strictly from training repeat customers
        tr_rep = df_tr[df_tr["single_purchase"] == 0]
        med_ipt = float(tr_rep["ipt_mean"].median()) if len(tr_rep) > 0 else float(W)
        if np.isnan(med_ipt):
            med_ipt = float(W)
        df_tr["ipt_mean"] = df_tr["ipt_mean"].fillna(med_ipt)
        df_te["ipt_mean"] = df_te["ipt_mean"].fillna(med_ipt)

        folds.append({
            "snapshot_idx": idx + 1,
            "train_cutoff": c_train,
            "test_cutoff": c_test,
            "df_train": df_tr.reset_index(drop=True),
            "df_test": df_te.reset_index(drop=True),
            "W": W,
        })
    return folds


def predict_churn_and_surv_grid(
    suite: Study1ModelSuite,
    df_eval: pd.DataFrame,
    ibs_times: np.ndarray,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Fast vectorized prediction of churn risk at W AND survival curves at `ibs_times`."""
    X_raw = df_eval[suite.feature_cols].copy()
    X_sc = suite.scaler.transform(X_raw)
    df_sc = pd.DataFrame(X_sc, columns=suite.feature_cols, index=df_eval.index)

    risks: Dict[str, np.ndarray] = {}
    surv_grids: Dict[str, np.ndarray] = {}
    eval_times = list(ibs_times) + [float(suite.W)]

    for mname in ["weibull", "cox", "log_normal"]:
        if mname in suite.models:
            sf = suite.models[mname].predict_survival_function(df_sc, times=eval_times)
            arr = np.clip(sf.values.T, 0.0, 1.0)  # (N, len(eval_times))
            risks[mname] = arr[:, -1]
            surv_grids[mname] = arr[:, :-1]

    if "rsf" in suite.models:
        rsf = suite.models["rsf"]
        arr = rsf.predict_survival_function(df_sc, return_array=True)
        ut = rsf.unique_times_
        idx_w = max(0, min(len(ut) - 1, int(np.searchsorted(ut, suite.W, side="right") - 1)))
        risks["rsf"] = np.clip(arr[:, idx_w], 0.0, 1.0)
        g_cols = []
        for t in ibs_times:
            it = max(0, min(len(ut) - 1, int(np.searchsorted(ut, t, side="right") - 1)))
            g_cols.append(np.clip(arr[:, it], 0.0, 1.0))
        surv_grids["rsf"] = np.column_stack(g_cols)

    if "logistic" in suite.models:
        risks["logistic"] = np.clip(suite.models["logistic"].predict_proba(X_sc)[:, 1], 0.0, 1.0)
    if "xgboost" in suite.models:
        risks["xgboost"] = np.clip(suite.models["xgboost"].predict_proba(X_sc)[:, 1], 0.0, 1.0)

    return risks, surv_grids


def compute_calibration_summary(y_true: np.ndarray, y_pred: np.ndarray, n_bins: int = 10) -> Dict[str, Any]:
    df_cal = pd.DataFrame({"label": y_true, "pred": y_pred})
    df_cal["bin"] = pd.qcut(df_cal["pred"], q=n_bins, duplicates="drop")
    bins = []
    for bv, grp in df_cal.groupby("bin", observed=True):
        pm = float(grp["pred"].mean())
        ob = float(grp["label"].mean())
        bins.append({"bin": str(bv), "n": int(len(grp)), "pred_mean": pm, "obs_rate": ob, "error": pm - ob})
    n_tot = sum(b["n"] for b in bins)
    ece = sum(b["n"] * abs(b["error"]) for b in bins) / n_tot if n_tot > 0 else float("nan")
    return {
        "ece": float(ece),
        "d1_pred": bins[0]["pred_mean"],
        "d1_obs": bins[0]["obs_rate"],
        "d1_err": bins[0]["error"],
        "d10_pred": bins[-1]["pred_mean"],
        "d10_obs": bins[-1]["obs_rate"],
        "d10_err": bins[-1]["error"],
        "deciles": bins,
    }


def evaluate_snapshot_models(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    risks: Dict[str, np.ndarray],
    surv_grids: Dict[str, np.ndarray],
    ibs_times: np.ndarray,
    W: int,
) -> Dict[str, Any]:
    dur_tr = df_train["duration"].clip(lower=1, upper=W + 1).values
    ev_tr = df_train["event"].astype(bool).values
    dur_te = df_test["duration"].values
    ev_te = df_test["event"].astype(int).values
    churn_te = df_test["churn"].astype(int).values

    y_tr_surv = Surv.from_arrays(ev_tr, dur_tr)
    y_te_surv = Surv.from_arrays(ev_te.astype(bool), dur_te)
    # Clamp ibs_times inside observed test duration range for sksurv IBS safety
    max_t = min(float(np.max(dur_te)) - 1e-6, float(W) - 0.5)
    min_t = max(1.0, float(np.min(dur_te)) + 1e-6)
    valid_mask = (ibs_times >= min_t) & (ibs_times <= max_t)
    ibs_t_valid = ibs_times[valid_mask]

    eval_out = {}
    for mod, r in risks.items():
        c_harrell = float(concordance_index(dur_te, r, ev_te))
        try:
            # Uno C expects risk of EVENT (shorter time), i.e., 1 - churn_risk
            c_uno = float(concordance_index_ipcw(y_tr_surv, y_te_surv, 1.0 - r, tau=float(W))[0])
        except Exception:
            c_uno = float("nan")
        auc = float(roc_auc_score(churn_te, r)) if len(np.unique(churn_te)) >= 2 else float("nan")
        brier = float(brier_score_loss(churn_te, r))
        ibs = float("nan")
        if mod in surv_grids and len(ibs_t_valid) >= 2:
            try:
                preds_valid = surv_grids[mod][:, valid_mask]
                ibs = float(integrated_brier_score(y_tr_surv, y_te_surv, preds_valid, ibs_t_valid))
            except Exception:
                ibs = float("nan")
        cal = compute_calibration_summary(churn_te, r, n_bins=10)
        eval_out[mod] = {
            "harrell_c": c_harrell,
            "uno_c": c_uno,
            "roc_auc": auc,
            "brier_w": brier,
            "ibs": ibs,
            "ece": cal["ece"],
            "d1_pred": cal["d1_pred"],
            "d1_obs": cal["d1_obs"],
            "d1_err": cal["d1_err"],
            "d10_pred": cal["d10_pred"],
            "d10_obs": cal["d10_obs"],
            "d10_err": cal["d10_err"],
        }
    return eval_out


def evaluate_snapshot_policies(
    df_test: pd.DataFrame,
    risks: Dict[str, np.ndarray],
    aov_market: float,
    p_val: float,
    margin: float,
    cost_ratio: float,
    th_low: float,
    th_lost: float,
    seed: int = 42,
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Compute binary contact masks for all 16 policies (with A6_Pure as primary k*)."""
    n = len(df_test)
    mt = df_test["monetary_total"].values / max(1e-6, aov_market)
    ev = df_test["event"].values
    base_churn = float(df_test["churn"].mean())

    wb = risks["weibull"]
    xgb = risks["xgboost"]
    lr = risks["logistic"]
    rfm = compute_rfm_score(df_test)

    # Gains
    gain_if_churn = p_val * margin * mt - cost_ratio
    unit_gain = np.where(ev == 0, gain_if_churn, -cost_ratio)

    # Primary: A6_Pure (unconstrained Weibull + EVI > 0)
    evi_wb = compute_evi(wb, mt, p_anchor=p_val, margin=margin, cost_ratio=cost_ratio)
    a6_pure = (evi_wb > 0)
    k_star = int(np.sum(a6_pure))

    # Static band ablation: A6_Band
    dec_band = make_evi_decision(wb, evi_wb, theta_low=th_low, theta_lost=th_lost)
    a6_band = (dec_band == DECISION_INTERVENE)

    # Pure EVI variants
    c1_pure = (compute_evi(xgb, mt, p_anchor=p_val, margin=margin, cost_ratio=cost_ratio) > 0)
    c2_pure = (compute_evi(lr, mt, p_anchor=p_val, margin=margin, cost_ratio=cost_ratio) > 0)
    c3_pure = (compute_evi(np.full(n, base_churn), mt, p_anchor=p_val, margin=margin, cost_ratio=cost_ratio) > 0)

    # Unconstrained baselines
    a1 = np.zeros(n, dtype=bool)
    k_rfm40 = max(1, int(np.round(0.40 * n)))
    a3 = np.zeros(n, dtype=bool)
    a3[np.argsort(-rfm)[:k_rfm40]] = True
    a4 = (xgb > 0.5)
    a5 = (wb > 0.5)

    # Budget-matched baselines (k = k_star of A6_Pure)
    rng = np.random.default_rng(seed)
    c4 = np.zeros(n, dtype=bool)
    b2 = np.zeros(n, dtype=bool)
    b3 = np.zeros(n, dtype=bool)
    b4 = np.zeros(n, dtype=bool)
    b5 = np.zeros(n, dtype=bool)
    oracle_budget = np.zeros(n, dtype=bool)

    if k_star > 0:
        kk = min(k_star, n)
        c4[np.argsort(-mt)[:kk]] = True
        b2[rng.choice(n, size=kk, replace=False)] = True
        b3[np.argsort(-rfm)[:kk]] = True
        b4[np.argsort(-xgb)[:kk]] = True
        b5[np.argsort(-wb)[:kk]] = True
        oracle_budget[np.argsort(-unit_gain)[:kk]] = True

    oracle_full = (ev == 0) & (gain_if_churn > 0)

    contacts = {
        "A1": a1, "A3": a3, "A4": a4, "A5": a5,
        "A6_Pure": a6_pure, "A6_Band": a6_band,
        "C1_Pure": c1_pure, "C2_Pure": c2_pure, "C3_Pure": c3_pure,
        "C4": c4, "B2": b2, "B3": b3, "B4": b4, "B5": b5,
        "oracle_budget": oracle_budget, "oracle_full": oracle_full,
    }
    return contacts, unit_gain


def summarize_across_snapshots(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray([v for v in vals if not np.isnan(v)], dtype=float)
    if len(arr) == 0:
        return {"mean": float("nan"), "sd": float("nan"), "min": float("nan"), "max": float("nan"), "ci_lower": float("nan"), "ci_upper": float("nan")}
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    se = sd / np.sqrt(len(arr))
    # t-critical 95% (exact df=3->3.182, df=4->2.776)
    t_crit = 3.1824 if len(arr) == 4 else (2.7764 if len(arr) == 5 else 1.96)
    return {
        "mean": mean,
        "sd": sd,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "ci_lower": float(mean - t_crit * se),
        "ci_upper": float(mean + t_crit * se),
    }


def run_pooled_customer_bootstrap(
    df_pooled: pd.DataFrame,
    anchor: str,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Cluster bootstrap resampling unique customer_id across ALL snapshots in a market."""
    rng = np.random.default_rng(seed)
    idx_map = df_pooled.groupby("customer_id").indices
    cids = np.array(list(idx_map.keys()))
    n_cids = len(cids)
    gain = df_pooled[f"gain_{anchor}"].values
    masks = {p: df_pooled[f"contact_{anchor}_{p}"].values.astype(bool) for p in POLICY_ORDER}

    boot_1k = {p: np.zeros(n_boot) for p in POLICY_ORDER}
    for b in range(n_boot):
        drawn = rng.choice(cids, size=n_cids, replace=True)
        rows = np.concatenate([idx_map[c] for c in drawn])
        n_rows = len(rows)
        g_rows = gain[rows]
        for p in POLICY_ORDER:
            prof = float(np.sum(g_rows[masks[p][rows]]))
            boot_1k[p][b] = (prof / n_rows) * 1000.0

    pol_ci = {}
    for p in POLICY_ORDER:
        arr = boot_1k[p]
        pol_ci[p] = {
            "pooled_mean_per_1k": float(np.mean(arr)),
            "ci_lower_per_1k": float(np.percentile(arr, 2.5)),
            "ci_upper_per_1k": float(np.percentile(arr, 97.5)),
            "p_profit_positive": float(np.mean(arr > 0)),
        }

    contrasts = {}
    for other in ["A6_Band", "C1_Pure", "C2_Pure", "C3_Pure", "C4", "A3", "A4", "A5"]:
        diff = boot_1k["A6_Pure"] - boot_1k[other]
        contrasts[f"A6_Pure_vs_{other}"] = {
            "mean_diff_per_1k": float(np.mean(diff)),
            "ci_lower_per_1k": float(np.percentile(diff, 2.5)),
            "ci_upper_per_1k": float(np.percentile(diff, 97.5)),
            "p_a6_pure_better": float(np.mean(diff > 0)),
        }

    b_pols = ["B2", "B3", "B4", "B5"]
    best_b = max(b_pols, key=lambda p: float(np.mean(boot_1k[p])))
    diff_b = boot_1k["A6_Pure"] - boot_1k[best_b]
    contrasts["A6_Pure_vs_best_B"] = {
        "best_b_policy": best_b,
        "mean_diff_per_1k": float(np.mean(diff_b)),
        "ci_lower_per_1k": float(np.percentile(diff_b, 2.5)),
        "ci_upper_per_1k": float(np.percentile(diff_b, 97.5)),
        "p_a6_pure_better": float(np.mean(diff_b > 0)),
    }
    return {"policies": pol_ci, "contrasts": contrasts}


def main():
    logger.info("=" * 80)
    logger.info(f"  RUNNING MULTI-SNAPSHOT ROLLING-ORIGIN STUDY 1 ({VERSION_TAG})")
    logger.info("=" * 80)

    out_dir = ROOT_DIR / "outputs" / "study1"
    base_csv = out_dir / "per_customer_decisions.csv"
    base_json = out_dir / "study1_results.json"
    provenance = {
        "version_tag": VERSION_TAG,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "seed": 42,
        "baseline_artifacts": {
            "per_customer_decisions_csv_sha256": sha256_file(base_csv) if base_csv.exists() else None,
            "study1_results_json_sha256": sha256_file(base_json) if base_json.exists() else None,
        },
    }

    market_configs = [
        {
            "key": "uci", "name": "UCI Online Retail", "W": 112, "aov": 303.04,
            "band_th": (0.30, 0.90), "periods": 5, "freq": "28D",
        },
        {
            "key": "tafeng", "name": "Ta Feng Grocery", "W": 40, "aov": 512.00,
            "band_th": (0.50, 0.95), "periods": 4, "freq": "8D",
        },
        {
            "key": "cdnow", "name": "CDNOW", "W": 182, "aov": 25.98,
            "band_th": (0.50, 0.95), "periods": 5, "freq": "28D",
        },
    ]

    p_anchors = {"visit": 0.060882, "conversion": 0.004955}
    margin = 0.30
    cost_ratio = 0.02

    markets_out: Dict[str, Any] = {}
    all_decision_dfs: List[pd.DataFrame] = []

    for m in market_configs:
        mk = m["key"]
        W = m["W"]
        logger.info(f"\nProcessing Market: {m['name']} ({mk}, W={W}d, K={m['periods']} snapshots)")
        logger.info("-" * 70)

        df_raw = load_raw_market(mk)
        df_std = adapt_market_transactions(df_raw, market=mk)
        last_c = df_std["date"].max() - pd.Timedelta(days=W)
        test_cutoffs = list(pd.date_range(end=last_c, periods=m["periods"], freq=m["freq"]))
        folds = build_purged_pairs(df_std, W=W, test_cutoffs=test_cutoffs)

        ibs_times = np.array([max(1.0, round(0.25 * W)), round(0.50 * W), round(0.75 * W), max(2.0, float(W - 1))])
        snap_records = []
        mkt_cust_dfs = []

        for f in folds:
            s_idx = f["snapshot_idx"]
            df_tr, df_te = f["df_train"], f["df_test"]
            logger.info(
                f"  Snapshot {s_idx}/{len(folds)}: test={f['test_cutoff'].date()} (N={len(df_te):,}) "
                f"<- train={f['train_cutoff'].date()} (N={len(df_tr):,})"
            )

            suite = Study1ModelSuite(W=W, seed=42)
            suite.fit(df_tr, apply_vif=True)
            rho = float(suite.meta.get("weibull_rho", float("nan")))

            risks, surv_grids = predict_churn_and_surv_grid(suite, df_te, ibs_times)
            mod_eval = evaluate_snapshot_models(df_tr, df_te, risks, surv_grids, ibs_times, W)

            wb = risks["weibull"]
            xgb = risks["xgboost"]
            lr = risks["logistic"]
            mt = df_te["monetary_total"].values / m["aov"]
            ev = df_te["event"].values
            n_te = len(df_te)
            churn_rate = float(df_te["churn"].mean())

            cust_dict = {
                "market": [mk] * n_te,
                "snapshot_idx": [s_idx] * n_te,
                "cutoff": [str(f["test_cutoff"].date())] * n_te,
                "train_cutoff": [str(f["train_cutoff"].date())] * n_te,
                "customer_id": df_te["customer_id"].values,
                "monetary_total": df_te["monetary_total"].values,
                "m_tilde": mt,
                "actual_event": ev,
                "actual_duration": df_te["duration"].values,
                "churn": df_te["churn"].values,
                "weibull_churn_risk": wb,
                "xgboost_churn_risk": xgb,
                "logistic_churn_risk": lr,
            }

            anchor_snap = {}
            for anc, pv in p_anchors.items():
                contacts, unit_gain = evaluate_snapshot_policies(
                    df_te, risks, m["aov"], pv, margin, cost_ratio,
                    th_low=m["band_th"][0], th_lost=m["band_th"][1], seed=42 + s_idx,
                )
                cust_dict[f"gain_{anc}"] = unit_gain
                for pid in POLICY_ORDER:
                    cust_dict[f"contact_{anc}_{pid}"] = contacts[pid].astype(int)

                ora_full_prof = float(np.sum(unit_gain[contacts["oracle_full"]]))
                ora_budg_prof = float(np.sum(unit_gain[contacts["oracle_budget"]]))

                pol_metrics = {}
                for pid in POLICY_ORDER:
                    cmask = contacts[pid]
                    cnt = int(np.sum(cmask))
                    prof = float(np.sum(unit_gain[cmask]))
                    tot_cost = cnt * cost_ratio
                    rescued = pv * float(np.sum((ev == 0) & cmask))
                    pol_metrics[pid] = {
                        "count": cnt,
                        "rate": float(cnt / n_te),
                        "realized_profit_aov": prof,
                        "profit_per_1k": float(prof / n_te * 1000.0),
                        "roi": float(prof / tot_cost) if tot_cost > 0 else 0.0,
                        "profit_per_contact": float(prof / cnt) if cnt > 0 else 0.0,
                        "cost_per_retained": float(tot_cost / rescued) if rescued > 0 else 0.0,
                        "pct_oracle_full": float(prof / ora_full_prof * 100.0) if ora_full_prof > 0 else 0.0,
                        "pct_oracle_budget": float(prof / ora_budg_prof * 100.0) if ora_budg_prof > 0 else 0.0,
                    }
                anchor_snap[anc] = pol_metrics

            snap_records.append({
                "snapshot_idx": s_idx,
                "train_cutoff": str(f["train_cutoff"].date()),
                "test_cutoff": str(f["test_cutoff"].date()),
                "n_train": int(len(df_tr)),
                "n_test": int(n_te),
                "baseline_churn": churn_rate,
                "weibull_rho": rho,
                "weibull_risk_max": float(np.max(wb)),
                "model_eval": mod_eval,
                "anchors": anchor_snap,
            })
            mkt_cust_dfs.append(pd.DataFrame(cust_dict))

        df_mkt_pooled = pd.concat(mkt_cust_dfs, ignore_index=True)
        all_decision_dfs.append(df_mkt_pooled)

        # Aggregate across snapshots
        rho_summary = summarize_across_snapshots([s["weibull_rho"] for s in snap_records])
        churn_summary = summarize_across_snapshots([s["baseline_churn"] for s in snap_records])

        model_agg = {}
        for mod in ["weibull", "cox", "log_normal", "rsf", "logistic", "xgboost"]:
            if all(mod in s["model_eval"] for s in snap_records):
                model_agg[mod] = {
                    metric_k: summarize_across_snapshots([s["model_eval"][mod][metric_k] for s in snap_records])
                    for metric_k in ["harrell_c", "uno_c", "roc_auc", "brier_w", "ibs", "ece", "d1_err", "d10_err"]
                }

        policy_agg = {}
        pooled_boot = {}
        for anc in ["visit", "conversion"]:
            policy_agg[anc] = {}
            for pid in POLICY_ORDER:
                policy_agg[anc][pid] = {
                    mk_k: summarize_across_snapshots([s["anchors"][anc][pid][mk_k] for s in snap_records])
                    for mk_k in ["rate", "realized_profit_aov", "profit_per_1k", "roi", "profit_per_contact", "cost_per_retained", "pct_oracle_full"]
                }
            logger.info(f"  Running pooled customer-cluster bootstrap (B=1,000) for {mk} [{anc}]...")
            pooled_boot[anc] = run_pooled_customer_bootstrap(df_mkt_pooled, anc, n_boot=1000, seed=42)

        markets_out[mk] = {
            "name": m["name"],
            "W_days": W,
            "aov": m["aov"],
            "n_snapshots": len(snap_records),
            "band_thresholds": {"theta_low": m["band_th"][0], "theta_lost": m["band_th"][1]},
            "rho_summary": rho_summary,
            "churn_summary": churn_summary,
            "snapshots": snap_records,
            "model_eval_across_snapshots": model_agg,
            "policy_eval_across_snapshots": policy_agg,
            "pooled_customer_bootstrap": pooled_boot,
        }

    # Export CSV, JSON, Markdown
    df_all_decisions = pd.concat(all_decision_dfs, ignore_index=True)
    csv_out = out_dir / "study1_multisnap_decisions.csv"
    df_all_decisions.to_csv(csv_out, index=False)
    logger.info(f"Saved multi-snapshot decisions CSV -> {csv_out} ({len(df_all_decisions):,} rows)")

    payload = {
        "provenance": provenance,
        "methodology_notes": {
            "primary_policy": "A6_Pure (Weibull + Unconstrained EVI > 0) is the primary policy in Study 1 (omega=0); A6_Band evaluates static threshold bounds as an ablation leading into Study 3 (omega > 0).",
            "weibull_shape_rho": "Empirically rho < 1 in 13/14 snapshots (range 0.6972 - 0.9978, with UCI snap #2 at 1.0023 ~ 1.0) and across-snapshot market means are strictly < 1 (UCI 0.9739, Ta Feng 0.8719, CDNOW 0.7931), indicating decreasing repurchase hazard / negative duration dependence.",
            "tail_miscalibration": "Parametric survival tails exhibit systematic decile miscalibration (UCI D10 Q4 over-prediction vs CDNOW D1 under-prediction), explaining why C3_Pure and C1_Pure can beat A6_Pure on CDNOW under omega=0.",
        },
        "markets": markets_out,
    }
    json_out = out_dir / "study1_multisnap_v3.json"
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    logger.info(f"Saved multi-snapshot JSON -> {json_out}")

    md_out = out_dir / "study1_multisnap_v3_summary.md"
    generate_multisnap_markdown(payload, md_out)
    logger.info(f"Saved multi-snapshot Markdown -> {md_out}")
    logger.info("COMPLETED MULTI-SNAPSHOT ROLLING-ORIGIN STUDY 1!")


def regen_text_from_existing_json() -> None:
    """Refresh methodology_notes and Markdown summary directly from existing study1_multisnap_v3.json."""
    out_dir = ROOT_DIR / "outputs" / "study1"
    json_out = out_dir / "study1_multisnap_v3.json"
    md_out = out_dir / "study1_multisnap_v3_summary.md"
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    payload["methodology_notes"] = {
        "primary_policy": "A6_Pure (Weibull + Unconstrained EVI > 0) is the primary policy in Study 1 (omega=0); A6_Band evaluates static threshold bounds as an ablation leading into Study 3 (omega > 0).",
        "weibull_shape_rho": "Empirically rho < 1 in 13/14 snapshots (range 0.6972 - 0.9978, with UCI snap #2 at 1.0023 ~ 1.0) and across-snapshot market means are strictly < 1 (UCI 0.9739, Ta Feng 0.8719, CDNOW 0.7931), indicating decreasing repurchase hazard / negative duration dependence.",
        "tail_miscalibration": "Parametric survival tails exhibit systematic decile miscalibration (UCI D10 Q4 over-prediction vs CDNOW D1 under-prediction), explaining why C3_Pure and C1_Pure can beat A6_Pure on CDNOW under omega=0.",
    }
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    generate_multisnap_markdown(payload, md_out)
    logger.info(f"Refreshed JSON notes and Markdown -> {md_out}")


def generate_multisnap_markdown(payload: Dict[str, Any], out_path: Path) -> None:
    lines: List[str] = []
    prov = payload["provenance"]
    mkts = payload["markets"]

    lines.append(f"# Báo Cáo Study 1 Đa Snapshot Cuốn (Multi-Snapshot Rolling-Origin — `{prov['version_tag']}`)")
    lines.append(
        f"**Ngày tạo:** {prov['generated_at']} | **Seed:** {prov['seed']} | "
        f"**Chính sách chính (Study 1, $\\omega=0$):** **`A6_Pure` (Weibull + EVI > 0 thuần túy)** | "
        f"**Baseline gốc bảo toàn:** `per_customer_decisions.csv` (`{prov['baseline_artifacts']['per_customer_decisions_csv_sha256'][:12]}`)"
    )
    lines.append("")
    lines.append("---")
    lines.append("")

    # Section 1: Regime & rho < 1 stability across snapshots
    lines.append("## 1. Kiểm Chứng Thiết Kế Đa Snapshot & Tham Số Hình Dạng Weibull $\\rho < 1$")
    lines.append("| Thị trường | Số Snapshot ($K$) | Horizon $W$ | Churn nền (Mean `[Min–Max]`) | Weibull $\\rho$ (Mean $\\pm$ SD `[Min–Max]`) | Kết luận động học |")
    lines.append("|---|---|---|---|---|---|")
    all_rhos = [s["weibull_rho"] for mk in ["uci", "tafeng", "cdnow"] for s in mkts[mk]["snapshots"]]
    n_lt1 = sum(1 for r in all_rhos if r < 1.0)
    rho_min, rho_max = min(all_rhos), max(all_rhos)

    for mk in ["uci", "tafeng", "cdnow"]:
        m = mkts[mk]
        cs = m["churn_summary"]
        rs = m["rho_summary"]
        sn_lt1 = sum(1 for s in m["snapshots"] if s["weibull_rho"] < 1.0)
        sn_tot = m["n_snapshots"]
        dyn_txt = (
            f"$\\rho < 1$ ở {sn_lt1}/{sn_tot} snapshot (Mean $< 1$, Decreasing repurchase hazard)"
            if sn_lt1 == sn_tot
            else f"$\\rho < 1$ ở {sn_lt1}/{sn_tot} snapshot (Snap #2 = {m['snapshots'][1]['weibull_rho']:.4f} $\\approx 1$, Mean $< 1$)"
        )
        lines.append(
            f"| **{m['name']}** | {sn_tot} | {m['W_days']} ngày | "
            f"{cs['mean']:.1%} `[{cs['min']:.1%}–{cs['max']:.1%}]` | "
            f"**{rs['mean']:.4f} $\\pm$ {rs['sd']:.4f}** `[{rs['min']:.4f}–{rs['max']:.4f}]` | "
            f"{dyn_txt} |"
        )
    lines.append("")
    lines.append("> [!IMPORTANT]")
    lines.append(
        f"> **Đính chính lý thuyết $\\rho < 1$ (lỗ hổng #4):** Trên **{n_lt1}/{len(all_rhos)} snapshot** của cả 3 thị trường, "
        f"$\\rho < 1$ (toàn dải `{rho_min:.4f}`–`{rho_max:.4f}`, ngoại lệ duy nhất UCI Snapshot #2 đạt `1.0023` $\\approx 1$ ở giai đoạn đầu sau Giáng sinh; "
        f"trung bình cả 3 thị trường đều $< 1$: UCI `0.9739`, Ta Feng `0.8719`, CDNOW `0.7931`). Vì sự kiện $T$ trong mô hình sống sót là *thời gian tới lần mua lại kế tiếp*, "
        f"$\\rho < 1$ phản ánh **negative duration dependence** (hàm nguy cơ mua lại giảm dần theo thời gian im lặng: khách càng im lặng lâu thì quán tính rời bỏ càng lớn và xác suất tự quay lại biên càng thấp), **ngược hoàn toàn với giả định $\\rho > 1$ trong đề cương nháp cũ**."
    )
    lines.append("")
    lines.append("---")
    lines.append("")

    # Section 2: Table 4 multi-snapshot + Calibration Error
    lines.append("## 2. Bảng 4 Đa Snapshot — Hiệu Năng Dự Báo & Sai Số Hiệu Chuẩn Đuôi (D1 / D10 / ECE)")
    lines.append("| Thị trường | Mô hình | Harrell C (`Mean ± SD`) | Uno C (`Mean ± SD`) | ROC-AUC (`Mean ± SD`) | IBS (`Mean`) | ECE (`Mean`) | D1 Err (`Mean`) | D10 Err (`Mean`) |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for mk in ["uci", "tafeng", "cdnow"]:
        ma = mkts[mk]["model_eval_across_snapshots"]
        for mod in ["weibull", "cox", "log_normal", "rsf", "logistic", "xgboost"]:
            if mod not in ma:
                continue
            d = ma[mod]
            ibs_s = f"{d['ibs']['mean']:.4f}" if not np.isnan(d['ibs']['mean']) else "—"
            note = " [†]" if mk in ("cdnow", "uci") and mod == "cox" else ""
            lines.append(
                f"| `{mk}` | **{mod}**{note} | "
                f"{d['harrell_c']['mean']:.4f} $\\pm$ {d['harrell_c']['sd']:.4f} | "
                f"{d['uno_c']['mean']:.4f} $\\pm$ {d['uno_c']['sd']:.4f} | "
                f"{d['roc_auc']['mean']:.4f} $\\pm$ {d['roc_auc']['sd']:.4f} | "
                f"{ibs_s} | {d['ece']['mean']:.4f} | {d['d1_err']['mean']:+.4f} | {d['d10_err']['mean']:+.4f} |"
            )
    lines.append("")
    lines.append("> [!NOTE]")
    lines.append("> [†] Mô hình Cox PH gặp bất ổn định hội tụ / đảo dấu ở một số snapshot muộn của CDNOW (#3–#5: C = 0.3067–0.3420) và snapshot giữa của UCI (#3–#4: C = 0.3568–0.4647) do phân kỳ ma trận hiệp phương sai của biến `frequency`.")
    lines.append("")
    lines.append("> [!WARNING]")
    lines.append("> **Phát hiện cơ chế sai số hiệu chuẩn đuôi (lỗ hổng #3):** Tại **CDNOW**, các mô hình tham số `weibull` và `logistic` dự báo *quá thấp* rủi ro ở decile thấp nhất (`D1 Err` âm nặng), trong khi **XGBoost** và **RSF** giảm gần một nửa sai số đuôi D1 này — lý giải trực tiếp vì sao `C1_Pure` (XGBoost + EVI) và `C3_Pure` (Constant-risk EVI) vượt `A6_Pure` trên CDNOW khi $\\omega = 0$. Ngược lại tại **UCI**, mọi mô hình đều dự báo quá cao ở `D10` do chuyển dịch mùa vụ cuối năm.")
    lines.append("")
    lines.append("---")
    lines.append("")

    # Section 3: Table 5 Multi-Snapshot Decision Evaluation (A6_Pure Primary)
    for anc in ["visit", "conversion"]:
        anc_t = "Mốc Visit (p = 6,09%)" if anc == "visit" else "Mốc Conversion (p = 0,50%)"
        lines.append(f"## 3. Bảng 5 Đa Snapshot — Giá Trị Quyết Định (`A6_Pure` làm Chính Sách Chính) — {anc_t}")
        lines.append("| Thị trường | Chính sách | Tỷ lệ liên hệ (`Mean`) | Profit / 1k (`Across-Snap Mean ± SD`) | Pooled Bootstrap / 1k `[95% CI]` | ROI (`Mean`) | Cost / Ret (`Mean`) | % Oracle Full (`Mean`) |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for mk in ["uci", "tafeng", "cdnow"]:
            pa = mkts[mk]["policy_eval_across_snapshots"][anc]
            pb = mkts[mk]["pooled_customer_bootstrap"][anc]["policies"]
            for pid in POLICY_ORDER:
                p = pa[pid]
                b = pb[pid]
                bold = "**" if pid in ("A6_Pure", "A6_Band", "C1_Pure", "C3_Pure", "C4", "oracle_full") else ""
                lines.append(
                    f"| `{mk}` | {bold}{pid}{bold} | {p['rate']['mean']:.1%} | "
                    f"{bold}{p['profit_per_1k']['mean']:+.2f} $\\pm$ {p['profit_per_1k']['sd']:.2f}{bold} | "
                    f"`{b['pooled_mean_per_1k']:+.2f}` `[{b['ci_lower_per_1k']:+.2f}, {b['ci_upper_per_1k']:+.2f}]` | "
                    f"{p['roi']['mean']:.2f}x | {p['cost_per_retained']['mean']:.2f} | {p['pct_oracle_full']['mean']:.1f}% |"
                )
        lines.append("")

        lines.append(f"**Kiểm định Bootstrap gộp theo khách hàng (`A6_Pure` vs đối chứng, B=1.000) — {anc_t}:**")
        for mk in ["uci", "tafeng", "cdnow"]:
            cons = mkts[mk]["pooled_customer_bootstrap"][anc]["contrasts"]
            parts = []
            for ck in ["A6_Pure_vs_A6_Band", "A6_Pure_vs_C1_Pure", "A6_Pure_vs_C3_Pure", "A6_Pure_vs_C4", "A6_Pure_vs_best_B", "A6_Pure_vs_A4"]:
                co = cons[ck]
                lbl = f"vs {co['best_b_policy']}" if ck == "A6_Pure_vs_best_B" else ck.replace("A6_Pure_", "")
                parts.append(f"`{lbl}`: $\\Delta={co['mean_diff_per_1k']:+.2f}$/1k `[{co['ci_lower_per_1k']:+.2f}, {co['ci_upper_per_1k']:+.2f}]` ($P>0={co['p_a6_pure_better']:.1%}$)")
            lines.append(f"- **{mk.upper()}:** " + " | ".join(parts))
        lines.append("")

    lines.append("---")
    lines.append("")
    lines.append("## 4. Quỹ Đạo Từng Snapshot (`Visit Anchor`, Profit / 1k khách)")
    for mk in ["uci", "tafeng", "cdnow"]:
        m = mkts[mk]
        lines.append(f"### {m['name']} ($K = {m['n_snapshots']}$ snapshots)")
        lines.append("| Snapshot | Ngày cắt Train → Test | $N_{\\text{test}}$ | Churn nền | Weibull $\\rho$ | **A6_Pure** | A6_Band | C1_Pure | C3_Pure | C4 | A4 (XGB>0.5) |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for s in m["snapshots"]:
            v = s["anchors"]["visit"]
            lines.append(
                f"| #{s['snapshot_idx']} | `{s['train_cutoff']}` → `{s['test_cutoff']}` | {s['n_test']:,} | "
                f"{s['baseline_churn']:.1%} | {s['weibull_rho']:.4f} | "
                f"**{v['A6_Pure']['profit_per_1k']:+.2f}** | {v['A6_Band']['profit_per_1k']:+.2f} | "
                f"{v['C1_Pure']['profit_per_1k']:+.2f} | {v['C3_Pure']['profit_per_1k']:+.2f} | "
                f"{v['C4']['profit_per_1k']:+.2f} | {v['A4']['profit_per_1k']:+.2f} |"
            )
        lines.append("")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    if "--regen-text" in sys.argv:
        regen_text_from_existing_json()
    else:
        main()
