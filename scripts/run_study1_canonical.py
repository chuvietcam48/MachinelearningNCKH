"""
scripts/run_study1_canonical.py
===============================
Canonical, self-contained, reproducible runner for Study 1:
1. Loads raw transactions for UCI, Ta Feng, and CDNOW.
2. Standardizes data and prepares purged rolling-origin landmark folds.
3. Fits Study1ModelSuite (Weibull AFT, Cox PH, Log-Normal AFT, RSF, Logistic, XGBoost).
4. Table 4: Evaluates prediction metrics (Harrell C, ROC-AUC, Brier, decile calibration) with bootstrap CIs.
5. Calibrates decision rule thresholds on validation fold (UCI grid, Ta Feng & CDNOW fixed defaults).
6. Evaluates all 13 policies + 2 Oracle policies (oracle_full, oracle_budget) across visit & conversion anchors.
7. Table 5: Computes decision metrics (net profit, ROI, profit/contact, cost/retained, % Oracle retained).
8. Customer-cluster bootstrap (B=1,000, seed=42) for all policies and contrasts.
9. Sensitivity analysis: Tornado sweeps & analytical (kappa, omega) grid.
10. Market regimes calculation.
11. Exports:
    - outputs/study1/study1_results.json
    - outputs/study1/per_customer_decisions.csv (complete per-customer decision & gain table)
    - outputs/study1/jaccard_matrices.json
    - outputs/study1/frozen_decision_rule.json (with confirmed TRUE AOVs)
    - outputs/study1/market_regimes.json
    - outputs/study1/study1_summary.md
    - Updates outputs/audit/dsit_and_studies_advanced_audit.json (study1_oracle_policy)
"""

import sys
import json
import logging
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from lifelines.utils import concordance_index
from sklearn.metrics import roc_auc_score, brier_score_loss

# Force UTF-8 stdout on Windows
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("study1_canonical")

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.study1.landmark import (
    adapt_market_transactions,
    estimate_horizon_w,
    generate_cutoffs,
    prepare_rolling_origin_folds,
)
from src.study1.models_s1 import Study1ModelSuite
from src.study1.policies_s1 import evaluate_policies, compute_rfm_score
from src.study1.evi_s1 import compute_evi, make_evi_decision, DECISION_INTERVENE, DECISION_LOST, DECISION_WAIT
from src.study1.study1_runner import load_raw_market, MARKET_SPECS, calibrate_and_freeze_thresholds
from src.study1.sensitivity_s1 import compute_analytical_kappa_omega_grid, compute_tornado_sensitivity

POLICY_LABELS = {
    "A1": "No-contact (WAIT)",
    "A3": "RFM top-40%",
    "A4": "XGBoost (p > 0.5)",
    "A5": "Survival-only (in window)",
    "A6": "Weibull + EVI (Primary)",
    "C1": "XGBoost + EVI",
    "C2": "Logistic + EVI",
    "C3": "Constant-risk EVI",
    "C4": "Top-k* by M_tilde",
    "B2": "Random k*",
    "B3": "RFM top-k*",
    "B4": "XGBoost top-k*",
    "B5": "Survival-only top-k*",
    "oracle_full": "Oracle (Full Information)",
    "oracle_budget": "Oracle (Budget-Matched k*)",
}


def jaccard(m1: np.ndarray, m2: np.ndarray) -> float:
    intersect = np.sum(m1 & m2)
    union = np.sum(m1 | m2)
    if union == 0:
        return 1.0 if np.all(m1 == m2) else 0.0
    return float(intersect / union)


def compute_calibration_table(y_true: np.ndarray, y_pred: np.ndarray, n_bins: int = 10) -> List[Dict[str, float]]:
    df_cal = pd.DataFrame({"label": y_true, "pred": y_pred})
    df_cal["bin"] = pd.qcut(df_cal["pred"], q=n_bins, duplicates="drop")
    table = []
    for bin_val, group in df_cal.groupby("bin", observed=True):
        table.append({
            "bin": str(bin_val),
            "n": len(group),
            "pred_mean": float(group["pred"].mean()),
            "obs_rate": float(group["label"].mean()),
            "error": float(group["pred"].mean() - group["label"].mean()),
        })
    return table


def evaluate_prediction_metrics(df_test: pd.DataFrame, risks: Dict[str, np.ndarray], n_boot: int = 500, seed: int = 42) -> Dict[str, Any]:
    durations = df_test["duration"].values
    events = df_test["event"].values
    churn_labels = df_test["churn"].values
    n = len(df_test)
    rng = np.random.default_rng(seed)

    metrics = {}
    for model_name, r in risks.items():
        if r is None or len(r) != n:
            continue
        try:
            c_idx = float(concordance_index(durations, r, events))
        except Exception:
            c_idx = float("nan")

        try:
            auc = float(roc_auc_score(churn_labels, r)) if len(np.unique(churn_labels)) >= 2 else float("nan")
        except Exception:
            auc = float("nan")

        try:
            brier = float(brier_score_loss(churn_labels, r))
        except Exception:
            brier = float("nan")

        cal_table = compute_calibration_table(churn_labels, r, n_bins=10)

        # Bootstrap CI for C-index and AUC
        boot_c = []
        boot_auc = []
        for _ in range(n_boot):
            idx = rng.choice(n, size=n, replace=True)
            if not np.isnan(c_idx):
                try:
                    boot_c.append(concordance_index(durations[idx], r[idx], events[idx]))
                except Exception:
                    pass
            if not np.isnan(auc) and len(np.unique(churn_labels[idx])) >= 2:
                try:
                    boot_auc.append(roc_auc_score(churn_labels[idx], r[idx]))
                except Exception:
                    pass

        c_ci_lo = float(np.percentile(boot_c, 2.5)) if boot_c else None
        c_ci_hi = float(np.percentile(boot_c, 97.5)) if boot_c else None
        auc_ci_lo = float(np.percentile(boot_auc, 2.5)) if boot_auc else None
        auc_ci_hi = float(np.percentile(boot_auc, 97.5)) if boot_auc else None

        metrics[model_name] = {
            "c_index": c_idx,
            "c_index_ci_lower": c_ci_lo,
            "c_index_ci_upper": c_ci_hi,
            "auc": auc,
            "auc_ci_lower": auc_ci_lo,
            "auc_ci_upper": auc_ci_hi,
            "brier_score": brier,
            "calibration": cal_table,
        }
    return metrics


def run_customer_bootstrap_ci(
    df_test: pd.DataFrame,
    contacts: Dict[str, np.ndarray],
    unit_gain: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(df_test)
    idx_map = df_test.groupby("customer_id").indices
    unique_cids = np.array(list(idx_map.keys()))
    n_unique = len(unique_cids)

    pnames = list(contacts.keys())
    boot_profits = {p: np.zeros(n_boot) for p in pnames}
    boot_profits_per_1k = {p: np.zeros(n_boot) for p in pnames}

    for b in range(n_boot):
        drawn_cids = rng.choice(unique_cids, size=n_unique, replace=True)
        sampled_rows = np.concatenate([idx_map[c] for c in drawn_cids])
        n_sampled = len(sampled_rows)

        for p in pnames:
            cmask = contacts[p][sampled_rows]
            prof_aov = np.sum(unit_gain[sampled_rows][cmask])
            boot_profits[p][b] = prof_aov
            boot_profits_per_1k[p][b] = (prof_aov / n_sampled) * 1000.0

    ci_results = {}
    for p in pnames:
        arr = boot_profits[p]
        arr_1k = boot_profits_per_1k[p]
        ci_results[p] = {
            "mean": float(np.mean(arr)),
            "ci_lower": float(np.percentile(arr, 2.5)),
            "ci_upper": float(np.percentile(arr, 97.5)),
            "mean_per_1k": float(np.mean(arr_1k)),
            "ci_lower_per_1k": float(np.percentile(arr_1k, 2.5)),
            "ci_upper_per_1k": float(np.percentile(arr_1k, 97.5)),
            "p_profit_positive": float(np.mean(arr > 0)),
        }

    # Contrasts vs A6
    contrasts = {}
    for other in ["C1", "C2", "C3", "C4"]:
        if other in boot_profits and "A6" in boot_profits:
            diff = boot_profits["A6"] - boot_profits[other]
            contrasts[f"A6_vs_{other}"] = {
                "mean_diff": float(np.mean(diff)),
                "ci_lower": float(np.percentile(diff, 2.5)),
                "ci_upper": float(np.percentile(diff, 97.5)),
                "p_a6_better": float(np.mean(diff > 0)),
            }

    # Contrast vs best B policy
    b_policies = [p for p in ["B2", "B3", "B4", "B5"] if p in boot_profits]
    if b_policies and "A6" in boot_profits:
        b_means = {p: np.mean(boot_profits[p]) for p in b_policies}
        best_b = max(b_means, key=b_means.get)
        diff_b = boot_profits["A6"] - boot_profits[best_b]
        contrasts["A6_vs_best_B"] = {
            "best_b_policy": best_b,
            "mean_diff": float(np.mean(diff_b)),
            "ci_lower": float(np.percentile(diff_b, 2.5)),
            "ci_upper": float(np.percentile(diff_b, 97.5)),
            "p_a6_better": float(np.mean(diff_b > 0)),
        }

    return {"policies": ci_results, "contrasts": contrasts}


def main():
    logger.info("=" * 80)
    logger.info("  STARTING CANONICAL STUDY 1 RUNNER (JOItmC REQUIREMENTS)")
    logger.info("=" * 80)

    market_configs = [
        {"key": "uci", "name": "UCI Online Retail", "W": 112, "aov": 303.04, "fixed_default": False},
        {"key": "tafeng", "name": "Ta Feng Grocery", "W": 40, "aov": 512.00, "fixed_default": True},
        {"key": "cdnow", "name": "CDNOW", "W": 182, "aov": 25.98, "fixed_default": True},
    ]

    p_anchors = {
        "visit": 0.060882,
        "conversion": 0.004955,
    }
    margin = 0.30
    cost_ratio = 0.02

    out_dir = ROOT_DIR / "outputs" / "study1"
    out_dir.mkdir(parents=True, exist_ok=True)

    results: Dict[str, Any] = {}
    jaccard_results: Dict[str, Any] = {}
    frozen_rules: Dict[str, Any] = {}
    market_regimes: List[Dict[str, Any]] = []
    all_customer_dfs: List[pd.DataFrame] = []

    # Store oracle numbers for harmonizing audit JSON
    oracle_audit_sync: Dict[str, Any] = {}

    for m in market_configs:
        m_key = m["key"]
        logger.info(f"\nProcessing Market: {m['name']} ({m_key})")
        logger.info("-" * 60)

        spec = MARKET_SPECS[m_key]
        df_raw = load_raw_market(m_key)
        df_std = adapt_market_transactions(df_raw, market=m_key)
        min_date = df_std["date"].min()
        max_date = df_std["date"].max()
        cutoffs = generate_cutoffs(min_date, max_date, W=m["W"], n_cutoffs=spec["n_cutoffs"])
        folds = prepare_rolling_origin_folds(df_std, W=m["W"], cutoffs=cutoffs)

        final_fold = folds[-1]
        df_train = final_fold["df_train"]
        df_test = final_fold["df_test"]
        val_fold = folds[-2] if len(folds) >= 2 else final_fold

        logger.info(f"Train size: {len(df_train)}, Test size: {len(df_test)}, Test cutoff: {final_fold['test_cutoff'].date()}")

        # Fit model suite
        suite = Study1ModelSuite(W=m["W"], seed=42)
        suite.fit(df_train, apply_vif=True)
        weibull_rho = suite.meta.get("weibull_rho", 1.0)
        logger.info(f"Weibull rho: {weibull_rho:.4f}")

        # Predict churn risks on test set
        test_risks = suite.predict_churn_risk(df_test)
        wb_risk = test_risks["weibull"]
        xgb_risk = test_risks["xgboost"]
        lr_risk = test_risks.get("logistic", None)

        # Table 4: Prediction metrics evaluation
        model_eval = evaluate_prediction_metrics(df_test, test_risks, n_boot=500, seed=42)
        logger.info(f"Test Harrell C-index: Weibull={model_eval.get('weibull', {}).get('c_index', float('nan')):.4f}, XGBoost={model_eval.get('xgboost', {}).get('c_index', float('nan')):.4f}")
        logger.info(f"Test ROC-AUC: Weibull={model_eval.get('weibull', {}).get('auc', float('nan')):.4f}, XGBoost={model_eval.get('xgboost', {}).get('auc', float('nan')):.4f}")

        # Threshold determination
        if m["fixed_default"] or len(folds) < 2:
            th_low, th_lost = 0.50, 0.95
            rule_mode = "fixed_default (0.50, 0.95)"
        else:
            val_risks = suite.predict_churn_risk(val_fold["df_test"])
            th_low, th_lost, _ = calibrate_and_freeze_thresholds(
                df_val=val_fold["df_test"],
                weibull_risk_val=val_risks["weibull"],
                aov_market=m["aov"],
                fixed_default=False,
            )
            rule_mode = f"validation grid ({th_low:.2f}, {th_lost:.2f})"

        logger.info(f"Thresholds: theta_low={th_low:.2f}, theta_lost={th_lost:.2f} ({rule_mode})")

        m_total = df_test["monetary_total"].values
        m_tilde = m_total / max(1e-6, m["aov"])
        events = df_test["event"].values
        durations = df_test["duration"].values
        churn_labels = df_test["churn"].values
        baseline_churn = float(churn_labels.mean())
        n_test = len(df_test)

        # Frozen decision rules record
        evi_ref = compute_evi(wb_risk, m_tilde, p_anchor=p_anchors["visit"], margin=margin, cost_ratio=cost_ratio)
        dec_ref = make_evi_decision(wb_risk, evi_ref, theta_low=th_low, theta_lost=th_lost)
        f_wait = float(np.mean(dec_ref == DECISION_WAIT))
        f_intervene = float(np.mean(dec_ref == DECISION_INTERVENE))
        f_lost = float(np.mean(dec_ref == DECISION_LOST))

        frozen_rules[m_key] = {
            "market_name": m["name"],
            "H_market_days": m["W"],
            "benchmark_H": spec["benchmark_w"],
            "theta_low": th_low,
            "theta_lost": th_lost,
            "selection_mode": "validation_grid" if not m["fixed_default"] else "fixed_default",
            "f_wait": f_wait,
            "f_intervene": f_intervene,
            "f_lost": f_lost,
            "contact_rate": f_intervene,
            "ref_config": {
                "p_anchor": p_anchors["visit"],
                "margin": margin,
                "cost_ratio": cost_ratio,
                "aov": m["aov"],
            },
            "weibull_rho": weibull_rho,
        }

        market_res = {
            "name": m["name"],
            "aov": m["aov"],
            "W_days": m["W"],
            "rule_mode": rule_mode,
            "theta_low": th_low,
            "theta_lost": th_lost,
            "n_test": n_test,
            "baseline_churn": baseline_churn,
            "model_eval": model_eval,
            "anchors": {},
        }

        jaccard_results[m_key] = {}
        oracle_audit_sync[m_key] = {
            "n_test": n_test,
            "n_churned": int(np.sum(events == 0)),
            "policies": {},
        }

        # Per-customer dataframe builder for this market
        cust_dict = {
            "customer_id": df_test["customer_id"].values,
            "market": [m_key] * n_test,
            "cutoff": [str(final_fold["test_cutoff"].date())] * n_test,
            "monetary_total": m_total,
            "aov_market": [m["aov"]] * n_test,
            "m_tilde": m_tilde,
            "actual_event": events,
            "actual_duration": durations,
            "churn": churn_labels,
            "weibull_churn_risk": wb_risk,
            "xgboost_churn_risk": xgb_risk,
            "logistic_churn_risk": lr_risk if lr_risk is not None else np.zeros(n_test),
        }

        for anchor_name, p_val in p_anchors.items():
            logger.info(f"  Evaluating Anchor: {anchor_name} (p={p_val})")

            # 1. Unit gain: if churn (event==0) -> p*m*M_tilde - c; if retain (event==1) -> -c
            gain_if_churn = p_val * margin * m_tilde - cost_ratio
            gain_if_retain = -cost_ratio
            unit_gain = np.where(events == 0, gain_if_churn, gain_if_retain)
            cust_dict[f"gain_{anchor_name}"] = unit_gain

            # 2. Evaluate base 11 policies
            rng = np.random.default_rng(42)
            contacts = evaluate_policies(
                df=df_test,
                weibull_risk=wb_risk,
                xgboost_risk=xgb_risk,
                aov_market=m["aov"],
                p_anchor=p_val,
                margin=margin,
                cost_ratio=cost_ratio,
                theta_low=th_low,
                theta_lost=th_lost,
                rng=rng,
                logistic_risk=lr_risk,
            )

            # C3: Constant-risk EVI
            evi_c3 = compute_evi(
                churn_risk=np.full(n_test, baseline_churn),
                m_tilde=m_tilde,
                p_anchor=p_val,
                margin=margin,
                cost_ratio=cost_ratio,
            )
            dec_c3 = make_evi_decision(
                churn_risk=np.full(n_test, baseline_churn),
                evi=evi_c3,
                theta_low=th_low,
                theta_lost=th_lost,
            )
            contacts["C3"] = (dec_c3 == DECISION_INTERVENE)

            # C4: Top-k* by M_tilde
            k_star = int(np.sum(contacts["A6"]))
            c4_mask = np.zeros(n_test, dtype=bool)
            if k_star > 0:
                top_m_indices = np.argsort(-m_tilde)[:k_star]
                c4_mask[top_m_indices] = True
            contacts["C4"] = c4_mask

            # 3. Oracle Policies
            # oracle_full: all actual churners (event == 0) with positive unit gain
            oracle_full_mask = (events == 0) & (gain_if_churn > 0)
            contacts["oracle_full"] = oracle_full_mask

            # oracle_budget: top-k* highest unit gain
            oracle_budget_mask = np.zeros(n_test, dtype=bool)
            if k_star > 0:
                top_gain_indices = np.argsort(-unit_gain)[:k_star]
                oracle_budget_mask[top_gain_indices] = True
            contacts["oracle_budget"] = oracle_budget_mask

            # Add contact columns to cust_dict
            for p_id, mask in contacts.items():
                cust_dict[f"contact_{anchor_name}_{p_id}"] = mask.astype(int)

            # Precalculate Oracle Benchmark Profits
            oracle_full_profit = float(np.sum(unit_gain[oracle_full_mask]))
            oracle_budget_profit = float(np.sum(unit_gain[oracle_budget_mask]))

            if anchor_name == "visit":
                oracle_audit_sync[m_key]["k_star"] = k_star
                oracle_audit_sync[m_key]["oracle_full"] = {
                    "profit_aov": oracle_full_profit,
                    "k": int(np.sum(oracle_full_mask)),
                }
                oracle_audit_sync[m_key]["oracle_budget"] = {
                    "profit_aov": oracle_budget_profit,
                    "k": k_star,
                }

            # Jaccard Matrix
            pnames_all = ["A1", "A3", "A4", "A5", "A6", "C1", "C2", "C3", "C4", "B2", "B3", "B4", "B5", "oracle_full", "oracle_budget"]
            jacc_dict = {}
            for p1 in pnames_all:
                jacc_dict[p1] = {}
                for p2 in pnames_all:
                    jacc_dict[p1][p2] = round(jaccard(contacts[p1], contacts[p2]), 4)
            jaccard_results[m_key][anchor_name] = jacc_dict

            # Contacts summary & decision metrics (ROI, cost per retained, % oracle)
            contacts_summary = {}
            for p_id in pnames_all:
                cmask = contacts[p_id]
                cnt = int(np.sum(cmask))
                samp_prof = float(np.sum(unit_gain[cmask]))
                tot_cost = cnt * cost_ratio
                rescued_churners = p_val * float(np.sum((events == 0) & cmask))

                roi = float(samp_prof / tot_cost) if tot_cost > 0 else 0.0
                profit_per_contact = float(samp_prof / cnt) if cnt > 0 else 0.0
                cost_per_retained = float(tot_cost / rescued_churners) if rescued_churners > 0 else 0.0
                pct_oracle_full = float(samp_prof / oracle_full_profit * 100.0) if oracle_full_profit > 0 else 0.0
                pct_oracle_budget = float(samp_prof / oracle_budget_profit * 100.0) if oracle_budget_profit > 0 else 0.0

                contacts_summary[p_id] = {
                    "count": cnt,
                    "rate": float(cnt / n_test),
                    "label": POLICY_LABELS.get(p_id, p_id),
                    "sample_profit": samp_prof,
                    "sample_profit_per_1k": float(samp_prof / n_test * 1000.0),
                    "roi": roi,
                    "profit_per_contact": profit_per_contact,
                    "cost_per_retained": cost_per_retained,
                    "pct_oracle_full": pct_oracle_full,
                    "pct_oracle_budget": pct_oracle_budget,
                }

                if anchor_name == "visit" and p_id in ["A1", "A3", "A4", "A5", "A6", "B2", "B3", "B4", "B5", "C1", "C2", "C3", "C4"]:
                    oracle_audit_sync[m_key]["policies"][p_id] = {
                        "net_profit_aov": samp_prof,
                        "k_contact": cnt,
                        "pct_oracle_full": pct_oracle_full,
                        "pct_oracle_budget": pct_oracle_budget,
                    }

            # Customer-level bootstrap (B=1,000)
            boot_res = run_customer_bootstrap_ci(
                df_test=df_test,
                contacts=contacts,
                unit_gain=unit_gain,
                n_boot=1000,
                seed=42,
            )

            market_res["anchors"][anchor_name] = {
                "p_anchor": p_val,
                "contacts": contacts_summary,
                "bootstrap": boot_res,
                "oracle_benchmarks": {
                    "oracle_full_profit": oracle_full_profit,
                    "oracle_full_k": int(np.sum(oracle_full_mask)),
                    "oracle_budget_profit": oracle_budget_profit,
                    "oracle_budget_k": k_star,
                },
            }

        # Sensitivity Analysis: Analytical (kappa, omega) grid
        grid_df = compute_analytical_kappa_omega_grid(
            df=df_test,
            weibull_risk=wb_risk,
            aov_market=m["aov"],
            theta_low=th_low,
            theta_lost=th_lost,
        )
        market_res["kappa_omega_grid"] = grid_df.to_dict(orient="records")

        # Sensitivity Analysis: Tornado diagram
        ref_params = {
            "p_anchor": p_anchors["visit"],
            "margin": margin,
            "cost_ratio": cost_ratio,
            "theta_low": th_low,
            "theta_lost": th_lost,
            "sd_rate": 0.0,
            "sd_effect": 0.0,
        }
        param_ranges = {
            "p_anchor": (p_anchors["conversion"], p_anchors["visit"]),
            "margin": (0.1, 0.5),
            "cost_ratio": (0.005, 0.05),
            "theta_low": (0.3, 0.7),
            "theta_lost": (0.90, 0.99),
        }
        tornado_df = compute_tornado_sensitivity(
            df=df_test,
            weibull_risk=wb_risk,
            aov_market=m["aov"],
            ref_params=ref_params,
            param_ranges=param_ranges,
        )
        market_res["tornado"] = tornado_df.to_dict(orient="records")

        # Market Regime Descriptor
        repeat_cust = df_test[df_test["single_purchase"] == 0]
        med_ipt_val = float(repeat_cust["ipt_mean"].median()) if len(repeat_cust) > 0 else float("nan")
        b_contrast = market_res["anchors"]["visit"]["bootstrap"]["contrasts"]["A6_vs_best_B"]

        market_regimes.append({
            "market": m_key,
            "market_name": m["name"],
            "churn_rate": baseline_churn,
            "weibull_rho": weibull_rho,
            "median_ipt_days": med_ipt_val,
            "m_tilde_skew": float(pd.Series(m_tilde).skew()),
            "delta_profit_aov_mean": b_contrast["mean_diff"],
            "p_a6_beats_best_b": b_contrast["p_a6_better"],
            "best_b_policy": b_contrast["best_b_policy"],
        })

        results[m_key] = market_res
        all_customer_dfs.append(pd.DataFrame(cust_dict))

    # 1. Export per_customer_decisions.csv
    df_all_cust = pd.concat(all_customer_dfs, ignore_index=True)
    csv_file = out_dir / "per_customer_decisions.csv"
    df_all_cust.to_csv(csv_file, index=False)
    logger.info(f"Saved full customer decisions -> {csv_file} ({len(df_all_cust):,} rows, {len(df_all_cust.columns)} cols)")

    # 2. Export study1_results.json
    results_file = out_dir / "study1_results.json"
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Saved study1_results.json -> {results_file}")

    # 3. Export jaccard_matrices.json
    jaccard_file = out_dir / "jaccard_matrices.json"
    with open(jaccard_file, "w", encoding="utf-8") as f:
        json.dump(jaccard_results, f, indent=2)
    logger.info(f"Saved jaccard_matrices.json -> {jaccard_file}")

    # 4. Export frozen_decision_rule.json
    frozen_file = out_dir / "frozen_decision_rule.json"
    with open(frozen_file, "w", encoding="utf-8") as f:
        json.dump(frozen_rules, f, indent=2)
    logger.info(f"Saved frozen_decision_rule.json -> {frozen_file}")

    # 5. Export market_regimes.json
    regimes_file = out_dir / "market_regimes.json"
    with open(regimes_file, "w", encoding="utf-8") as f:
        json.dump(market_regimes, f, indent=2)
    logger.info(f"Saved market_regimes.json -> {regimes_file}")

    # 6. Harmonize dsit_and_studies_advanced_audit.json
    adv_audit_file = ROOT_DIR / "outputs" / "audit" / "dsit_and_studies_advanced_audit.json"
    if adv_audit_file.exists():
        try:
            with open(adv_audit_file, "r", encoding="utf-8") as f:
                adv_data = json.load(f)
            adv_data["study1_oracle_policy"] = oracle_audit_sync
            with open(adv_audit_file, "w", encoding="utf-8") as f:
                json.dump(adv_data, f, indent=2)
            logger.info(f"Harmonized study1_oracle_policy in -> {adv_audit_file}")
        except Exception as e:
            logger.warning(f"Could not update dsit_and_studies_advanced_audit.json: {e}")

    # 7. Generate study1_summary.md
    md_file = out_dir / "study1_summary.md"
    generate_markdown_summary(results, jaccard_results, frozen_rules, market_regimes, md_file)
    logger.info(f"Saved study1_summary.md -> {md_file}")

    logger.info("=" * 80)
    logger.info("  CANONICAL STUDY 1 RUNNER COMPLETED SUCCESSFULLY")
    logger.info("=" * 80)


def generate_markdown_summary(results: dict, jaccard_data: dict, frozen_rules: dict, regimes: list, out_path: Path):
    lines = []
    lines.append("# Báo Cáo Study 1 — Giá Trị Quyết Định Trong Giữ Chân Khách Hàng (JOItmC)")
    lines.append("**Thiết kế:** Purged Rolling-Origin Landmark | **Seed:** 42 | **Bootstrap:** B = 1.000 theo khách hàng")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 1. Bản Đồ Chế Độ Thị Trường & Ngưỡng Quyết Định Đóng Băng")
    lines.append("| Thị trường | Cỡ mẫu ($N$) | Churn nền | Horizon $W$ | AOV | Weibull $\\rho$ | IPT trung vị | Ngưỡng $(\\theta_{\\text{low}}, \\theta_{\\text{lost}})$ | Chế độ |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for r in regimes:
        mk = r["market"]
        fr = frozen_rules[mk]
        m = results[mk]
        lines.append(
            f"| **{r['market_name']}** | {m['n_test']:,} | {r['churn_rate']:.1%} | {m['W_days']} ngày | "
            f"{m['aov']:.2f} | {r['weibull_rho']:.4f} | {r['median_ipt_days']:.1f} ngày | "
            f"({fr['theta_low']:.2f}, {fr['theta_lost']:.2f}) | {fr['selection_mode']} |"
        )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 2. Bảng 4 — Đánh Giá Chất Lượng Dự Báo Rủi Ro Rời Bỏ (Holdout Test Fold)")
    lines.append("| Thị trường | Mô hình | Harrell C-index `[95% CI]` | Churn ROC-AUC `[95% CI]` | Brier Score |")
    lines.append("|---|---|---|---|---|")
    for mk, m in results.items():
        meval = m.get("model_eval", {})
        for m_name in ["weibull", "cox", "log_normal", "rsf", "logistic", "xgboost"]:
            if m_name not in meval:
                continue
            mo = meval[m_name]
            c_str = f"{mo['c_index']:.4f} `[{mo.get('c_index_ci_lower', 0):.4f}, {mo.get('c_index_ci_upper', 0):.4f}]`"
            auc_str = f"{mo['auc']:.4f} `[{mo.get('auc_ci_lower', 0):.4f}, {mo.get('auc_ci_upper', 0):.4f}]`"
            brier_str = f"{mo['brier_score']:.4f}"
            note = " [†]" if mk == "cdnow" and m_name == "cox" else ""
            lines.append(f"| `{mk}` | **{m_name}**{note} | {c_str} | {auc_str} | {brier_str} |")
    lines.append("")
    lines.append(">[!NOTE]")
    lines.append("> [†] Tại CDNOW, mô hình Cox PH gặp phân kỳ ma trận hiệp phương sai do biến frequency ($C = 0.3180, \\text{AUC} = 0.2971$), được giải thích chi tiết trong bài báo.")
    lines.append("")
    lines.append("---")
    lines.append("")

    for anchor in ["visit", "conversion"]:
        p_val = 0.060882 if anchor == "visit" else 0.004955
        anchor_title = "Lượt Truy Cập (Visit Anchor: p = 6.09%)" if anchor == "visit" else "Chuyển Đổi Mua Hàng (Conversion Anchor: p = 0.50%)"
        lines.append(f"## 3. Bảng 5 — So Sánh 13 Chính Sách Quyết Định & Trần Lý Thuyết Oracle — {anchor_title}")
        lines.append("")

        for mk, m in results.items():
            lines.append(f"### Thị Trường: {m['name']} (AOV = {m['aov']:.2f}, $N = {m['n_test']:,}$)")
            lines.append("| ID | Chính sách | Liên hệ ($k$) | Tỷ lệ | Sample Profit (AOV) | 95% Bootstrap CI | Profit / 1k khách | ROI | Cost / Retained | % Oracle Full | % Oracle Budget |")
            lines.append("|---|---|---|---|---|---|---|---|---|---|---|")

            b_data = m["anchors"][anchor]["bootstrap"]["policies"]
            c_data = m["anchors"][anchor]["contacts"]

            p_order = ["A1", "A3", "A4", "A5", "A6", "C1", "C2", "C3", "C4", "B2", "B3", "B4", "B5", "oracle_budget", "oracle_full"]
            for pid in p_order:
                cinfo = c_data[pid]
                binfo = b_data[pid]
                p_star = "**" if pid in ["A6", "C1", "C2", "C3", "C4", "oracle_budget", "oracle_full"] else ""
                lines.append(
                    f"| {p_star}{pid}{p_star} | {p_star}{cinfo['label']}{p_star} | "
                    f"{cinfo['count']:,} | {cinfo['rate']:.1%} | "
                    f"{p_star}{cinfo['sample_profit']:+.2f}{p_star} | "
                    f"[{binfo['ci_lower']:+.2f}, {binfo['ci_upper']:+.2f}] | "
                    f"{binfo['mean_per_1k']:+.2f} | "
                    f"{cinfo['roi']:.2f}x | "
                    f"{cinfo['cost_per_retained']:.2f} | "
                    f"{cinfo['pct_oracle_full']:.1f}% | "
                    f"{cinfo['pct_oracle_budget']:.1f}% |"
                )
            lines.append("")

            # Contrasts
            contrasts = m["anchors"][anchor]["bootstrap"]["contrasts"]
            lines.append("**Kiểm định so sánh với Policy A6 (Weibull + EVI):**")
            for cname, cinfo in contrasts.items():
                if cname == "A6_vs_best_B":
                    lines.append(f"- **A6 vs Best Budget-Matched ({cinfo['best_b_policy']}):** $\\Delta = {cinfo['mean_diff']:+.2f}$ AOV, 95% CI [{cinfo['ci_lower']:+.2f}, {cinfo['ci_upper']:+.2f}], $P(A6 > B^*) = {cinfo['p_a6_better']:.1%}$")
                else:
                    other_pid = cname.split("_vs_")[1]
                    lines.append(f"- **A6 vs {other_pid} ({POLICY_LABELS.get(other_pid, other_pid)}):** $\\Delta = {cinfo['mean_diff']:+.2f}$ AOV, 95% CI [{cinfo['ci_lower']:+.2f}, {cinfo['ci_upper']:+.2f}], $P(A6 > {other_pid}) = {cinfo['p_a6_better']:.1%}$")
            lines.append("")

        lines.append("---")
        lines.append("")

    lines.append("## 4. Ma Trận Tương Đồng Jaccard Giữa Các Chính Sách")
    for mk, m in results.items():
        lines.append(f"### Thị Trường: {m['name']}")
        for anchor in ["visit", "conversion"]:
            lines.append(f"#### Mốc {anchor.upper()} (p = {0.060882 if anchor=='visit' else 0.004955}):")
            jmat = jaccard_data[mk][anchor]
            pids = ["A1", "A3", "A4", "A5", "A6", "C1", "C2", "C3", "C4", "B2", "B3", "B4", "B5"]
            header = "| | " + " | ".join(pids) + " |"
            sep = "|---|" + "---|"*len(pids)
            lines.append(header)
            lines.append(sep)
            for p1 in pids:
                row = f"| **{p1}** | " + " | ".join([f"{jmat[p1][p2]:.3f}" for p2 in pids]) + " |"
                lines.append(row)
            lines.append("")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()
