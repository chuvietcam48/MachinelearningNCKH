"""
scripts/run_study1_appendix_v2.py
================================
Version-tagged Supplemental Analysis & Reconciliation Runner for Study 1 (v2_appendix).
Strictly preserves baseline artifacts (`outputs/study1/per_customer_decisions.csv` and
`outputs/study1/study1_results.json`, seed=42) untouched while generating:
  1. Unconstrained EVI (`A6-Pure`, `C1-Pure`, `C2-Pure`, `C3-Pure`) vs Frozen Baseline (`A6-Baseline`)
     & Regime-Adaptive Grid Search (`A6-Adaptive` via rolling/OOF validation on train snapshots).
  2. Tornado sensitivity recomputed on REALIZED Out-of-Sample Profit in normalized AOV and AOV/1k units
     (reconciling expected-vs-realized and raw-currency discrepancies).
  3. Explicit UCI `theta_lost` invariance documentation (max Weibull risk = 0.8662 < 0.90).
  4. Micro-level mechanism diagnostics for Ta Feng (`theta_low=0.50`) and CDNOW (`theta_lost=0.95` &
     high-M_tilde active customer under-prediction).
  5. Exports:
     - `outputs/study1/study1_appendix_v2.json`
     - `outputs/study1/study1_appendix_v2_summary.md`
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
from sklearn.model_selection import KFold

# UTF-8 stdout on Windows
if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("study1_appendix_v2")

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.study1.landmark import adapt_market_transactions, generate_cutoffs, prepare_rolling_origin_folds
from src.study1.models_s1 import Study1ModelSuite
from src.study1.study1_runner import load_raw_market, MARKET_SPECS
from src.study1.evi_s1 import compute_evi, make_evi_decision, DECISION_INTERVENE
from src.study1.sensitivity_s1 import compute_tornado_realized_sensitivity

VERSION_TAG = "v2_appendix_2026-12-05"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def jaccard(m1: np.ndarray, m2: np.ndarray) -> float:
    inter = np.sum(m1 & m2)
    union = np.sum(m1 | m2)
    if union == 0:
        return 1.0 if np.all(m1 == m2) else 0.0
    return float(inter / union)


def run_customer_bootstrap_ci(
    df_m: pd.DataFrame,
    contacts: Dict[str, np.ndarray],
    unit_gain: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Customer cluster bootstrap matching canonical runner (seed=42, B=1000)."""
    rng = np.random.default_rng(seed)
    idx_map = df_m.groupby("customer_id").indices
    unique_cids = np.array(list(idx_map.keys()))
    n_unique = len(unique_cids)

    pnames = list(contacts.keys())
    boot_profits = {p: np.zeros(n_boot) for p in pnames}
    boot_profits_1k = {p: np.zeros(n_boot) for p in pnames}

    for b in range(n_boot):
        drawn = rng.choice(unique_cids, size=n_unique, replace=True)
        rows = np.concatenate([idx_map[c] for c in drawn])
        n_samp = len(rows)
        for p in pnames:
            cmask = contacts[p][rows]
            prof = float(np.sum(unit_gain[rows][cmask]))
            boot_profits[p][b] = prof
            boot_profits_1k[p][b] = (prof / n_samp) * 1000.0

    pol_res = {}
    for p in pnames:
        arr = boot_profits[p]
        arr1k = boot_profits_1k[p]
        pol_res[p] = {
            "mean": float(np.mean(arr)),
            "ci_lower": float(np.percentile(arr, 2.5)),
            "ci_upper": float(np.percentile(arr, 97.5)),
            "mean_per_1k": float(np.mean(arr1k)),
            "ci_lower_per_1k": float(np.percentile(arr1k, 2.5)),
            "ci_upper_per_1k": float(np.percentile(arr1k, 97.5)),
            "p_profit_positive": float(np.mean(arr > 0)),
        }

    contrast_pairs = [
        ("A6_Pure", "A6_Baseline"),
        ("A6_Adaptive", "A6_Baseline"),
        ("A6_Pure", "A6_Adaptive"),
        ("A6_Pure", "C1_Pure"),
        ("A6_Pure", "C2_Pure"),
        ("A6_Pure", "C3_Pure"),
        ("A6_Pure", "C4"),
        ("C1_Pure", "C3_Pure"),
    ]
    contrasts = {}
    for p1, p2 in contrast_pairs:
        if p1 in boot_profits and p2 in boot_profits:
            diff = boot_profits[p1] - boot_profits[p2]
            contrasts[f"{p1}_vs_{p2}"] = {
                "mean_diff": float(np.mean(diff)),
                "ci_lower": float(np.percentile(diff, 2.5)),
                "ci_upper": float(np.percentile(diff, 97.5)),
                "p_first_better": float(np.mean(diff > 0)),
            }

    b_policies = [p for p in ["B2", "B3", "B4", "B5"] if p in boot_profits]
    if b_policies and "A6_Pure" in boot_profits:
        best_b = max(b_policies, key=lambda p: np.mean(boot_profits[p]))
        diff_b = boot_profits["A6_Pure"] - boot_profits[best_b]
        contrasts["A6_Pure_vs_best_B"] = {
            "best_b_policy": best_b,
            "mean_diff": float(np.mean(diff_b)),
            "ci_lower": float(np.percentile(diff_b, 2.5)),
            "ci_upper": float(np.percentile(diff_b, 97.5)),
            "p_first_better": float(np.mean(diff_b > 0)),
        }

    return {"policies": pol_res, "contrasts": contrasts}


def run_validation_grid_search(
    market_configs: List[Dict[str, Any]],
    p_ref: float = 0.060882,
    margin: float = 0.30,
    cost_ratio: float = 0.02,
) -> Dict[str, Any]:
    """Run zero-leakage validation grid search on rolling validation fold (UCI)
    or 5-fold out-of-fold predictions on df_train (Ta Feng, CDNOW).
    """
    theta_low_grid = [0.00, 0.10, 0.20, 0.30, 0.40, 0.50, 0.70]
    theta_lost_grid = [0.90, 0.95, 0.99, 1.00]
    grid_out = {}

    for m in market_configs:
        mk = m["key"]
        spec = MARKET_SPECS[mk]
        df_raw = load_raw_market(mk)
        df_std = adapt_market_transactions(df_raw, market=mk)
        cutoffs = generate_cutoffs(df_std["date"].min(), df_std["date"].max(), W=m["W"], n_cutoffs=spec["n_cutoffs"])
        folds = prepare_rolling_origin_folds(df_std, W=m["W"], cutoffs=cutoffs)
        final_fold = folds[-1]

        if len(folds) >= 2:
            val_fold = folds[-2]
            df_val = val_fold["df_test"].reset_index(drop=True)
            suite_val = Study1ModelSuite(W=m["W"], seed=42)
            suite_val.fit(val_fold["df_train"], apply_vif=True)
            val_risks = suite_val.predict_churn_risk(df_val)["weibull"]
            val_mode = "rolling_validation_fold"
            val_cutoff = str(val_fold["test_cutoff"].date())
        else:
            df_train = final_fold["df_train"].reset_index(drop=True)
            kf = KFold(n_splits=5, shuffle=True, random_state=42)
            val_risks = np.zeros(len(df_train))
            for tr_idx, va_idx in kf.split(df_train):
                s_cv = Study1ModelSuite(W=m["W"], seed=42)
                s_cv.fit(df_train.iloc[tr_idx], apply_vif=True)
                val_risks[va_idx] = s_cv.predict_churn_risk(df_train.iloc[va_idx])["weibull"]
            df_val = df_train
            val_mode = "5fold_oof_train_snapshot"
            val_cutoff = str(final_fold["train_cutoffs"][0].date())

        mt_val = df_val["monetary_total"].values / m["aov"]
        ev_val = df_val["event"].values
        gain_val = np.where(ev_val == 0, p_ref * margin * mt_val - cost_ratio, -cost_ratio)
        evi_val = compute_evi(val_risks, mt_val, p_anchor=p_ref, margin=margin, cost_ratio=cost_ratio)

        grid_rows = []
        best_real = -1e18
        best_pair_real = (0.0, 1.0)
        best_exp = -1e18
        best_pair_exp = (0.0, 1.0)

        for tl in theta_low_grid:
            for th in theta_lost_grid:
                if tl >= th:
                    continue
                dec = make_evi_decision(val_risks, evi_val, theta_low=tl, theta_lost=th)
                mask = (dec == DECISION_INTERVENE)
                r_prof = float(np.sum(gain_val[mask]))
                e_prof = float(np.sum(evi_val[mask]))
                k_val = int(np.sum(mask))
                grid_rows.append({
                    "theta_low": tl,
                    "theta_lost": th,
                    "k_val": k_val,
                    "val_realized_profit_aov": r_prof,
                    "val_expected_profit_aov": e_prof,
                })
                if r_prof > best_real:
                    best_real = r_prof
                    best_pair_real = (tl, th)
                if e_prof > best_exp:
                    best_exp = e_prof
                    best_pair_exp = (tl, th)

        grid_out[mk] = {
            "validation_mode": val_mode,
            "validation_cutoff": val_cutoff,
            "n_val": int(len(df_val)),
            "val_weibull_risk_max": float(np.max(val_risks)),
            "val_weibull_risk_q95": float(np.quantile(val_risks, 0.95)),
            "best_realized_thresholds": {"theta_low": best_pair_real[0], "theta_lost": best_pair_real[1], "val_profit_aov": best_real},
            "best_expected_thresholds": {"theta_low": best_pair_exp[0], "theta_lost": best_pair_exp[1], "val_expected_aov": best_exp},
            "grid": grid_rows,
        }
        logger.info(
            f"Validation grid [{mk}] ({val_mode}, cutoff={val_cutoff}): "
            f"best_realized={best_pair_real} (val={best_real:+.2f}), val_risk_max={np.max(val_risks):.4f}"
        )

    return grid_out


def main():
    logger.info("=" * 80)
    logger.info(f"  RUNNING STUDY 1 SUPPLEMENTAL APPENDIX ({VERSION_TAG})")
    logger.info("=" * 80)

    out_dir = ROOT_DIR / "outputs" / "study1"
    csv_path = out_dir / "per_customer_decisions.csv"
    res_path = out_dir / "study1_results.json"

    assert csv_path.exists() and res_path.exists(), "Baseline Study 1 artifacts must exist first!"

    # 1. Record immutable baseline provenance
    df_all = pd.read_csv(csv_path)
    with open(res_path, "r", encoding="utf-8") as f:
        base_res = json.load(f)

    provenance = {
        "version_tag": VERSION_TAG,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "seed": 42,
        "baseline_artifacts": {
            "per_customer_decisions_csv": {
                "path": "outputs/study1/per_customer_decisions.csv",
                "sha256": sha256_file(csv_path),
                "rows": int(len(df_all)),
                "cols": int(len(df_all.columns)),
            },
            "study1_results_json": {
                "path": "outputs/study1/study1_results.json",
                "sha256": sha256_file(res_path),
            },
        },
    }

    market_configs = [
        {"key": "uci", "name": "UCI Online Retail", "W": 112, "aov": 303.04, "currency": "GBP"},
        {"key": "tafeng", "name": "Ta Feng Grocery", "W": 40, "aov": 512.00, "currency": "TWD"},
        {"key": "cdnow", "name": "CDNOW", "W": 182, "aov": 25.98, "currency": "USD"},
    ]
    p_anchors = {"visit": 0.060882, "conversion": 0.004955}
    margin = 0.30
    cost_ratio = 0.02

    # 2. Run zero-leakage validation grid search
    val_grids = run_validation_grid_search(market_configs, p_ref=p_anchors["visit"], margin=margin, cost_ratio=cost_ratio)

    # 3. Evaluate Unconstrained EVI, Regime-Adaptive Grid, & Realized Tornado
    appendix_markets = {}
    for m in market_configs:
        mk = m["key"]
        df_m = df_all[df_all["market"] == mk].reset_index(drop=True)
        n_test = len(df_m)
        mt = df_m["m_tilde"].values
        ev = df_m["actual_event"].values
        wb = df_m["weibull_churn_risk"].values
        xgb = df_m["xgboost_churn_risk"].values
        lr = df_m["logistic_churn_risk"].values
        base_churn = float(df_m["churn"].mean())

        tl_base = base_res[mk]["theta_low"]
        th_base = base_res[mk]["theta_lost"]
        tl_adp = val_grids[mk]["best_realized_thresholds"]["theta_low"]
        th_adp = val_grids[mk]["best_realized_thresholds"]["theta_lost"]

        anchor_data = {}
        for anchor_name, p_val in p_anchors.items():
            unit_gain = df_m[f"gain_{anchor_name}"].values

            # Baseline policies read directly from CSV to ensure zero divergence
            contacts = {
                "A6_Baseline": df_m[f"contact_{anchor_name}_A6"].values.astype(bool),
                "C1_Baseline": df_m[f"contact_{anchor_name}_C1"].values.astype(bool),
                "C2_Baseline": df_m[f"contact_{anchor_name}_C2"].values.astype(bool),
                "C3_Baseline": df_m[f"contact_{anchor_name}_C3"].values.astype(bool),
                "C4": df_m[f"contact_{anchor_name}_C4"].values.astype(bool),
                "B2": df_m[f"contact_{anchor_name}_B2"].values.astype(bool),
                "B3": df_m[f"contact_{anchor_name}_B3"].values.astype(bool),
                "B4": df_m[f"contact_{anchor_name}_B4"].values.astype(bool),
                "B5": df_m[f"contact_{anchor_name}_B5"].values.astype(bool),
                "oracle_budget": df_m[f"contact_{anchor_name}_oracle_budget"].values.astype(bool),
                "oracle_full": df_m[f"contact_{anchor_name}_oracle_full"].values.astype(bool),
            }

            # Regime-Adaptive A6 (using validation-grid selected thresholds)
            evi_wb = compute_evi(wb, mt, p_anchor=p_val, margin=margin, cost_ratio=cost_ratio)
            dec_adp = make_evi_decision(wb, evi_wb, theta_low=tl_adp, theta_lost=th_adp)
            contacts["A6_Adaptive"] = (dec_adp == DECISION_INTERVENE)

            # Pure Unconstrained EVI > 0 (theta_low = 0.0, theta_lost = 1.0)
            contacts["A6_Pure"] = (evi_wb > 0)
            contacts["C1_Pure"] = (compute_evi(xgb, mt, p_anchor=p_val, margin=margin, cost_ratio=cost_ratio) > 0)
            contacts["C2_Pure"] = (compute_evi(lr, mt, p_anchor=p_val, margin=margin, cost_ratio=cost_ratio) > 0)
            contacts["C3_Pure"] = (compute_evi(np.full(n_test, base_churn), mt, p_anchor=p_val, margin=margin, cost_ratio=cost_ratio) > 0)

            oracle_full_profit = float(np.sum(unit_gain[contacts["oracle_full"]]))
            oracle_budget_profit = float(np.sum(unit_gain[contacts["oracle_budget"]]))

            metrics_summary = {}
            for pid, mask in contacts.items():
                cnt = int(np.sum(mask))
                prof = float(np.sum(unit_gain[mask]))
                tot_cost = cnt * cost_ratio
                rescued = p_val * float(np.sum((ev == 0) & mask))
                metrics_summary[pid] = {
                    "count": cnt,
                    "rate": float(cnt / n_test),
                    "sample_profit": prof,
                    "sample_profit_per_1k": float(prof / n_test * 1000.0),
                    "roi": float(prof / tot_cost) if tot_cost > 0 else 0.0,
                    "profit_per_contact": float(prof / cnt) if cnt > 0 else 0.0,
                    "cost_per_retained": float(tot_cost / rescued) if rescued > 0 else 0.0,
                    "pct_oracle_full": float(prof / oracle_full_profit * 100.0) if oracle_full_profit > 0 else 0.0,
                    "pct_oracle_budget": float(prof / oracle_budget_profit * 100.0) if oracle_budget_profit > 0 else 0.0,
                }

            boot_res = run_customer_bootstrap_ci(df_m, contacts, unit_gain, n_boot=1000, seed=42)

            jacc_keys = ["A6_Baseline", "A6_Adaptive", "A6_Pure", "C1_Pure", "C2_Pure", "C3_Pure", "C4", "B3"]
            jacc_mat = {p1: {p2: round(jaccard(contacts[p1], contacts[p2]), 4) for p2 in jacc_keys} for p1 in jacc_keys}

            anchor_data[anchor_name] = {
                "p_anchor": p_val,
                "metrics": metrics_summary,
                "bootstrap": boot_res,
                "jaccard": jacc_mat,
            }

        # 4. Realized Tornado Sensitivity (in AOV & AOV/1k units)
        param_ranges = {
            "p_anchor": (p_anchors["conversion"], p_anchors["visit"]),
            "margin": (0.1, 0.5),
            "cost_ratio": (0.005, 0.05),
            "theta_low": (0.3, 0.7),
            "theta_lost": (0.90, 0.99),
        }
        tornado_baseline = compute_tornado_realized_sensitivity(
            m_tilde=mt,
            actual_event=ev,
            churn_risk=wb,
            ref_params={"p_anchor": p_anchors["visit"], "margin": margin, "cost_ratio": cost_ratio, "theta_low": tl_base, "theta_lost": th_base},
            param_ranges=param_ranges,
        )
        # For A6_Pure: reference theta_low=0.0, theta_lost=1.0, sweeping economic parameters + threshold ablation
        tornado_pure = compute_tornado_realized_sensitivity(
            m_tilde=mt,
            actual_event=ev,
            churn_risk=wb,
            ref_params={"p_anchor": p_anchors["visit"], "margin": margin, "cost_ratio": cost_ratio, "theta_low": 0.0, "theta_lost": 1.0},
            param_ranges={
                "p_anchor": (p_anchors["conversion"], p_anchors["visit"]),
                "margin": (0.1, 0.5),
                "cost_ratio": (0.005, 0.05),
                "theta_low": (0.0, 0.50),
                "theta_lost": (0.90, 1.00),
            },
        )

        # Reconcile legacy raw-currency Expected Tornado vs Realized AOV
        old_tornado_base_curr = float(base_res[mk]["tornado"][0]["baseline_profit"])
        old_expected_aov = old_tornado_base_curr / m["aov"]
        realized_aov = float(tornado_baseline.iloc[0]["baseline_profit_aov"])
        realized_curr = realized_aov * m["aov"]

        # 5. Micro-level diagnostics for anomalies 2.1 - 2.4
        gain_v = df_m["gain_visit"].values
        a6_base_m = df_m["contact_visit_A6"].values.astype(bool)
        a6_pure_m = (compute_evi(wb, mt, p_anchor=p_anchors["visit"], margin=margin, cost_ratio=cost_ratio) > 0)
        c3_base_m = df_m["contact_visit_C3"].values.astype(bool)
        c3_pure_m = (compute_evi(np.full(n_test, base_churn), mt, p_anchor=p_anchors["visit"], margin=margin, cost_ratio=cost_ratio) > 0)

        low_risk_unlocked = a6_pure_m & (wb <= tl_base)
        high_risk_tail = (wb >= th_base)
        high_risk_unlocked_a6 = a6_pure_m & high_risk_tail
        high_risk_c3 = c3_base_m & high_risk_tail
        c3_only_not_a6pure = c3_pure_m & (~a6_pure_m)

        diagnostics = {
            "weibull_risk_min": float(np.min(wb)),
            "weibull_risk_median": float(np.median(wb)),
            "weibull_risk_max": float(np.max(wb)),
            "xgboost_risk_max": float(np.max(xgb)),
            "uci_theta_lost_invariant_note": (
                f"Tại UCI, giá trị cực đại của rủi ro Weibull chỉ đạt max(weibull_churn_risk) = {np.max(wb):.4f} (< 0.90); "
                f"do đó tham số theta_lost trong khoảng [0.90, 0.99] hoàn toàn không ảnh hưởng tới quyết định (swing = 0.00 AOV)."
                if mk == "uci"
                else None
            ),
            "low_risk_band_unlocked_by_a6_pure": {
                "condition": f"weibull_risk <= {tl_base:.2f} AND EVI > 0",
                "count": int(np.sum(low_risk_unlocked)),
                "realized_profit_aov": float(np.sum(gain_v[low_risk_unlocked])),
                "mean_m_tilde": float(np.mean(mt[low_risk_unlocked])) if np.any(low_risk_unlocked) else 0.0,
                "realized_churn_rate": float(np.mean(1 - ev[low_risk_unlocked])) if np.any(low_risk_unlocked) else 0.0,
            },
            "high_risk_tail_above_theta_lost": {
                "threshold": th_base,
                "total_customers_in_tail": int(np.sum(high_risk_tail)),
                "pct_of_test": float(np.mean(high_risk_tail) * 100.0),
                "a6_pure_contacted_in_tail": int(np.sum(high_risk_unlocked_a6)),
                "a6_pure_profit_in_tail_aov": float(np.sum(gain_v[high_risk_unlocked_a6])),
                "c3_contacted_in_tail": int(np.sum(high_risk_c3)),
                "c3_profit_in_tail_aov": float(np.sum(gain_v[high_risk_c3])),
                "c3_tail_realized_churn_rate": float(np.mean(1 - ev[high_risk_c3])) if np.any(high_risk_c3) else 0.0,
            },
            "c3_pure_minus_a6_pure": {
                "count": int(np.sum(c3_only_not_a6pure)),
                "realized_profit_aov": float(np.sum(gain_v[c3_only_not_a6pure])),
                "mean_m_tilde": float(np.mean(mt[c3_only_not_a6pure])) if np.any(c3_only_not_a6pure) else 0.0,
                "mean_weibull_risk": float(np.mean(wb[c3_only_not_a6pure])) if np.any(c3_only_not_a6pure) else 0.0,
                "realized_churn_rate": float(np.mean(1 - ev[c3_only_not_a6pure])) if np.any(c3_only_not_a6pure) else 0.0,
            },
            "tornado_reconciliation": {
                "currency": m["currency"],
                "aov": m["aov"],
                "legacy_tornado_baseline_currency": old_tornado_base_curr,
                "legacy_tornado_baseline_expected_aov": old_expected_aov,
                "realized_baseline_currency": realized_curr,
                "realized_baseline_aov": realized_aov,
                "expected_to_realized_ratio": float(old_expected_aov / realized_aov) if realized_aov != 0 else None,
            },
        }

        appendix_markets[mk] = {
            "name": m["name"],
            "aov": m["aov"],
            "currency": m["currency"],
            "n_test": n_test,
            "baseline_churn": base_churn,
            "frozen_thresholds": {"theta_low": tl_base, "theta_lost": th_base},
            "adaptive_thresholds": {"theta_low": tl_adp, "theta_lost": th_adp},
            "anchors": anchor_data,
            "tornado_realized_baseline": tornado_baseline.to_dict(orient="records"),
            "tornado_realized_pure": tornado_pure.to_dict(orient="records"),
            "diagnostics": diagnostics,
        }

    final_payload = {
        "provenance": provenance,
        "validation_grid_search": val_grids,
        "markets": appendix_markets,
        "audit_notes": {
            "cox_ph_cdnow": (
                "Tại CDNOW, mô hình Cox PH gặp hiện tượng phân kỳ ma trận hiệp phương sai trên biến `frequency` "
                "(C-index = 0.3180, AUC = 0.2971), đã được ghi nhận trong Bảng 4 của `study1_results.json` kèm chú thích [†]. "
                "Tệp `per_customer_decisions.csv` chủ đích lưu trữ điểm dự báo của Weibull, XGBoost và Logistic; "
                "`study1_results.json` giữ vai trò nguồn chuẩn duy nhất cho Bảng 4."
            ),
            "conversion_capital_preservation": (
                "Ở kịch bản Conversion (p = 0.004955), A6-Baseline chỉ liên hệ k = 1 (UCI), k = 36 (Ta Feng), k = 31 (CDNOW). "
                "Khi bỏ ngưỡng chặn tĩnh, A6-Pure mở rộng k lên 2, 77 và 43 đồng thời tăng lợi nhuận thực tế lên +0.56, +1.27 và +0.89 AOV. "
                "Ngược lại, các quy tắc mù chi phí (A3/A4/A5) lỗ nặng từ -24.04 đến -343.45 AOV, còn mô hình rủi ro đồng nhất C3-Pure "
                "gây lỗ ròng ở CẢ 3 thị trường (-0.11, -2.41, -5.45 AOV), chứng minh cơ chế bảo toàn vốn (Capital Preservation) của EVI cá nhân hóa."
            ),
        },
    }

    json_out = out_dir / "study1_appendix_v2.json"
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(final_payload, f, indent=2)
    logger.info(f"Saved appendix JSON -> {json_out}")

    md_out = out_dir / "study1_appendix_v2_summary.md"
    write_appendix_markdown(final_payload, md_out)
    logger.info(f"Saved appendix Markdown -> {md_out}")


def write_appendix_markdown(data: Dict[str, Any], out_path: Path) -> None:
    lines: List[str] = []
    prov = data["provenance"]
    mkts = data["markets"]
    vgrids = data["validation_grid_search"]

    lines.append(f"# Phụ Lục Chuẩn Hóa Study 1 (`{prov['version_tag']}`)")
    lines.append(
        f"**Ngày tạo:** {prov['generated_at']} | **Seed:** {prov['seed']} | "
        f"**Baseline CSV SHA-256:** `{prov['baseline_artifacts']['per_customer_decisions_csv']['sha256'][:12]}` | "
        f"**Baseline JSON SHA-256:** `{prov['baseline_artifacts']['study1_results_json']['sha256'][:12]}`"
    )
    lines.append("")
    lines.append("> [!NOTE]")
    lines.append("> Toàn bộ artifact gốc (`per_customer_decisions.csv`, `study1_results.json`) được giữ nguyên hoàn toàn làm baseline tái lập (`seed = 42`). Báo cáo phụ lục này ghi nhận kết quả mở rộng cho **A6-Pure (Unconstrained EVI > 0)**, **Regime-Adaptive Grid Search**, **Tornado trên Realized Out-of-Sample Profit (đơn vị AOV chuẩn hóa)**, và giải trình 4 điểm cảnh báo kỹ thuật.")
    lines.append("")
    lines.append("---")
    lines.append("")

    # Section 1: Validation Grid Search
    lines.append("## 1. Tối Ưu Lưới Ngưỡng Validation $(\\theta_{\\text{low}}, \\theta_{\\text{lost}})$ & So Sánh A6-Baseline / A6-Adaptive / A6-Pure")
    lines.append("| Thị trường | Nguồn Validation | Ngưỡng Baseline | Ngưỡng Adaptive* (`val`) | Max Risk (`val` / `test`) | Lý do dịch chuyển ngưỡng |")
    lines.append("|---|---|---|---|---|---|")
    for mk in ["uci", "tafeng", "cdnow"]:
        vg = vgrids[mk]
        m = mkts[mk]
        d = m["diagnostics"]
        tl_b, th_b = m["frozen_thresholds"]["theta_low"], m["frozen_thresholds"]["theta_lost"]
        tl_a, th_a = m["adaptive_thresholds"]["theta_low"], m["adaptive_thresholds"]["theta_lost"]
        note_shift = {
            "uci": "Hạ `theta_low` từ 0.30 → 0.00 mở khóa 251 khách VIP có EVI > 0 (+7.23 AOV); `theta_lost` không kích hoạt (`max_risk=0.8662 < 0.90`).",
            "tafeng": "Hạ `theta_low` từ 0.50 → 0.10 (OOF) / 0.00 (Pure) giải phóng >7.000 khách VIP EVI > 0 (tăng gấp đôi lợi nhuận).",
            "cdnow": "Ở `val` (1997-07-01), `max_risk < 0.90` nên 0.90 hòa 1.00; ở `test` (1997-12-30), `26.3%` vượt 0.95 nên `A6-Pure` (0.00, 1.00) giải phóng đuôi phải.",
        }[mk]
        lines.append(
            f"| **{m['name']}** | `{vg['validation_mode']}` ({vg['validation_cutoff']}, $N={vg['n_val']:,}$) | "
            f"({tl_b:.2f}, {th_b:.2f}) | ({tl_a:.2f}, {th_a:.2f}) | "
            f"{vg['val_weibull_risk_max']:.4f} / {d['weibull_risk_max']:.4f} | {note_shift} |"
        )
    lines.append("")

    for anchor in ["visit", "conversion"]:
        a_label = "Visit Anchor (p = 6.09%)" if anchor == "visit" else "Conversion Anchor (p = 0.50%)"
        lines.append(f"### 1.{1 if anchor=='visit' else 2}. Bảng So Sánh Chính Sách Không Ràng Buộc Ngưỡng (`Pure EVI > 0`) — {a_label}")
        lines.append("| Thị trường | Chính sách | $k$ (%) | Sample Profit (AOV) | 95% Bootstrap CI | Profit / 1k khách | ROI | % Oracle Full |")
        lines.append("|---|---|---|---|---|---|---|---|")
        pol_order = ["A6_Baseline", "A6_Adaptive", "A6_Pure", "C1_Pure", "C2_Pure", "C3_Pure", "C4", "oracle_budget", "oracle_full"]
        for mk in ["uci", "tafeng", "cdnow"]:
            m = mkts[mk]
            ad = m["anchors"][anchor]
            for pid in pol_order:
                met = ad["metrics"][pid]
                boot = ad["bootstrap"]["policies"][pid]
                bold = "**" if pid in ("A6_Pure", "C1_Pure", "A6_Baseline") else ""
                lines.append(
                    f"| `{mk}` | {bold}{pid}{bold} | {met['count']:,} ({met['rate']:.1%}) | "
                    f"{bold}{met['sample_profit']:+.2f}{bold} | `[{boot['ci_lower']:+.2f}, {boot['ci_upper']:+.2f}]` | "
                    f"{met['sample_profit_per_1k']:+.2f} | {met['roi']:.2f}x | {met['pct_oracle_full']:.1f}% |"
                )
        lines.append("")

        lines.append(f"**Kiểm định Bootstrap bắt cặp (`A6-Pure` vs đối chứng, B=1.000 theo khách hàng) — {a_label}:**")
        for mk in ["uci", "tafeng", "cdnow"]:
            cons = mkts[mk]["anchors"][anchor]["bootstrap"]["contrasts"]
            parts = []
            for ck in ["A6_Pure_vs_A6_Baseline", "A6_Pure_vs_C1_Pure", "A6_Pure_vs_C3_Pure", "A6_Pure_vs_C4"]:
                cobj = cons[ck]
                parts.append(
                    f"`{ck}`: $\\Delta={cobj['mean_diff']:+.2f}$ `[{cobj['ci_lower']:+.2f}, {cobj['ci_upper']:+.2f}]` ($P>0={cobj['p_first_better']:.1%}$)"
                )
            lines.append(f"- **{mk.upper()}:** " + " | ".join(parts))
        lines.append("")

    lines.append("---")
    lines.append("")
    lines.append("## 2. Giải Trình Cơ Chế Bất Thường Ngưỡng & Rủi Ro Vi Mô")
    for mk in ["uci", "tafeng", "cdnow"]:
        m = mkts[mk]
        d = m["diagnostics"]
        lr = d["low_risk_band_unlocked_by_a6_pure"]
        hr = d["high_risk_tail_above_theta_lost"]
        c3d = d["c3_pure_minus_a6_pure"]
        j_v = m["anchors"]["visit"]["jaccard"]
        lines.append(
            f"- **{m['name']}:**\n"
            f"  - Jaccard với `C4` (Visit): `J(A6_Baseline, C4) = {j_v['A6_Baseline']['C4']:.4f}` → `J(A6_Pure, C4) = {j_v['A6_Pure']['C4']:.4f}`.\n"
            f"  - Vùng dưới ngưỡng chặn dưới (`{lr['condition']}`): **{lr['count']:,}** khách VIP được `A6-Pure` mở khóa, thu về **{lr['realized_profit_aov']:+.2f} AOV** (mean $\\widetilde{{M}} = {lr['mean_m_tilde']:.2f}$, churn thực tế = {lr['realized_churn_rate']:.1%}).\n"
            f"  - Vùng đuôi chặn trên (`weibull_risk >= {hr['threshold']:.2f}`): tổng **{hr['total_customers_in_tail']:,}** khách ({hr['pct_of_test']:.1f}% tập test); "
            f"`A6-Pure` liên hệ **{hr['a6_pure_contacted_in_tail']:,}** khách thu **{hr['a6_pure_profit_in_tail_aov']:+.2f} AOV**; "
            f"`C3` liên hệ **{hr['c3_contacted_in_tail']:,}** khách thu **{hr['c3_profit_in_tail_aov']:+.2f} AOV** (churn thực tế = {hr['c3_tail_realized_churn_rate']:.1%}).\n"
            f"  - Phần chênh `C3_Pure \\ A6_Pure`: **{c3d['count']:,}** khách chi tiêu cao (mean $\\widetilde{{M}} = {c3d['mean_m_tilde']:.2f}$, `mean_wb_risk = {c3d['mean_weibull_risk']:.4f}` vs churn thực tế = {c3d['realized_churn_rate']:.1%}), mang lại **{c3d['realized_profit_aov']:+.2f} AOV** dưới giả định không có Sleeping Dog ($\\omega = 0$)."
        )
    lines.append("")
    lines.append("---")
    lines.append("")

    # Section 3: Tornado Recomputed on Realized Profit
    lines.append("## 3. Biểu Đồ Tornado Chuẩn Hóa Trên Realized Out-of-Sample Profit (Đơn Vị AOV & AOV/1k)")
    lines.append("### 3.1. Đối Chiếu Cơ Sở Tính (Legacy Expected Currency vs Canonical Realized AOV)")
    lines.append("| Thị trường | Đơn vị gốc | Legacy Tornado Baseline (Expected, Tiền tệ gốc) | Expected Baseline (AOV) | Realized Baseline (AOV, khớp Bảng 5) | Realized Baseline (Tiền tệ gốc) | Tỷ lệ Expected / Realized |")
    lines.append("|---|---|---|---|---|---|---|")
    for mk in ["uci", "tafeng", "cdnow"]:
        rec = mkts[mk]["diagnostics"]["tornado_reconciliation"]
        lines.append(
            f"| **{mkts[mk]['name']}** | {rec['currency']} (AOV={rec['aov']:.2f}) | "
            f"{rec['legacy_tornado_baseline_currency']:,.2f} | {rec['legacy_tornado_baseline_expected_aov']:.4f} | "
            f"**{rec['realized_baseline_aov']:.4f}** | {rec['realized_baseline_currency']:,.2f} | {rec['expected_to_realized_ratio']:.2f}x |"
        )
    lines.append("")

    lines.append("### 3.2. Độ Nhạy Tornado Trên Realized Profit — `A6-Baseline` & `A6-Pure`")
    for mk in ["uci", "tafeng", "cdnow"]:
        m = mkts[mk]
        lines.append(f"#### {m['name']} ($N = {m['n_test']:,}$)")
        lines.append("| Biến thể | Tham số | Khoảng biến thiên `[Low, High]` | $k_{\\text{low}}$ / $k_{\\text{high}}$ | Baseline (AOV) | Low → High (AOV) | **Swing (AOV)** | **Swing / 1k khách** |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for label, key in [("A6-Baseline", "tornado_realized_baseline"), ("A6-Pure", "tornado_realized_pure")]:
            for row in m[key]:
                lines.append(
                    f"| {label} | `{row['parameter']}` | `[{row['low_val']:.4g}, {row['high_val']:.4g}]` | "
                    f"{row['k_low']:,} / {row['k_high']:,} | {row['baseline_profit_aov']:+.2f} | "
                    f"{row['profit_low_aov']:+.2f} → {row['profit_high_aov']:+.2f} | "
                    f"**{row['swing_aov']:.2f}** | **{row['swing_per_1k']:.2f}** |"
                )
        if mk == "uci":
            lines.append(f"> [!NOTE]\n> {m['diagnostics']['uci_theta_lost_invariant_note']}")
        lines.append("")

    lines.append("---")
    lines.append("")
    lines.append("## 4. Ghi Chú Bổ Sung Về Cox PH (CDNOW) & Kịch Bản Conversion")
    lines.append(f"- **Cox PH tại CDNOW:** {data['audit_notes']['cox_ph_cdnow']}")
    lines.append(f"- **Bảo toàn vốn ở kịch bản Conversion ($p = 0,4955\\%$):** {data['audit_notes']['conversion_capital_preservation']}")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()
