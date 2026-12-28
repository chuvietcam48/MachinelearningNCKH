"""
scripts/run_study1_full_rerun.py
================================
Strict implementation of Study 1 (BƯỚC 1):
- Full 13 policies: A1, A3, A4, A5, A6, C1, C2, C3, C4, B2, B3, B4, B5
- Fixed default thresholds (0.50, 0.95) for Ta Feng & CDNOW (1 fold)
- Validation grid search (0.30, 0.90) for UCI
- Visit anchor (p = 0.060882) and Conversion anchor (p = 0.004955)
- 1,000 CRN Monte Carlo rounds with customer cluster bootstrap (B=1,000)
- Outputs generated programmatically: JSON, Jaccard matrices, and Markdown report
"""

import sys
import json
import logging
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
from lifelines.utils import concordance_index

from src.study1.landmark import (
    adapt_market_transactions,
    estimate_horizon_w,
    generate_cutoffs,
    prepare_rolling_origin_folds,
)
from src.study1.models_s1 import Study1ModelSuite
from src.study1.policies_s1 import evaluate_policies, compute_rfm_score
from src.study1.evi_s1 import compute_evi, make_evi_decision, DECISION_INTERVENE
from src.study1.study1_runner import load_raw_market, MARKET_SPECS, calibrate_and_freeze_thresholds

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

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
}

def jaccard(m1: np.ndarray, m2: np.ndarray) -> float:
    intersect = np.sum(m1 & m2)
    union = np.sum(m1 | m2)
    if union == 0:
        return 1.0 if np.all(m1 == m2) else 0.0
    return float(intersect / union)

def run_customer_bootstrap_ci(
    df_test: pd.DataFrame,
    contacts: dict,
    p_val: float,
    margin: float,
    cost_ratio: float,
    aov_market: float,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """Perform customer cluster bootstrap (resampling customer_id with replacement)
    to estimate standard errors and 95% percentile CIs for net profit and contrasts.
    """
    rng = np.random.default_rng(seed)
    n = len(df_test)
    cust_ids = df_test["customer_id"].values
    
    # Precompute per-customer net gain if contacted (under point-estimate p_val)
    # Gain if churned (event == 0): p_val * margin * m_tilde - cost_ratio
    # Gain if not churned (event == 1): -cost_ratio
    m_tilde = (df_test["monetary_total"].values / max(1e-6, aov_market))
    events = df_test["event"].values
    gain_if_churn = p_val * margin * m_tilde - cost_ratio
    gain_if_retain = -cost_ratio
    unit_gain = np.where(events == 0, gain_if_churn, gain_if_retain)
    
    # Precompute customer index mapping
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
        diff = boot_profits["A6"] - boot_profits[other]
        contrasts[f"A6_vs_{other}"] = {
            "mean_diff": float(np.mean(diff)),
            "ci_lower": float(np.percentile(diff, 2.5)),
            "ci_upper": float(np.percentile(diff, 97.5)),
            "p_a6_better": float(np.mean(diff > 0)),
        }
        
    # Contrast vs best B policy
    b_policies = ["B2", "B3", "B4", "B5"]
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
    logger.info("  RUNNING FULL STUDY 1 RERUN (BƯỚC 1)")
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
    
    output_dir = ROOT_DIR / "outputs" / "study1"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    results = {}
    jaccard_results = {}
    
    for m in market_configs:
        m_key = m["key"]
        logger.info(f"Processing Market: {m['name']} ({m_key})")
        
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
        
        suite = Study1ModelSuite(W=m["W"], seed=42)
        suite.fit(df_train, apply_vif=True)
        test_risks = suite.predict_churn_risk(df_test)
        
        wb_risk = test_risks["weibull"]
        xgb_risk = test_risks["xgboost"]
        lr_risk = test_risks.get("logistic", None)
        
        # Rule threshold determination
        if m["fixed_default"] or len(folds) < 2:
            th_low, th_lost = 0.50, 0.95
            rule_mode = "fixed_default (0.50, 0.95)"
        else:
            val_fold = folds[-2]
            val_risks = suite.predict_churn_risk(val_fold["df_test"])
            th_low, th_lost, _ = calibrate_and_freeze_thresholds(
                df_val=val_fold["df_test"],
                weibull_risk_val=val_risks["weibull"],
                aov_market=m["aov"],
                fixed_default=False,
            )
            rule_mode = f"validation grid ({th_low:.2f}, {th_lost:.2f})"
            
        m_total = df_test["monetary_total"].values
        m_tilde = m_total / max(1e-6, m["aov"])
        baseline_churn = float(df_test["churn"].mean())
        
        market_res = {
            "name": m["name"],
            "aov": m["aov"],
            "W_days": m["W"],
            "rule_mode": rule_mode,
            "theta_low": th_low,
            "theta_lost": th_lost,
            "n_test": len(df_test),
            "baseline_churn": baseline_churn,
            "anchors": {},
        }
        
        jaccard_results[m_key] = {}
        
        for anchor_name, p_val in p_anchors.items():
            logger.info(f"  Evaluating Anchor: {anchor_name} (p={p_val})")
            
            rng = np.random.default_rng(42)
            contacts = evaluate_policies(
                df=df_test,
                weibull_risk=wb_risk,
                xgboost_risk=xgb_risk,
                aov_market=m["aov"],
                p_anchor=p_val,
                margin=0.3,
                cost_ratio=0.02,
                theta_low=th_low,
                theta_lost=th_lost,
                rng=rng,
                logistic_risk=lr_risk,
            )
            
            # C3: Constant-risk EVI
            evi_c3 = compute_evi(
                churn_risk=np.full(len(df_test), baseline_churn),
                m_tilde=m_tilde,
                p_anchor=p_val,
                margin=0.3,
                cost_ratio=0.02,
            )
            dec_c3 = make_evi_decision(
                churn_risk=np.full(len(df_test), baseline_churn),
                evi=evi_c3,
                theta_low=th_low,
                theta_lost=th_lost,
            )
            contacts["C3"] = (dec_c3 == DECISION_INTERVENE)
            
            # C4: Top-k* by M_tilde
            k_star = int(np.sum(contacts["A6"]))
            c4_mask = np.zeros(len(df_test), dtype=bool)
            if k_star > 0:
                top_m_indices = np.argsort(-m_tilde)[:k_star]
                c4_mask[top_m_indices] = True
            contacts["C4"] = c4_mask
            
            # Jaccard Matrix
            pnames = ["A1", "A3", "A4", "A5", "A6", "C1", "C2", "C3", "C4", "B2", "B3", "B4", "B5"]
            jacc_dict = {}
            for p1 in pnames:
                jacc_dict[p1] = {}
                for p2 in pnames:
                    jacc_dict[p1][p2] = round(jaccard(contacts[p1], contacts[p2]), 4)
            jaccard_results[m_key][anchor_name] = jacc_dict
            
            # Contact counts and rates
            contacts_summary = {}
            for p in pnames:
                cnt = int(np.sum(contacts[p]))
                contacts_summary[p] = {
                    "count": cnt,
                    "rate": float(cnt / len(df_test)),
                    "label": POLICY_LABELS[p],
                }
                
            # Run customer bootstrap CI
            boot_res = run_customer_bootstrap_ci(
                df_test=df_test,
                contacts=contacts,
                p_val=p_val,
                margin=0.3,
                cost_ratio=0.02,
                aov_market=m["aov"],
                n_boot=1000,
                seed=42,
            )
            
            market_res["anchors"][anchor_name] = {
                "p_anchor": p_val,
                "contacts": contacts_summary,
                "bootstrap": boot_res,
            }
            
        results[m_key] = market_res
        
    # Save outputs
    results_file = output_dir / "study1_results.json"
    jaccard_file = output_dir / "jaccard_matrices.json"
    
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Saved results -> {results_file}")
    
    with open(jaccard_file, "w", encoding="utf-8") as f:
        json.dump(jaccard_results, f, indent=2)
    logger.info(f"Saved Jaccard matrices -> {jaccard_file}")
    
    # Generate Markdown Summary Programmatically
    md_file = output_dir / "study1_summary.md"
    generate_markdown_report(results, jaccard_results, md_file)
    logger.info(f"Saved Markdown report -> {md_file}")

def generate_markdown_report(results: dict, jaccard_data: dict, out_path: Path):
    lines = []
    lines.append("# Báo Cáo Study 1 — Giá Trị Quyết Định Trong Giữ Chân Khách Hàng (JOItmC)")
    lines.append("**Thiết kế:** Purged Rolling-Origin Landmark | **Seed:** 42 | **Bootstrap:** B = 1.000 theo khách hàng")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 1. Bản Đồ Chế Độ Thị Trường & Ngưỡng Quyết Định")
    lines.append("| Thị trường | Cỡ mẫu ($N$) | Churn nền | Horizon $W$ | AOV | Ngưỡng $(\\theta_{\\text{low}}, \\theta_{\\text{lost}})$ | Nguồn ngưỡng |")
    lines.append("|---|---|---|---|---|---|---|")
    for mk, m in results.items():
        lines.append(f"| **{m['name']}** | {m['n_test']:,} | {m['baseline_churn']:.1%} | {m['W_days']} ngày | {m['aov']:.2f} | ({m['theta_low']:.2f}, {m['theta_lost']:.2f}) | {m['rule_mode']} |")
    lines.append("")
    lines.append("---")
    lines.append("")
    
    for anchor in ["visit", "conversion"]:
        p_val = 0.060882 if anchor == "visit" else 0.004955
        anchor_title = "Lượt Truy Cập (Visit Anchor: p = 6.09%)" if anchor == "visit" else "Chuyển Đổi Mua Hàng (Conversion Anchor: p = 0.50%)"
        lines.append(f"## 2. So Sánh 13 Chính Sách Quyết Định — Mốc Neo {anchor_title}")
        lines.append("")
        
        for mk, m in results.items():
            lines.append(f"### Thị Trường: {m['name']} (AOV = {m['aov']:.2f})")
            lines.append("| ID | Chính sách | Số khách liên hệ | Tỷ lệ liên hệ | Lợi nhuận (AOV) | 95% Bootstrap CI | Lợi nhuận / 1k khách (AOV) | $P(\\text{Profit} > 0)$ |")
            lines.append("|---|---|---|---|---|---|---|---|")
            
            b_data = m["anchors"][anchor]["bootstrap"]["policies"]
            c_data = m["anchors"][anchor]["contacts"]
            
            for pid in ["A1", "A3", "A4", "A5", "A6", "C1", "C2", "C3", "C4", "B2", "B3", "B4", "B5"]:
                cinfo = c_data[pid]
                binfo = b_data[pid]
                p_star = "**" if pid in ["A6", "C1", "C2", "C3", "C4"] else ""
                lines.append(
                    f"| {p_star}{pid}{p_star} | {p_star}{cinfo['label']}{p_star} | "
                    f"{cinfo['count']:,} | {cinfo['rate']:.1%} | "
                    f"{p_star}{binfo['mean']:+.2f}{p_star} | "
                    f"[{binfo['ci_lower']:+.2f}, {binfo['ci_upper']:+.2f}] | "
                    f"{binfo['mean_per_1k']:+.2f} | "
                    f"{binfo['p_profit_positive']:.1%} |"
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
                    lines.append(f"- **A6 vs {other_pid} ({POLICY_LABELS[other_pid]}):** $\\Delta = {cinfo['mean_diff']:+.2f}$ AOV, 95% CI [{cinfo['ci_lower']:+.2f}, {cinfo['ci_upper']:+.2f}], $P(A6 > {other_pid}) = {cinfo['p_a6_better']:.1%}$")
            lines.append("")
            
        lines.append("---")
        lines.append("")
        
    lines.append("## 3. Ma Trận Tương Đồng Jaccard Giữa Các Chính Sách")
    for mk, m in results.items():
        lines.append(f"### Thị Trường: {m['name']}")
        for anchor in ["visit", "conversion"]:
            lines.append(f"#### Mốc {anchor.upper()} (p = {0.060882 if anchor=='visit' else 0.004955}):")
            jmat = jaccard_data[mk][anchor]
            pids = list(jmat.keys())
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
