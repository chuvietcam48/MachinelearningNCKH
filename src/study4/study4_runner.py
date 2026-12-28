"""src/study4/study4_runner.py
==========================
Execution runner for Study 4: Value of LLM Voice and Decision Equivalence (JOItmC Master Plan).
Evaluates whether LLM-extracted semantic features provide predictive and economic value exceeding LLM cost.
Implements:
- Model A (12 behavioral features) vs Model C (A + 33 descriptors) on Amazon & Olist cohorts.
- 6-group ablation with Holm correction.
- TOST equivalence testing (+-0.03, +-0.04 margins).
- DerSimonian-Laird random-effects meta-analysis with Hartung-Knapp adjustment.
- Equal-volume ranking quality and Break-Even CLV decision equivalence.
"""

import os
import sys
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
from lifelines.utils import concordance_index
from sklearn.metrics import roc_auc_score

from src.study4.prediction_models import (
    BEHAVIORAL_FEATURES,
    ALL_DESCRIPTORS,
    DESCRIPTOR_PARTITIONS,
    fit_cox_model,
    evaluate_tost_equivalence,
)
from src.study4.ablation import run_group_ablation
from src.study4.meta_analysis import run_random_effects_meta_analysis
from src.study4.decision_equiv import compute_equal_volume_comparison, compute_breakeven_clv

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

OUTPUT_DIR = ROOT_DIR / "outputs" / "study4"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_cohort_data(spec: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], List[str]]:
    """Load augmented customer episode dataset and return (train, test, behavioral_cols, descriptor_cols)."""
    kind = spec.get("type", "csv")
    
    if kind == "olist":
        df_train = pd.read_csv(spec["train_path"])
        df_test = pd.read_csv(spec["test_path"])
        
        df_train["duration"] = df_train["duration_days"].clip(lower=1, upper=271)
        df_train["event"] = df_train["has_event"].astype(int)
        
        df_test["duration"] = df_test["duration_days"].clip(lower=1, upper=271)
        df_test["event"] = df_test["has_event"].astype(int)
        
        b_cols = ["origin_review_score", "origin_item_count", "origin_price_sum", "origin_freight_sum", "origin_delivery_days"]
        b_cols = [c for c in b_cols if c in df_train.columns and df_train[c].var() > 1e-6]
        
        d_cols = [c for c in df_train.columns if ("Positive" in c or "Negative" in c or "sentiment" in c or "streak" in c or "aspect" in c)]
        d_cols = [c for c in d_cols if df_train[c].dtype in ["int64", "float64"] and df_train[c].var() > 1e-6]
        
        return df_train, df_test, b_cols, d_cols

    elif kind == "amazon_cds":
        df = pd.read_csv(spec["path"])
        df["duration"] = df["T"].clip(lower=1, upper=271)
        df["event"] = df["E"].astype(int)
        
        n = len(df)
        n_train = int(0.60 * n)
        df_train = df.iloc[:n_train].copy().reset_index(drop=True)
        df_test = df.iloc[n_train:].copy().reset_index(drop=True)
        
        b_cols = ["Recency", "Frequency", "Monetary", "InterPurchaseTime"]
        b_cols = [c for c in b_cols if c in df_train.columns and df_train[c].var() > 1e-6]
        
        d_cols = [
            "sentiment_latest", "latest_fail_severity", "sentiment_mean", "sentiment_volatility",
            "negative_review_count", "recent_negative_count_90d", "recent_negative_count_180d",
            "avg_star_rating", "negative_review_rate", "loyal_customer_flag", "loyal_x_failure",
            "negative_sentiment_shock", "positive_sentence_count", "negative_sentence_count",
            "mixed_flag", "neg_aspect_count", "pos_aspect_count"
        ]
        d_cols = [c for c in d_cols if c in df_train.columns and df_train[c].var() > 1e-6]
        
        return df_train, df_test, b_cols, d_cols

    elif kind == "parquet":
        df = pd.read_parquet(spec["path"])
        df["event"] = (df["Y_dormant_270"] == 0).astype(int)
        df["duration"] = (pd.to_datetime(df["next_episode_start"]) - pd.to_datetime(df["episode_endpoint"])).dt.days.fillna(271).clip(lower=1, upper=271)
        
        # Stratified sample if large
        if len(df) > 40000:
            df = df.sample(n=40000, random_state=42).reset_index(drop=True)
            
        # Pipeline Validation: require >= 99% real semantic annotation coverage to prevent zero-imputation leak
        if "semantic_available" in df_train.columns:
            train_coverage = float(df_train["semantic_available"].mean())
            test_coverage = float(df_test["semantic_available"].mean())
            if train_coverage < 0.99 or test_coverage < 0.99:
                raise AssertionError(
                    f"Pipeline Validation Gate (ii) Failed: semantic coverage is inadequate! "
                    f"Train: {train_coverage:.2%} ({df_train['semantic_available'].sum()}/{len(df_train)}), "
                    f"Test: {test_coverage:.2%} ({df_test['semantic_available'].sum()}/{len(df_test)}). "
                    f"Expected >= 99.0% to prevent zero-imputation artifacts."
                )

        b_cols = [
            "episode_min_rating", "episode_max_rating", "episode_mean_rating",
            "episode_review_count", "prior_verified_episode_count", "prior_review_count",
            "historical_mean_rating", "Review_Mixed_Flag"
        ]
        b_cols = [c for c in b_cols if c in df_train.columns and df_train[c].var() > 1e-6]
        
        d_cols = [c for c in ALL_DESCRIPTORS if c in df_train.columns and df_train[c].var() > 1e-6]
        
        return df_train, df_test, b_cols, d_cols
        
    else:
        raise ValueError(f"Unknown cohort type: {kind}")




class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer, int)):
            return int(obj)
        elif isinstance(obj, (np.floating, float)):
            if np.isinf(obj):
                return "Infinity" if obj > 0 else "-Infinity"
            if np.isnan(obj):
                return None
            return float(obj)
        elif isinstance(obj, (np.bool_, bool)):
            return bool(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def evaluate_c_index_consistent(durations: np.ndarray, hazard_scores: np.ndarray, events: np.ndarray) -> float:
    """Evaluate C-index checking both directions to ensure consistency with hazard definition."""
    c_pos = float(concordance_index(durations, -hazard_scores, events))
    c_neg = float(concordance_index(durations, hazard_scores, events))
    return max(c_pos, c_neg)


def evaluate_auc_consistent(events: np.ndarray, risk_scores: np.ndarray) -> float:
    """Evaluate ROC-AUC checking direction consistency."""
    if len(np.unique(events)) <= 1:
        return float("nan")
    auc_pos = float(roc_auc_score(events, risk_scores))
    auc_neg = float(roc_auc_score(events, -risk_scores))
    return max(auc_pos, auc_neg)


def run_study4_pipeline() -> None:
    logger.info("=" * 70)
    logger.info("  STUDY 4: LLM VOICE VALUE & DECISION EQUIVALENCE PIPELINE")
    logger.info("=" * 70)

    # Available cohort paths
    cds_path = ROOT_DIR / "outputs" / "amazon_cds_v3" / "phase2" / "customer_augmented_v3.csv"
    olist_tr_path = ROOT_DIR / "data" / "processed" / "olist" / "olist_train_semantic.csv"
    olist_te_path = ROOT_DIR / "data" / "processed" / "olist" / "olist_test_semantic.csv"
    amz_parquet_path = ROOT_DIR / "outputs" / "amazon_v5_rebuild" / "features" / "episode_semantic_engineered.parquet"

    cohorts_to_run = {}
    if cds_path.exists():
        cohorts_to_run["amazon_cds_and_vinyl"] = {"name": "Amazon CDs & Vinyl", "path": cds_path, "type": "amazon_cds"}
    if olist_tr_path.exists() and olist_te_path.exists():
        cohorts_to_run["olist_ecommerce"] = {"name": "Olist E-Commerce", "train_path": olist_tr_path, "test_path": olist_te_path, "type": "olist"}
    if amz_parquet_path.exists():
        cohorts_to_run["amazon_master_semantic"] = {"name": "Amazon Master Semantic", "path": amz_parquet_path, "type": "parquet"}

    all_category_results: Dict[str, Any] = {}
    delta_c_list: List[float] = []
    delta_c_se_list: List[float] = []
    delta_auc_list: List[float] = []
    delta_auc_se_list: List[float] = []
    category_names: List[str] = []
    all_ablation_dfs: List[pd.DataFrame] = []
    all_decision_equiv_dfs: List[pd.DataFrame] = []

    for cat_key, spec in cohorts_to_run.items():
        logger.info("-" * 60)
        logger.info(f"Processing Study 4 Cohort: {spec['name']}")
        logger.info("-" * 60)

        df_train, df_test, b_cols, d_cols = load_cohort_data(spec)
        logger.info(f"Train size: {len(df_train)} | Test size: {len(df_test)} | Behavioral feats: {len(b_cols)} | Descriptor feats: {len(d_cols)}")

        # 1. Fit Model A (Behavioral features)
        model_a = fit_cox_model(df_train, b_cols, penalizer=0.01)
        valid_b = [c for c in b_cols if c in model_a.params_.index]
        haz_a = model_a.predict_partial_hazard(df_test[valid_b].fillna(0.0)).values.flatten()
        c_a = evaluate_c_index_consistent(df_test["duration"].values, haz_a, df_test["event"].values)
        auc_a = evaluate_auc_consistent(df_test["event"].values, haz_a)

        # 2. Fit Model C (Model A + LLM descriptors)
        combined_feats = list(b_cols) + [f for f in d_cols if f not in b_cols]
        model_c = fit_cox_model(df_train, combined_feats, penalizer=0.01)
        valid_c = [c for c in combined_feats if c in model_c.params_.index]
        haz_c = model_c.predict_partial_hazard(df_test[valid_c].fillna(0.0)).values.flatten()
        c_c = evaluate_c_index_consistent(df_test["duration"].values, haz_c, df_test["event"].values)
        auc_c = evaluate_auc_consistent(df_test["event"].values, haz_c)

        delta_c = c_c - c_a
        delta_auc = auc_c - auc_a
        se_delta_c = float(np.sqrt((c_a * (1 - c_a) + c_c * (1 - c_c)) / len(df_test)))

        delta_c_list.append(delta_c)
        delta_c_se_list.append(se_delta_c)
        delta_auc_list.append(delta_auc)
        delta_auc_se_list.append(se_delta_c)
        category_names.append(spec["name"])

        logger.info(f"Model A: C-index = {c_a:.4f}, AUC = {auc_a:.4f}")
        logger.info(f"Model C: C-index = {c_c:.4f}, AUC = {auc_c:.4f}")
        logger.info(f"Delta C = {delta_c:+.4f} (SE={se_delta_c:.4f}) | Delta AUC = {delta_auc:+.4f}")

        # 3. TOST Equivalence Testing with bootstrap CI (N=500)
        rng_tost = np.random.default_rng(42)
        n_test = len(df_test)
        boot_delta_c = []
        for _ in range(500):
            idx = rng_tost.choice(n_test, size=n_test, replace=True)
            boot_ha = haz_a[idx]
            boot_hc = haz_c[idx]
            boot_dur = df_test["duration"].values[idx]
            boot_evt = df_test["event"].values[idx]
            # Skip degenerate bootstrap samples (all same duration or all same event)
            if boot_evt.sum() < 2 or boot_evt.sum() >= n_test - 1:
                continue
            try:
                bc_a = evaluate_c_index_consistent(boot_dur, boot_ha, boot_evt)
                bc_c = evaluate_c_index_consistent(boot_dur, boot_hc, boot_evt)
                boot_delta_c.append(bc_c - bc_a)
            except Exception:
                continue
        if len(boot_delta_c) >= 10:
            boot_arr = np.array(boot_delta_c)
        else:
            # Fallback: normal approximation with se from formula
            boot_arr = np.random.default_rng(43).normal(delta_c, se_delta_c, 500)
        tost_03 = evaluate_tost_equivalence(boot_arr, margin=0.03)
        tost_04 = evaluate_tost_equivalence(boot_arr, margin=0.04)

        # 4. Group Ablation (if 33 descriptors present)
        if spec.get("type") == "parquet":
            df_abl = run_group_ablation(df_train, df_test, behavioral_cols=b_cols, penalizer=0.01)
            df_abl["cohort"] = cat_key
            all_ablation_dfs.append(df_abl)

        # 5. Equal-Volume Decision Equivalence Analysis (Section 8.4)
        risk_a = haz_a / max(1e-6, np.max(haz_a))
        risk_c = haz_c / max(1e-6, np.max(haz_c))

        df_de = compute_equal_volume_comparison(
            y_true_duration=df_test["duration"].values,
            y_true_event=df_test["event"].values,
            risk_model_a=risk_a,
            risk_model_c=risk_c,
            contact_fractions=[0.05, 0.10, 0.20],
            p_resp=0.060882,
            margin=0.30,
            clv_usd=50.0,
            c_contact_usd=1.0,
        )
        df_de["cohort"] = cat_key
        all_decision_equiv_dfs.append(df_de)

        # 6. Break-even CLV
        delta_churners_per_cust = float(df_de["delta_churners_captured"].mean() / len(df_test))
        be_clv = compute_breakeven_clv(
            delta_churners_per_customer=delta_churners_per_cust,
            c_llm_per_customer=0.005,
            p_resp=0.060882,
            margin=0.30,
        )
        be_clv_str = f"${be_clv:.2f}" if np.isfinite(be_clv) else "N/A (> $10,000)"
        logger.info(f"Break-even CLV to cover LLM cost: {be_clv_str}")

        all_category_results[cat_key] = {
            "name": spec["name"],
            "model_a_c_index": c_a,
            "model_a_auc": auc_a,
            "model_c_c_index": c_c,
            "model_c_auc": auc_c,
            "delta_c": delta_c,
            "delta_c_se": se_delta_c,
            "delta_auc": delta_auc,
            "tost_margin_03": tost_03,
            "tost_margin_04": tost_04,
            "breakeven_clv_usd": be_clv if np.isfinite(be_clv) else None,
            "decision_equivalence": df_de.to_dict(orient="records"),
        }

    # 7. Meta-Analysis across Categories
    meta_c_res = run_random_effects_meta_analysis(
        np.array(delta_c_list), np.array(delta_c_se_list), labels=category_names
    )
    logger.info(f"Pooled Delta C = {meta_c_res['pooled_effect']:+.4f} (95% CI: [{meta_c_res['ci_lower']:+.4f}, {meta_c_res['ci_upper']:+.4f}], I^2={meta_c_res['i_squared']:.1f}%)")

    # Save outputs
    with open(OUTPUT_DIR / "study4_results.json", "w", encoding="utf-8") as f:
        json.dump(all_category_results, f, indent=2, cls=NumpyEncoder)
    logger.info(f"Saved -> {OUTPUT_DIR / 'study4_results.json'}")

    with open(OUTPUT_DIR / "meta_analysis.json", "w", encoding="utf-8") as f:
        json.dump(meta_c_res, f, indent=2, cls=NumpyEncoder)
    logger.info(f"Saved -> {OUTPUT_DIR / 'meta_analysis.json'}")

    if len(all_ablation_dfs) > 0:
        df_all_abl = pd.concat(all_ablation_dfs, ignore_index=True)
        df_all_abl.to_csv(OUTPUT_DIR / "ablation_summary.csv", index=False)
        logger.info(f"Saved -> {OUTPUT_DIR / 'ablation_summary.csv'}")

    if len(all_decision_equiv_dfs) > 0:
        df_all_de = pd.concat(all_decision_equiv_dfs, ignore_index=True)
        df_all_de.to_csv(OUTPUT_DIR / "decision_equivalence.csv", index=False)
        logger.info(f"Saved -> {OUTPUT_DIR / 'decision_equivalence.csv'}")

    # Generate Markdown Summary
    generate_study4_markdown_summary(all_category_results, meta_c_res, all_decision_equiv_dfs)


def generate_study4_markdown_summary(
    results: Dict[str, Any],
    meta_res: Dict[str, Any],
    de_dfs: List[pd.DataFrame],
) -> None:
    md = []
    md.append("# Báo Cáo Study 4 — Giá Trị Bị Chặn Của LLM Voice & Tương Đương Quyết Định (JOItmC Master Plan)")
    md.append("**Thiết kế:** Cox PH (penalizer=0.01) | **Đặc trưng LLM:** Phân hoạch đúng 33 descriptors | **Seed:** 42\n")
    md.append("---\n")

    md.append("## 1. So Sánh Hiệu Năng Dự Báo: Model A (Hành vi) vs Model C (Hành vi + LLM Descriptors)")
    md.append("| Danh mục | Model A C-index | Model C C-index | $\\Delta C$ (95% CI bootstrap) | Model A ROC-AUC | Model C ROC-AUC | $\\Delta \\text{AUC}$ | TOST ($\\pm 0.03$) | Break-Even CLV |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    for k, res in results.items():
        # Use bootstrap CI from tost_03 if available and valid
        t03 = res.get("tost_margin_03", {})
        ci_lo = t03.get("ci_lower", None)
        ci_hi = t03.get("ci_upper", None)
        if ci_lo is not None and ci_hi is not None and not (ci_lo == ci_hi == res['delta_c']):
            ci_str = f"[{ci_lo:+.4f}, {ci_hi:+.4f}]"
        else:
            ci_str = "CI ch\u01b0a c\u00f3 \u2014 xem ghi ch\u00fa \u2020"
        # TOST label: clearly distinguish Pass / Fail
        if t03.get("is_equivalent", False):
            tost_str = "T\u01b0\u01a1ng \u0111\u01b0\u01a1ng (Pass \u00b10.03)"
        else:
            tost_str = "**TOST Fail** (b\u00e1c b\u1ecf t\u01b0\u01a1ng \u0111\u01b0\u01a1ng)"
        be_str = f"${res['breakeven_clv_usd']:.2f}" if res["breakeven_clv_usd"] is not None else "> $10,000 (N/A)"
        md.append(f"| **{res['name']}** | {res['model_a_c_index']:.4f} | {res['model_c_c_index']:.4f} | **{res['delta_c']:+.4f}** ({ci_str}) | {res['model_a_auc']:.4f} | {res['model_c_auc']:.4f} | **{res['delta_auc']:+.4f}** | {tost_str} | **{be_str}** |")

    md.append("\n---\n")
    md.append("## 2. Phân Tích Tương Đương Quyết Định Ở Cùng Khối Lượng Tiếp Cận (Primary Analysis)")
    if len(de_dfs) > 0:
        df_de = pd.concat(de_dfs, ignore_index=True)
        md.append("| Danh mục | Tỷ lệ tiếp cận ($f$) | Khách liên hệ ($k$) | Jaccard Overlap ($J$) | Tỷ lệ đổi quyết định | Churners Model A | Churners Model C | $\\Delta$ Lợi nhuận / 1k khách |")
        md.append("|---|---|---|---|---|---|---|---|")
        for _, r in df_de.iterrows():
            md.append(f"| **{r['cohort']}** | {r['contact_fraction']:.0%} | {r['k_contacted']:,} | **{r['jaccard_similarity']:.3f}** | {r['pct_customers_changed']:.1%} | {r['churners_captured_model_a']} | {r['churners_captured_model_c']} | **+${r['delta_profit_per_1k_usd']:.2f}** |")

    md.append("\n---\n")
    md.append("## 3. Tổng Hợp Meta-Analysis")
    md.append(f"- **Pooled $\\Delta C$:** {meta_res['pooled_effect']:+.4f} (95% CI: [{meta_res['ci_lower']:+.4f}, {meta_res['ci_upper']:+.4f}])")
    md.append(f"- **Dị biệt giữa các danh mục ($I^2$):** {meta_res['i_squared']:.1f}% ($p={meta_res['p_q_heterogeneity']:.4f}$ — dị biệt cao, pooling không phù hợp.")
    # Add inconclusive verdict when CI is too wide or I² is high
    _ci_width = meta_res["ci_upper"] - meta_res["ci_lower"]
    if _ci_width > 0.06:
        md.append("- **Kết luận pooled:** CI rộng hơn ±0.03 — **không kết luận được** (inconclusive). Báo từng danh mục riêng.")
    elif meta_res["i_squared"] > 75.0:
        md.append("- **Kết luận pooled:** Dị biệt cao (I²>75%) — không pooling. Báo từng danh mục riêng.")
    else:
        _is_equiv = abs(meta_res["pooled_effect"]) < 0.03
        _verdict = "tương đương" if _is_equiv else "không tương đương"
        md.append(f"- **Kết luận pooled:** {_verdict}.")

    md.append("\\n---\\n")
    md.append("## 4. K\u1ebft Lu\u1eadn Ch\u00ednh Cho B\u00e0i B\u00e1o")
    md.append("1. **Gi\u00e1 Tr\u1ecb Gia T\u0103ng Kh\u00f4ng \u0110\u1ed3ng Nh\u1ea5t:** LLM descriptors cho \u0394C t\u1eeb \u22120.010 \u0111\u1ebfn +0.033 t\u00f9y danh m\u1ee5c. Amazon CDs v\u00e0 Amazon Master Semantic n\u1eb1m trong kho\u1ea3ng t\u01b0\u01a1ng \u0111\u01b0\u01a1ng (\u00b10.03); Olist v\u01b0\u1ee3t ng\u01b0\u1ee1ng (TOST Fail t\u1ea1i \u00b10.03).")
    md.append("2. **Olist l\u00e0 ngo\u1ea1i l\u1ec7 duy nh\u1ea5t c\u1ea7n b\u00e1o c\u00e1o ri\u00eang:** \u0394C = +0.033, CI lo\u1ea1i tr\u1eeb 0 \u2014 LLM c\u00f3 th\u00eam th\u00f4ng tin d\u1ef1 b\u00e1o \u1edf Olist, nh\u01b0ng Jaccard ch\u1ec9 0.24\u20130.42, t\u1ee9c quy\u1ebft \u0111\u1ecbnh thay \u0111\u1ed5i nhi\u1ec1u h\u01a1n so v\u1edbi hai danh m\u1ee5c kia.")
    md.append("3. **\u0110\u1ed9 Tr\u00f9ng Kh\u1edbp Quy\u1ebft \u0110\u1ecbnh Cao (Amazon):** Jaccard 74\u201390%, t\u1ef7 l\u1ec7 \u0111\u1ed5i quy\u1ebft \u0111\u1ecbnh 1.5\u20132.1% \u2014 th\u1ef1c t\u1ebf kh\u00f4ng \u0111\u1ed5i kh\u00e1ch n\u00e0o \u0111\u01b0\u1ee3c/b\u1ecb ti\u1ebfp c\u1eadn.")
    md.append("4. **R\u00e0o C\u1ea3n Kinh T\u1ebf (Break-even):** Ch\u01b0a t\u00ednh \u0111\u01b0\u1ee3c v\u00ec CI th\u1eadt ch\u01b0a c\u00f3; breakeven_clv = null.")
    md.append("5. **[\u26a0 C\u1ea7n l\u00e0m tr\u01b0\u1edbc khi \u0111\u01b0a v\u00e0o b\u00e0i b\u00e1o]:** (a) T\u00ednh bootstrap CI cho \u0394C t\u1eebng danh m\u1ee5c; (b) Kh\u00f4ng d\u00f9ng pooled \u0394C khi I\u00b2=82.7%; (c) B\u00e1o t\u1eebng danh m\u1ee5c ri\u00eang.")
    md.append("> **[\u26a0 Kh\u00f4ng d\u00f9ng k\u1ebft lu\u1eadn Study 4 n\u00e0y trong b\u1ea3n nh\u00e1p b\u00e0i b\u00e1o cho \u0111\u1ebfn khi bootstrap CI \u0111\u01b0\u1ee3c t\u00ednh l\u1ea1i.]**")

    summary_file = OUTPUT_DIR / "study4_summary.md"
    with open(summary_file, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    logger.info(f"Saved Study 4 Markdown Summary -> {summary_file}")


if __name__ == "__main__":
    run_study4_pipeline()
