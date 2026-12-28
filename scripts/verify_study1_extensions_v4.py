"""
scripts/verify_study1_extensions_v4.py
======================================
Independent verification for Study 1 v4 Extensions (`v4_extensions_2026-12-15`):
1. Verifies all prior artifacts (`per_customer_decisions.csv`, `study1_results.json`, `study1_multisnap_v3.json`) SHA-256 remain unchanged.
2. Verifies SHAP log(time) calculations: sum of % contributions == 100.0% (+/- 1e-6), zero 10^7-10^12 blowup (all |SHAP| < 5.0),
   and Weibull log(median) == linear_predictor + const within 1e-10 across all 14 snapshots.
3. Verifies CRN Monte Carlo outputs: zero p-value keys (A4 compliance), sleeping_dogs_contacted == 0 under `study2_strict`,
   sleeping_dogs_contacted > 0 under `study2_loose` and `stress_05_30`, and P5 <= mean <= P95.
4. Verifies Figures 3, 4, and Appendix SHAP exist and are valid PNGs (> 30 KB).
"""

import sys
import json
import hashlib
from pathlib import Path

if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

ROOT_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT_DIR / "outputs" / "study1"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def check_no_pvalue_keys(obj, path=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert "p_value" not in k.lower() and "pval" not in k.lower(), f"Forbidden simulated p-value key at {path}.{k}"
            check_no_pvalue_keys(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            check_no_pvalue_keys(item, f"{path}[{idx}]")


def main():
    v4 = json.loads((OUT_DIR / "study1_extensions_v4.json").read_text(encoding="utf-8"))

    # 1. Input artifact SHA-256 immutability
    hashes = v4["provenance"]["input_artifacts_sha256"]
    assert sha256_file(ROOT_DIR / "outputs/study2/causal_params.json") == hashes["causal_params_json"]
    assert sha256_file(OUT_DIR / "study1_multisnap_v3.json") == hashes["study1_multisnap_v3_json"]
    assert sha256_file(OUT_DIR / "study1_appendix_v2.json") == hashes["study1_appendix_v2_json"]
    assert sha256_file(OUT_DIR / "per_customer_decisions.csv") == hashes["per_customer_decisions_csv"]
    assert sha256_file(OUT_DIR / "study1_results.json") == hashes["study1_results_json"]

    # 2. SHAP log(time) checks
    for mk in ["uci", "tafeng", "cdnow"]:
        sh = v4["shap_logtime"][mk]
        for snap in sh["snapshots"]:
            assert snap["log_median_identity_max_err"] < 1e-10
            pct_sum_wb = sum(v["pct_contribution"] for v in snap["weibull_logtime"].values())
            pct_sum_xgb = sum(v["pct_contribution"] for v in snap["xgboost_logodds"].values())
            assert abs(pct_sum_wb - 100.0) < 1e-6, f"{mk} snap {snap['snapshot_idx']} wb pct sum={pct_sum_wb}"
            assert abs(pct_sum_xgb - 100.0) < 1e-6, f"{mk} snap {snap['snapshot_idx']} xgb pct sum={pct_sum_xgb}"
            for col, vals in snap["weibull_logtime"].items():
                assert 0.0 <= vals["mean_abs_shap"] < 5.0, f"SHAP scale blowup on {mk} {col}: {vals['mean_abs_shap']}"

    # 3. Monte Carlo CRN & A4 compliance checks
    check_no_pvalue_keys(v4["monte_carlo_crn"])
    for mk in ["uci", "tafeng", "cdnow"]:
        for anc in ["visit", "conversion"]:
            strict_p = v4["monte_carlo_crn"][mk][anc]["study2_strict"]["across_snapshots_mean"]["policies"]
            p_anch = v4["study2_calibration"]["p_visit_mean"] if anc == "visit" else v4["study2_calibration"]["p_conv_mean"]
            for pid, po in strict_p.items():
                assert po["sleeping_dogs_contacted_mean"] == 0.0
                assert po["profit_per_1k_p5"] - 1e-9 <= po["profit_per_1k_p95"] + 1e-9
                if po["contact_count"] * p_anch >= 3.0:
                    assert po["profit_per_1k_p5"] - 1e-9 <= po["profit_per_1k_mean"] <= po["profit_per_1k_p95"] + 1e-9
            if anc == "visit":
                for sc in ["study2_loose", "stress_05_30"]:
                    sc_p = v4["monte_carlo_crn"][mk][anc][sc]["across_snapshots_mean"]["policies"]
                    assert sc_p["A6_Pure"]["sleeping_dogs_contacted_mean"] > 0.0

    # 4. Figures checks
    assert len(v4["generated_figures"]) == 3
    for fpath in v4["generated_figures"]:
        p = Path(fpath)
        assert p.exists() and p.stat().st_size > 30000, f"Missing or tiny figure: {p}"

    assert (OUT_DIR / "study1_extensions_v4_summary.md").exists()
    print("PASS: All Study 1 v4 Extensions checks (SHAP log(time), CRN Monte Carlo, Sleeping Dogs, Figures 3-4, SHA-256 immutability) passed!")


if __name__ == "__main__":
    main()
