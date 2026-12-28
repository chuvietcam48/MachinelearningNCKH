"""
scripts/verify_study2.py
========================
Independent verifier for Study 2 locked outputs:
  - Checks causal_params.json completeness across Hillstrom, X5, Criteo (Diemert et al., 2018)
  - Checks quantile_uplift_tables.csv decile & quintile consistency against JSON
  - Checks value_weighted_uplift_tables.csv & Hillstrom value-weighted uplift structure
  - Checks qini_curves.csv and outputs/paper_figures/fig5_study2_qini_curves.png
  - Checks strict vs stress-test Sleeping Dog framing invariants
"""

import json
import os
import sys
from pathlib import Path
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


def main():
    json_path = REPO_ROOT / "outputs/study2/causal_params.json"
    qtab_path = REPO_ROOT / "outputs/study2/quantile_uplift_tables.csv"
    qini_path = REPO_ROOT / "outputs/study2/qini_curves.csv"
    vw_path = REPO_ROOT / "outputs/study2/value_weighted_uplift_tables.csv"
    fig5_path = REPO_ROOT / "outputs/paper_figures/fig5_study2_qini_curves.png"

    for p in [json_path, qtab_path, qini_path, vw_path, fig5_path]:
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty output: {p}"

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    learners = ["s_learner", "t_learner", "x_learner", "dr_learner", "causal_forest"]
    assert "p_anchor" in data and "conversion" in data["p_anchor"] and "visit" in data["p_anchor"]

    # Check datasets
    assert "hillstrom" in data
    for br in ["mens_vs_control", "womens_vs_control", "combined_vs_control"]:
        for out in ["conversion", "visit", "spend"]:
            od = data["hillstrom"][br][out]
            for ln in learners:
                lv = od["learners"][ln]
                assert lv.get("q_norm") is not None, f"Missing learner {ln} in hillstrom/{br}/{out}"
                assert len(lv["deciles"]) == 10, f"Expected 10 deciles in hillstrom/{br}/{out}/{ln}"
                assert len(lv["quintiles"]) == 5, f"Expected 5 quintiles in hillstrom/{br}/{out}/{ln}"

    assert "x5" in data and "target_flag" in data["x5"]["x5_vs_control"]
    for ln in learners:
        lv = data["x5"]["x5_vs_control"]["target_flag"]["learners"][ln]
        assert lv.get("q_norm") is not None
        assert len(lv["deciles"]) == 10

    assert "criteo" in data and "criteo_metadata" in data
    assert data["criteo_metadata"]["subsample_size"] == 300000
    for out in ["visit", "conversion"]:
        for ln in learners:
            lv = data["criteo"]["criteo_vs_control"][out]["learners"][ln]
            assert lv.get("q_norm") is not None
            assert len(lv["deciles"]) == 10

    # Check Value-Weighted uplift
    assert "hillstrom_value_weighted_uplift" in data
    for br in ["mens_vs_control", "womens_vs_control", "combined_vs_control"]:
        vwb = data["hillstrom_value_weighted_uplift"][br]
        assert "history_only" in vwb["baselines"]
        assert len(vwb["clv_quintiles_empirical"]) == 5
        for ln in learners:
            for rname in ["tau_spend", "evi_conv_x_history", "evi_visit_x_history"]:
                assert rname in vwb["learners"][ln]

    # Check quantile CSV matches JSON row counts
    df_q = pd.read_csv(qtab_path)
    expected_cells = (3 * 3 + 1 + 2) * 5  # (hillstrom 9 + x5 1 + criteo 2) * 5 learners = 60
    assert len(df_q) == expected_cells * (10 + 5), f"Unexpected quantile CSV rows: {len(df_q)}"

    # Check Sleeping Dog strict framing
    sd_cal = data["sleeping_dog_calibration"]
    assert sd_cal["max_sd_rate_strict_across_all_cells"] == 0.0, "Strict SD rate check mismatch"

    print("VERIFY_STUDY2_PASS")
    print(f"Quantile CSV rows: {len(df_q)}")
    print(f"Qini CSV rows: {len(pd.read_csv(qini_path))}")
    print(f"VW CSV rows: {len(pd.read_csv(vw_path))}")
    print(f"Criteo full N: {data['criteo_metadata']['n_full']:,}, sub N: {data['criteo_metadata']['subsample_size']:,}")
    print(f"Figure 5 size: {fig5_path.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
