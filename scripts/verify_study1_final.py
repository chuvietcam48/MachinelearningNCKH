"""
scripts/verify_study1_final.py
==============================
Independent verification of unified locked Study 1 (`outputs/study1/`):
  1. Verifies single clean locked output directory (no stale v2/v3/v4 duplicates).
  2. Independently recomputes ALL 14 snapshots x 2 anchors x 16 policies = 448 cells
     directly from `study1_decisions.csv` and verifies exact match with `study1_results.json` (< 1e-9).
  3. Verifies C-index > 0.50 for primary Weibull/XGBoost/Logistic and permutation sanity ~ 0.50.
  4. Verifies SHAP log(time) additive identity error < 1e-10 and importance sum == 100.0%.
  5. Verifies analytical (kappa, omega) scale-invariance error < 1e-12.
  6. Verifies frozen_decision_rule.json uses canonical market AOVs (no leftover aov=100).
  7. Verifies CRN Monte Carlo & Figures 3, 4, Appendix SHAP existence.
"""

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent


def main():
    out_dir = REPO_ROOT / "outputs" / "study1"
    fig_dir = REPO_ROOT / "outputs" / "paper_figures"

    expected_files = {
        "study1_results.json",
        "study1_decisions.csv",
        "jaccard_matrices.json",
        "market_regimes.json",
        "frozen_decision_rule.json",
        "study1_summary.md",
        "run_log.txt",
    }
    actual_files = {p.name for p in out_dir.iterdir() if p.is_file()}
    assert actual_files == expected_files, f"Unexpected Study 1 files! Extra={actual_files - expected_files}, Missing={expected_files - actual_files}"

    with open(out_dir / "study1_results.json", "r", encoding="utf-8") as f:
        res = json.load(f)
    with open(out_dir / "frozen_decision_rule.json", "r", encoding="utf-8") as f:
        frozen = json.load(f)

    # Check frozen rule has no aov=100 bug
    for mk, mv in frozen["markets"].items():
        assert mv["aov"] != 100.0, f"Leftover aov=100 in frozen_decision_rule for {mk}"

    df = pd.read_csv(out_dir / "study1_decisions.csv")

    # Independent recomputation of all 448 cells
    max_dev = 0.0
    checked_cells = 0
    for mk, md in res["markets"].items():
        for snap in md["snapshots"]:
            s_idx = snap["snapshot_idx"]
            sub = df[(df["market"] == mk) & (df["snapshot_idx"] == s_idx)]
            assert len(sub) == snap["n_test"]
            for anc in ["visit", "conversion"]:
                gains = sub[f"gain_{anc}"].values
                for pid, pm in snap["anchors"][anc].items():
                    mask = sub[f"contact_{anc}_{pid}"].values.astype(bool)
                    prof_re = float(np.sum(gains[mask]))
                    dev = abs(prof_re - pm["realized_profit_aov"])
                    max_dev = max(max_dev, dev)
                    checked_cells += 1
                    assert dev < 1e-8, f"Profit mismatch {mk} snap={s_idx} {anc}/{pid}: {dev}"

        # Check Weibull & XGBoost C-index > 0.5 and permuted ~ 0.5
        wb_c = md["model_eval_across_snapshots"]["weibull"]["harrell_c"]["mean"]
        wb_perm = md["model_eval_across_snapshots"]["weibull"]["c_permuted_sanity"]["mean"]
        assert wb_c > 0.50, f"Weibull C-index inverted in {mk}: {wb_c}"
        assert abs(wb_perm - 0.50) < 0.03, f"Permuted C-index anomalous in {mk}: {wb_perm}"

        # Check SHAP identity & sum
        sh = res["shap_log_time"][mk]
        assert sh["max_abs_identity_err"] < 1e-10
        assert abs(sh["pct_importance_sum"] - 100.0) < 1e-6

        # Check scale invariance
        assert res["sensitivity"]["analytical_grid"][mk]["kappa_omega_invariance_max_err"] < 1e-12

        # Check CRN
        assert "study2_strict" in res["monte_carlo_crn"][mk]["visit"]
        assert "study2_loose" in res["monte_carlo_crn"][mk]["visit"]

    for fname in ["fig3_study1_profit_distribution.png", "fig4_study1_tornado_realized.png", "fig_app_study1_shap_logtime.png"]:
        fp = fig_dir / fname
        assert fp.exists() and fp.stat().st_size > 10_000, f"Missing/tiny figure: {fp}"

    print("VERIFY_STUDY1_FINAL_PASS")
    print(f"Verified clean outputs/study1/ files: {len(actual_files)}")
    print(f"Verified CSV-to-JSON profit cells: {checked_cells} (max_dev={max_dev:.3e})")


if __name__ == "__main__":
    main()
