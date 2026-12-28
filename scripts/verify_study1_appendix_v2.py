"""
scripts/verify_study1_appendix_v2.py
===================================
Independent verification of Study 1 Appendix v2 (`v2_appendix_2026-12-05`):
1. Verifies baseline artifacts (`per_customer_decisions.csv`, `study1_results.json`) SHA-256 immutability.
2. Recomputes `A6_Pure`, `C1_Pure`, `C2_Pure`, `C3_Pure` profits & counts directly from CSV (< 1e-9).
3. Verifies Realized Tornado baseline equals Table 5 `A6` Visit `sample_profit` (< 1e-9) and `baseline_profit_per_1k` matches scaling.
4. Verifies UCI `theta_lost` invariance (`swing_aov == 0.0`, `max(wb_risk) < 0.90`).
5. Verifies `A6_Adaptive` matches `validation_grid_search` selected thresholds.
"""

import sys
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd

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


def main():
    app = json.loads((OUT_DIR / "study1_appendix_v2.json").read_text(encoding="utf-8"))
    base = json.loads((OUT_DIR / "study1_results.json").read_text(encoding="utf-8"))
    df = pd.read_csv(OUT_DIR / "per_customer_decisions.csv")

    # 1. Baseline immutability check
    assert sha256_file(OUT_DIR / "per_customer_decisions.csv") == app["provenance"]["baseline_artifacts"]["per_customer_decisions_csv"]["sha256"]
    assert sha256_file(OUT_DIR / "study1_results.json") == app["provenance"]["baseline_artifacts"]["study1_results_json"]["sha256"]

    # 2. Pure EVI, Adaptive Grid, & Tornado consistency checks
    p_map = {"visit": 0.060882, "conversion": 0.004955}
    for mk in ["uci", "tafeng", "cdnow"]:
        g = df[df.market == mk]
        n_test = len(g)
        mt = g["m_tilde"].values
        wb = g["weibull_churn_risk"].values
        xgb = g["xgboost_churn_risk"].values
        lr = g["logistic_churn_risk"].values
        base_c = float(g["churn"].mean())

        tl_adp = app["validation_grid_search"][mk]["best_realized_thresholds"]["theta_low"]
        th_adp = app["validation_grid_search"][mk]["best_realized_thresholds"]["theta_lost"]
        assert app["markets"][mk]["adaptive_thresholds"]["theta_low"] == tl_adp
        assert app["markets"][mk]["adaptive_thresholds"]["theta_lost"] == th_adp

        for anc, pv in p_map.items():
            gain = g[f"gain_{anc}"].values
            evi_wb = pv * 0.30 * mt * wb - 0.02
            adp_mask = (wb > tl_adp) & (wb <= th_adp) & (evi_wb > 0)
            checks = [
                ("A6_Pure", evi_wb > 0),
                ("A6_Adaptive", adp_mask),
                ("C1_Pure", (pv * 0.30 * mt * xgb - 0.02) > 0),
                ("C2_Pure", (pv * 0.30 * mt * lr - 0.02) > 0),
                ("C3_Pure", (pv * 0.30 * mt * base_c - 0.02) > 0),
            ]
            for name, mask in checks:
                calc_prof = float(np.sum(gain[mask]))
                calc_k = int(np.sum(mask))
                exp_m = app["markets"][mk]["anchors"][anc]["metrics"][name]
                assert abs(calc_prof - exp_m["sample_profit"]) < 1e-9, f"{mk} {anc} {name}"
                assert calc_k == exp_m["count"], f"{mk} {anc} {name} count"

            a6_app = app["markets"][mk]["anchors"][anc]["metrics"]["A6_Baseline"]["sample_profit"]
            a6_base = base[mk]["anchors"][anc]["contacts"]["A6"]["sample_profit"]
            assert abs(a6_app - a6_base) < 1e-9

        # Tornado realized baseline == Table 5 A6 Visit sample_profit
        t_row = app["markets"][mk]["tornado_realized_baseline"][0]
        t_t5 = base[mk]["anchors"]["visit"]["contacts"]["A6"]["sample_profit"]
        assert abs(t_row["baseline_profit_aov"] - t_t5) < 1e-9
        assert abs(t_row["baseline_profit_per_1k"] - (t_t5 / n_test * 1000.0)) < 1e-9

        if mk == "uci":
            tl_row = [r for r in app["markets"][mk]["tornado_realized_baseline"] if r["parameter"] == "theta_lost"][0]
            assert tl_row["swing_aov"] == 0.0
            assert float(np.max(wb)) < 0.90

    print("PASS: All Study 1 Appendix v2 & Baseline Immutability checks passed (max dev < 1e-9)!")


if __name__ == "__main__":
    main()
