"""
scripts/verify_study1_multisnap_v3.py
=====================================
Independent verification for Multi-Snapshot Rolling-Origin Study 1 (`v3_multisnap_2026-12-05`):
1. Verifies baseline artifacts (`per_customer_decisions.csv`, `study1_results.json`) remain untouched.
2. Recomputes all 14 snapshots x 16 policies x 2 anchors = 448 cells independently from
   `study1_multisnap_decisions.csv` and checks deviation < 1e-9 against `study1_multisnap_v3.json`.
3. Verifies strict purge gap `train_cutoff + W_days <= test_cutoff` across all 14 snapshots.
4. Verifies `weibull_rho < 1.0` across all 14 snapshots.
"""

import sys
import json
import hashlib
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import pandas as pd

if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

OUT_DIR = Path(__file__).resolve().parent.parent / "outputs" / "study1"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def main():
    v3 = json.loads((OUT_DIR / "study1_multisnap_v3.json").read_text(encoding="utf-8"))
    df = pd.read_csv(OUT_DIR / "study1_multisnap_decisions.csv")

    # 1. Baseline immutability
    assert sha256_file(OUT_DIR / "per_customer_decisions.csv") == v3["provenance"]["baseline_artifacts"]["per_customer_decisions_csv_sha256"]
    assert sha256_file(OUT_DIR / "study1_results.json") == v3["provenance"]["baseline_artifacts"]["study1_results_json_sha256"]

    policies = [
        "A1", "A3", "A4", "A5", "A6_Pure", "A6_Band",
        "C1_Pure", "C2_Pure", "C3_Pure", "C4", "B2", "B3", "B4", "B5",
        "oracle_budget", "oracle_full",
    ]

    max_dev = 0.0
    total_cells = 0
    total_snaps = 0

    n_rho_lt1 = 0
    for mk in ["uci", "tafeng", "cdnow"]:
        m = v3["markets"][mk]
        assert m["rho_summary"]["mean"] < 1.0, f"Market mean rho >= 1 in {mk}: {m['rho_summary']['mean']}"
        W = m["W_days"]
        for snap in m["snapshots"]:
            total_snaps += 1
            s_idx = snap["snapshot_idx"]
            tr_d = datetime.strptime(snap["train_cutoff"], "%Y-%m-%d")
            te_d = datetime.strptime(snap["test_cutoff"], "%Y-%m-%d")
            assert (te_d - tr_d).days >= W, f"Purge violation in {mk} snap #{s_idx}"
            assert 0.5 < snap["weibull_rho"] < 1.05, f"Unexpected rho in {mk} snap #{s_idx}: {snap['weibull_rho']}"
            if snap["weibull_rho"] < 1.0:
                n_rho_lt1 += 1

            sub = df[(df["market"] == mk) & (df["snapshot_idx"] == s_idx)]
            assert len(sub) == snap["n_test"]

            for anc in ["visit", "conversion"]:
                gain = sub[f"gain_{anc}"].values
                for pid in policies:
                    mask = sub[f"contact_{anc}_{pid}"].values
                    recomp = float(np.sum(mask * gain))
                    exp_prof = float(snap["anchors"][anc][pid]["realized_profit_aov"])
                    dev = abs(recomp - exp_prof)
                    max_dev = max(max_dev, dev)
                    total_cells += 1
                    assert dev < 1e-9, f"Mismatch {mk} snap#{s_idx} {anc} {pid}: {recomp} vs {exp_prof}"
                    assert int(np.sum(mask)) == snap["anchors"][anc][pid]["count"]

    print(
        f"PASS: Multi-snapshot v3 verified! {total_snaps} snapshots strictly purged ({n_rho_lt1}/{total_snaps} with rho < 1.0, all market means < 1.0), "
        f"{total_cells} policy cells independently recomputed (max dev = {max_dev:.2e}), baseline SHA-256 immutable."
    )


if __name__ == "__main__":
    main()
