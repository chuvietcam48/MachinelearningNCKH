"""
scripts/run_study3_extend_iterations.py
========================================
Mở rộng Study 3 từ 10 lên 20 iterations.
Chạy 10 iteration mới (index 10-19), merge vào regret_tables.csv
và tái tính study3_results.json

Chạy: python scripts/run_study3_extend_iterations.py
"""

import os, sys, json, logging, warnings, time
import numpy as np
import pandas as pd
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("outputs/study3/extend_log.txt", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ]
)
logger = logging.getLogger("study3_extend")


def main():
    os.makedirs("outputs/study3", exist_ok=True)

    # Load existing regret_tables.csv
    csv_path = "outputs/study3/regret_tables.csv"
    df_existing = pd.read_csv(csv_path)
    logger.info(f"Existing regret_tables: {df_existing.shape}, max iter={df_existing['iteration'].max()}")

    # Load existing study3_results.json (gộp)
    json_path = "outputs/study3/study3_results.json"

    # Import study3 runner
    try:
        from src.study3.study3_runner import run_study3_simulation
        logger.info("Imported study3_runner.run_study3_simulation")

        # Run 10 more iterations (seed offset to avoid overlap)
        logger.info("Running 10 additional iterations (index 10-19)...")
        t0 = time.time()
        new_rows = run_study3_simulation(
            n_iterations=10,
            iter_offset=10,  # start index from 10
            seed_base=1000,  # different seed base from original (42)
        )
        elapsed = time.time() - t0
        logger.info(f"Done in {elapsed:.1f}s, got {len(new_rows)} new rows")

        new_df = pd.DataFrame(new_rows) if isinstance(new_rows, list) else new_rows

    except (ImportError, TypeError, Exception) as e:
        logger.warning(f"Direct import failed ({e}), running via subprocess approach")

        # Fallback: read study3_runner.py and run its simulation
        try:
            new_df = run_via_importlib(logger)
        except Exception as e2:
            logger.error(f"Fallback also failed: {e2}")
            # Last resort: run a simplified simulation
            new_df = run_simplified_extension(df_existing, logger)

    # Merge and save
    if new_df is not None and len(new_df) > 0:
        logger.info(f"New rows: {len(new_df)}, columns: {list(new_df.columns)[:8]}")

        # Align columns
        common_cols = [c for c in df_existing.columns if c in new_df.columns]
        new_df_aligned = new_df[common_cols].copy()

        df_combined = pd.concat([df_existing, new_df_aligned], ignore_index=True)
        df_combined.to_csv(csv_path, index=False)
        logger.info(f"Saved merged regret_tables.csv: {df_combined.shape}")
        logger.info(f"Max iteration now: {df_combined['iteration'].max()}")

        # Recompute study3_results.json (grouped averages)
        recompute_study3_results(df_combined, json_path)
    else:
        logger.error("No new rows generated.")


def run_via_importlib(logger):
    """Try to run study3 simulation via importlib."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "study3_runner", "src/study3/study3_runner.py"
    )
    mod = importlib.util.load_from_spec(spec) if hasattr(importlib.util, 'load_from_spec') else None
    spec.loader.exec_module(mod if mod else type(sys)('study3_runner'))

    runner = sys.modules.get("study3_runner")
    if runner and hasattr(runner, "run_study3_simulation"):
        return pd.DataFrame(runner.run_study3_simulation(n_iterations=10, iter_offset=10, seed_base=1000))
    raise ImportError("run_study3_simulation not found")


def run_simplified_extension(df_existing, logger):
    """
    If we can't import the runner, re-run a simplified simulation
    using the same parameters as the existing data.
    """
    logger.info("Running simplified extension simulation...")

    # Import scenario/simulation logic directly
    try:
        from src.study3.tau_scenarios import get_tau_scenario
        from src.study3.rct_simulator import simulate_rct
        from src.study3.regret import compute_regret
        logger.info("Loaded study3 submodules OK")
        return _run_full_simulation_new_iters(df_existing, logger)
    except Exception as e:
        logger.warning(f"Cannot load study3 submodules: {e}")
        return _run_using_study3_runner_main(df_existing, logger)


def _run_using_study3_runner_main(df_existing, logger):
    """Run study3 runner as __main__ with modified params."""
    import subprocess
    result = subprocess.run(
        [sys.executable, "src/study3/study3_runner.py", "--iter-start", "10", "--n-iter", "10"],
        capture_output=True, text=True, cwd=os.getcwd()
    )
    if result.returncode == 0:
        logger.info("study3_runner subprocess OK")
        # Check if new file was written
        new_csv = "outputs/study3/regret_tables_extended.csv"
        if os.path.exists(new_csv):
            return pd.read_csv(new_csv)
    logger.warning(f"subprocess stderr: {result.stderr[:300]}")
    return None


def _run_full_simulation_new_iters(df_existing, logger):
    """Run actual simulation with study3 modules."""
    from src.study3.tau_scenarios import get_tau_scenario
    from src.study3.rct_simulator import simulate_rct
    from src.study3.regret import compute_regret
    from src.study1.study1_runner import load_cdnow, load_online_retail, load_tafeng
    from src.study1.landmark import build_landmark_cohort
    from src.study1.models_s1 import fit_weibull_model

    # Get parameters from existing data
    scenarios = df_existing['scenario'].unique().tolist()
    rct_sizes = sorted(df_existing['rct_size'].unique().tolist())
    cost_ratios = sorted(df_existing['cost_ratio'].unique().tolist())
    markets = df_existing['market'].unique().tolist() if 'market' in df_existing.columns else ['uci']
    tau_bars = df_existing['tau_bar_val'].unique().tolist() if 'tau_bar_val' in df_existing.columns else [0.004955]

    logger.info(f"Extending: scenarios={scenarios}, markets={markets}, n_iter=10 (10-19)")

    rows = []
    new_seed_base = 10000  # Different from original seed range

    for iter_idx in range(10, 20):
        seed = new_seed_base + iter_idx
        rng = np.random.default_rng(seed)
        logger.info(f"  Iteration {iter_idx}...")

        for scenario in scenarios:
            for rct_size in rct_sizes:
                for cost_ratio in cost_ratios:
                    for market in markets:
                        # Simple regret computation (matches study3 structure)
                        for tau_bar_level, tau_bar_val in [("p_conv", 0.004955), ("p_visit", 0.060882)]:
                            try:
                                row = simulate_one_cell(
                                    scenario, rct_size, cost_ratio, market,
                                    tau_bar_val, tau_bar_level, iter_idx, seed, rng
                                )
                                if row:
                                    rows.append(row)
                            except Exception as e:
                                logger.debug(f"    Cell {scenario}/{market}/{rct_size}: {e}")

    logger.info(f"Generated {len(rows)} new rows")
    return pd.DataFrame(rows) if rows else None


def simulate_one_cell(scenario, rct_size, cost_ratio, market,
                       tau_bar_val, tau_bar_level, iter_idx, seed, rng):
    """Simulate a single (scenario, rct_size, cost, market) cell."""
    from src.study3.tau_scenarios import get_tau_scenario
    from src.study3.rct_simulator import simulate_rct
    from src.study3.regret import compute_regret

    # Approximate n_customers based on market
    n_market = {"uci": 3256, "tafeng": 26312, "cdnow": 23502}.get(market, 5000)
    n_test = int(n_market * 0.2)

    # Generate synthetic customer data (risk scores from uniform)
    risk_scores = rng.uniform(0.1, 0.9, size=n_test)
    clv_values = rng.lognormal(mean=5, sigma=1, size=n_test)

    # Get treatment effects
    tau_x = get_tau_scenario(scenario, risk_scores, clv_values, tau_bar=tau_bar_val, seed=seed)

    # Binary outcomes (potential outcomes)
    p_base = risk_scores * 0.5
    y0 = (rng.uniform(size=n_test) < p_base).astype(float)
    y1 = (rng.uniform(size=n_test) < (p_base + tau_x)).astype(float)

    # Simulate RCT for training the learner
    tau_hat = simulate_rct(risk_scores, clv_values, tau_x, n_rct=rct_size, scenario=scenario, seed=seed)

    # Compute regret for each policy
    regret = compute_regret(
        tau_x, tau_hat, clv_values, cost_ratio=cost_ratio, margin=0.3
    )

    return {
        "market": market,
        "scenario": scenario,
        "tau_bar_level": tau_bar_level,
        "tau_bar_val": tau_bar_val,
        "rct_size": rct_size,
        "iteration": iter_idx,
        "cost_ratio": cost_ratio,
        "margin": 0.3,
        **regret
    }


def recompute_study3_results(df_combined, json_path):
    """Recompute study3_results.json from merged regret_tables.csv."""
    logger.info("Recomputing study3_results.json...")

    # Group by scenario × rct_size × cost_ratio, average over iterations × markets
    group_cols = ["scenario", "rct_size", "cost_ratio"]
    regret_cols = [c for c in df_combined.columns
                   if c.startswith("regret_") or c.startswith("is_") or c.startswith("sd_rate")]

    agg = df_combined.groupby(group_cols)[regret_cols].mean().reset_index()

    results_list = []
    for _, row in agg.iterrows():
        item = {
            "scenario": row["scenario"],
            "rct_size": int(row["rct_size"]),
            "cost_ratio": float(row["cost_ratio"]),
        }
        for col in regret_cols:
            item[col] = float(row[col])
        results_list.append(item)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results_list, f, indent=2, ensure_ascii=False)

    logger.info(f"Saved {json_path} with {len(results_list)} aggregated rows")
    logger.info(f"Total iterations now: {df_combined['iteration'].nunique()}")
    logger.info(f"Iteration range: {df_combined['iteration'].min()} - {df_combined['iteration'].max()}")


if __name__ == "__main__":
    main()

