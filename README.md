# Bounded Contribution of LLM-Derived Aspect Descriptors to Customer Re-Engagement Timing: An Equivalence Analysis
### *DSIT 2026 Replication Package and Reference Implementation*

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22847042.svg)](https://doi.org/10.5281/zenodo.22847042)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

This repository contains the official replication codebase and dataset artifacts for the paper:
> **"Bounded Contribution of LLM-Derived Aspect Descriptors to Customer Re-Engagement Timing: An Equivalence Analysis"**  
> *Published / Presented at DSIT 2026*.  
> **Permanent Archival DOI:** [https://doi.org/10.5281/zenodo.22847042](https://doi.org/10.5281/zenodo.22847042)

---

## 🎯 Reproducing the DSIT 2026 Paper

All primary empirical results, two one-sided tests (TOST) for statistical equivalence, tables, and figures reported in the paper are reproducible directly from the scripts and artifacts in this repository:

### 1. Published Datasets & LLM Aspect Annotations
* **LLM Aspect Annotation File (`data/artifacts/semantic_labels/mass_results_v224_qa.jsonl`)**:
  Contains all 2,067 successfully parsed records produced by the Gemini-based ABSA extraction pipeline (prompt version v2.2.4, taxonomy v2.2.4, `gemini-2.5-flash`). Each record contains the item ID, provider extraction targets, final aspect-polarity tuples, review mixed flags, and model metadata. All personal API key hashes and raw customer review texts have been sanitized.
* **Episodic Snapshot Parquet (`data/artifacts/semantic_labels/verified_episode_snapshots_h270_v1.parquet`)**:
  Base cohort dataset of customer review episodes constructed under the 14-day anchored observation window and 270-day follow-up horizon.

### 2. Cohort Construction & Feature Engineering
* **Raw Review Episode Grouping (`src/cohort/cohort_builder.py`)**:
  Reference algorithm for clustering sequential customer reviews into engagement episodes using an anchored 14-day window ($t - t_{\text{start}} \le 14\text{ days}$).
* **Dataset Construction & Feature Extraction (`src/pipeline/02_dataset_construction.py`)**:
  Applies eligibility filters, extracts the 12 behavioral features (Model A), merges the 33 semantic aspect features (Model C), and partitions data chronologically into train / validation / test splits (768 / 164 / 159 episodes; 73 events in the test split).

### 3. Empirical Equivalence Tests & Table IV (Group Ablation)
* **Ablation Bootstrap Analysis (`scripts/ablation_harrell_cluster_bootstrap.py`)**:
  Implements the exact procedure specified in the manuscript:
  - Metric: Harrell Concordance Index (`sksurv.metrics.concordance_index_censored`).
  - Resampling: Customer-level (reviewer ID) cluster bootstrap ($B = 500$ resamples, seed = 42).
  - Models: Evaluates Model A vs. Model A + each of the 6 disjoint descriptor groups (33 total semantic variables), plus the full semantic block $\Delta C$ and $\Delta \text{AUC}_{270\text{d}}$.
  - Output: Exports all point estimates and 95% bootstrap confidence intervals directly to `results/ablation_33_groups.json`.

```bash
# Run the Table IV group ablation equivalence test
python scripts/ablation_harrell_cluster_bootstrap.py
```

### 4. Single-Panel Forest Plot (Figure 2)
* **Plotting Script (`generate_forest_plot.py` / `scripts/generate_single_panel_forest_plot.py`)**:
  Reads directly from `results/ablation_33_groups.json` and generates the publication-ready, single-panel forest plot showing $\Delta C$ equivalence bands ($\pm 0.03$), $\Delta \text{AUC}$ band ($\pm 0.04$), hollow marker for the out-of-margin Conflict group, and sparse-group dagger indicators.
  - Outputs: `images/forest_plot.pdf` (used in LaTeX `main_short.tex`), `figures/forest_plot.pdf`, and `figures/forest_plot.png`.

```bash
# Generate Figure 2 from computed results
python generate_forest_plot.py
```

---

## 🚀 Overview of the Decision Framework
This framework evaluates customer re-engagement timing and retention policy design under standard behavioral signals and optional semantic signals derived from natural language reviews:
- **Survival Engine**: Vectorized behavioral extraction and precision CoxPH/Weibull survival models.
- **Semantic Extension**: Extracts trajectory-aware semantic signals (aspect sentiment, conflict, streaks, dominance, dispersion) when textual reviews are available.
- **Equivalence Analysis**: Establishes whether rich semantic descriptors offer meaningful discrimination gains over simple behavioral baselines under pre-registered equivalence margins ($\Delta C \in [-0.03, +0.03]$, $\Delta \text{AUC} \in [-0.04, +0.04]$).

---

## 🛠️ Installation

### 1. Prerequisites
- Python 3.10+
- Git

### 2. Setup
```bash
# Clone repository
git clone https://github.com/chuvietcam48/MachinelearningNCKH.git
cd MachinelearningNCKH

# Create virtual environment (recommended)
python -m venv .venv
# Activate: Windows -> .venv\Scripts\activate | Linux/Mac -> source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## 🧪 Running the Separate Studies 1–4 Pipeline

> **Scope:** The numbered Studies 1–4 below are the JOItmC research workflows under `scripts/`, `src/study3/`, and `outputs/study1`–`outputs/study4`. They are **separate from** the DSIT 2026 replication steps at the top of this README and from the E0–E4 experiment plan in `experiments/00_master_plan.md`.

### Environment and data prerequisites

Run commands from the repository root. Python 3.10 or later and Git are required. The repository's `requirements.txt` is a broad, pinned environment inventory; it does not currently declare `econml`, which the Study 2 causal-forest implementation imports. If it is missing, install a release compatible with the pinned scikit-learn version in a dedicated environment, then run `python -m pip check`. Do not add API credentials to Git or to this README.

```powershell
# Windows PowerShell, from the cloned repository directory
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python --version
```

On macOS/Linux, activate with `source .venv/bin/activate`. For development checks, install `requirements-dev.txt` instead of `requirements.txt` (it includes the latter plus notebook/test tools). A fresh full installation and the complete four-study suite have not been verified as a single clean-environment run; use a dedicated environment and review each study's prerequisites below.

The empirical market datasets used by Studies 1 and 3 are expected at `data/raw/Online Retail.xlsx`, `data/raw/ta_feng_all_months_merged.csv`, and `data/raw/cdnow.csv`. Study 2 additionally uses the checked-in Hillstrom data, X5 RetailHero data/cache, and Criteo data/cache. If its Criteo cache is unavailable, the loader downloads the full source archive before building the 300,000-row cache; allow network access, time, and disk space. Study 4's frozen analyses use existing cohort/annotation artifacts; new Gemini annotation is optional, requires a valid provider key and network access, and is not required for the frozen-artifact runs described here.

### Run order and commands

The dependency order for refreshed outputs is **Study 2 → Study 1 → Study 3**. Study 1 requires Study 2's `outputs/study2/causal_params.json`; Study 3 uses those calibration anchors when present. Study 4 is independent. Check the output file timestamps and run logs before treating an existing result as current.

1. **Study 2 — causal uplift.** Runs S/T/X/DR learners and causal forest on Hillstrom, X5, and Criteo, then writes causal calibration parameters used downstream. Ensure the `econml` causal-forest dependency is available and compatible before starting. Criteo may require a large download. This command rewrites `outputs/study2/run_log.txt` and result files, so preserve existing outputs first.

  ```powershell
  # Only if econml is absent, and only after checking compatibility with scikit-learn
  python -m pip install econml
  python -m pip check
  python scripts/run_study2_full.py
  ```

2. **Study 1 — empirical retention decisions.** Requires a complete, current Study 2 output. The final runner archives files from `outputs/study1/` into `outputs/_prev/study1_legacy_versions/`; if a same-named archive file already exists it is replaced. Back up both directories before running.

  ```powershell
  python scripts/run_study1_final.py
  ```

3. **Study 3 — semi-synthetic regret.** Uses the three Study 1 market datasets and Study 2 anchors; frozen Study 1 decision rules and market statistics are optional inputs with source-code fallbacks. The runner's default is **10 iterations** and writes to the existing Study 3 output paths. The current checked-in result artifacts represent **20 iterations**, so do not run the default command over them if those results must be preserved. There is no verified command-line option for setting 20 iterations; the callable is `run_study3_pipeline(n_iterations=...)` in `src/study3/study3_runner.py`. Run an intentional new analysis only after backing up or isolating `outputs/study3/`.

  ```powershell
  python -c "from src.study3.study3_runner import run_study3_pipeline; run_study3_pipeline(n_iterations=20)"
  ```

4. **Study 4 — semantic, annotation, and power analyses.** There is no verified single command that rebuilds every Study 4 cohort, annotation, and analysis end-to-end. The existing category noise-power analysis can be rerun only when `outputs/study4/eligible_cohort_Grocery_and_Gourmet_Food.parquet` and `outputs/study4/eligible_cohort_CDs_and_Vinyl.parquet` are present. It overwrites the power result JSON files. This is a **33-Gaussian-noise-feature null-power check**, not an evaluation of actual LLM semantic descriptors.

  ```powershell
  python scripts/run_study4_power_check.py
  ```

  For the separate frozen DSIT Table IV ablation, use `python scripts/ablation_harrell_cluster_bootstrap.py`; this is not a full Study 4 rerun. Do not start new LLM annotation unless provider credentials, quota, and data handling have been checked.

### Current status snapshot (checked 2026-12-28)

This is the state of the artifacts currently in the repository, **not** a claim that all four studies have been rerun from a clean environment. Recheck timestamps after every run.

| Study | Current artifact evidence | Status / next action |
|---|---|---|
| **1** | Latest completed extension report is dated 2026-12-16 and documents 14 rolling-origin snapshots, SHAP, and 1,000-round CRN Monte Carlo. The unified `run_study1_final.py` runner is newer, but has no matching completion output. | Substantial earlier results exist; the newest locked runner is **not verified as run**. Back up prior outputs, complete Study 2 first, then run and confirm the new log/result files. |
| **2** | `outputs/study2/run_log.txt` was last written 2026-12-28 and ends after the causal-forest result for Hillstrom `womens_vs_control` / `spend`; it does not show the remaining branches, X5, or Criteo completing. The saved `causal_params.json` is dated 2026-11-15. | **Latest run incomplete; saved calibration is stale relative to that run.** Resolve/verify dependencies, rerun, and confirm the runner reaches its completion message and refreshes the result files before using them downstream. |
| **3** | `outputs/study3/regret_tables.csv` and `study3_results.json` are dated 2026-11-09; the result table contains 5,040 rows across iterations 0–19. The runner defaults to 10 iterations, and its summary describes the older design. | Existing 20-iteration results are present, but the code/summary defaults do not match them. Preserve them before any rerun and document the chosen iteration count. |
| **4** | `study4_results.json` is dated 2026-11-08, the summary 2026-11-04, and the combined noise-power file 2026-10-04. Fixed-taxonomy Amazon equivalence does not fit wholly inside the stated ±0.03 interval; the original-parquet Amazon cohort does. Olist has few test events and a wide interval. | Existing analyses are mixed and older than Study 1/2 work. Noise-power results are null simulations, not evidence for actual LLM descriptor value. No single turnkey full-study rerun is verified. |

Useful status files include `outputs/study1/study1_extensions_v4_summary.md`, `outputs/study2/run_log.txt`, `outputs/study2/study2_summary.md`, `outputs/study3/study3_summary.md`, and `outputs/study4/study4_summary.md`. Inspect logs and file timestamps rather than relying on a summary alone.

## 📂 Project Structure

```
MachinelearningNCKH/
├── data/
│   └── artifacts/
│       └── semantic_labels/
│           ├── mass_results_v224_qa.jsonl                 # Published LLM ABSA annotations (2,067 records)
│           └── verified_episode_snapshots_h270_v1.parquet # Episode snapshot cohort
├── src/
│   ├── cohort/
│   │   └── cohort_builder.py                              # Anchored episode clustering reference script
│   ├── pipeline/
│   │   ├── 02_dataset_construction.py                     # Episodic dataset construction & splitting
│   │   └── 03_survival_model.py                           # Baseline survival modeling
│   └── framework/
│       ├── behavior_engine.py                             # Behavioral feature extraction
│       └── survival_engine.py                             # CoxPH wrapper with penalizer=0.001
├── scripts/
│   ├── ablation_harrell_cluster_bootstrap.py              # Harrell C + customer-cluster bootstrap (Table IV)
│   ├── reproduce_ablation_33.py                           # Standalone 33-feature partition ablation verification
│   └── generate_single_panel_forest_plot.py               # Mirror of publication forest plot generator
├── results/
│   └── ablation_33_groups.json                            # Computed bootstrap results for Table IV and Fig. 2
├── images/
│   └── forest_plot.pdf                                    # Single-panel Figure 2 included by LaTeX
├── figures/
│   ├── forest_plot.pdf                                    # High-resolution vector plot
│   └── forest_plot.png                                    # 300 DPI preview image
├── generate_forest_plot.py                                # Figure 2 generator script
├── .zenodo.json                                           # Zenodo archival deposit metadata
├── README.md
└── requirements.txt
```

---

## 📊 Key Results (Amazon Case Study Summary)

* **Cohort Partitioning:** 1,091 total episodes chronologically partitioned into 768 training, 164 validation, and 159 test episodes (**73 true re-engagement events** in the test split).
* **Model Discrimination:**
  * Model A (Behavioral, 12 features): Harrell $C = 0.7540$ (95% CI $[0.693, 0.816]$), $\text{AUC}_{270\text{d}} = 0.7848$ (95% CI $[0.706, 0.858]$).
  * Model C (Behavioral + Semantic, 45 features): Harrell $C = 0.7576$ (95% CI $[0.697, 0.821]$), $\text{AUC}_{270\text{d}} = 0.7806$ (95% CI $[0.706, 0.852]$).
* **Paired Incremental Gains:**
  * $\Delta C = +0.0036$ (95% CI $[-0.0216, +0.0282]$, rounds to $[-0.022, +0.028]$). Falls entirely within the equivalence margin $[-0.03, +0.03]$.
  * $\Delta \text{AUC} = -0.0042$ (95% CI $[-0.0362, +0.0281]$, rounds to $[-0.036, +0.028]$). Falls entirely within the equivalence margin $[-0.04, +0.04]$.
* **Descriptor Group Ablation (Table IV):**
  Five of six groups fall strictly inside the $\pm 0.03$ margin. Only the sparse Conflict group (3 features) exceeds the margin ($[-0.035, +0.003]$), driven by extreme sparsity rather than predictive utility.

---

## 📝 Reference Notes

### 1. Cohort Construction Alignment (Anchored Episode Window)
* **Episode Clustering Logic (`src/cohort/cohort_builder.py`)**: Synchronized to the exact anchored window rule used in the published snapshot dataset (`verified_episode_snapshots_h270_v1.parquet`). Reviews by the same customer occurring within 14 days of the episode's initial review date ($t - t_{\text{start}} \le 14\text{ days}$) are aggregated into a single engagement episode, capping `episode_duration` at 14.0 days by construction.

### 2. Artifact Audit & Model Serialization Notice
* **Gate 10 Baseline Artifacts (`outputs/amazon_v5_rebuild/gate10_baseline/`)**: Explanatory note added (`README_MODELS.md`) clarifying that legacy serialized `.pkl` files reflect exploratory ElasticNet (`CoxnetSurvivalAnalysis`) checkpoints, whereas all official reported tables and ablation tests utilize `lifelines.CoxPHFitter` with pre-registered small ridge penalties ($\lambda = 0.001$).
