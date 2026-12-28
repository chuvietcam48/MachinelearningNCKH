"""
scripts/build_study4_grocery_cohort.py
======================================
Builds the clean, outcome-blind cohort for Amazon Grocery & Gourmet Food
according to Master Plan Final Section 8.1.
Saves cohort to outputs/study4/cohort_grocery_clean.parquet.
"""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.study4.cohort_builder import stream_amazon_reviews, build_customer_episodes, extract_clean_cohort

def main():
    raw_path = ROOT_DIR / "data" / "amazon_reviews" / "Grocery_and_Gourmet_Food.json.gz"
    out_dir = ROOT_DIR / "outputs" / "study4"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "cohort_grocery_clean.parquet"
    
    print("=" * 70)
    print("  BUILDING CLEAN COHORT: AMAZON GROCERY & GOURMET FOOD (STUDY 4)")
    print("=" * 70)
    
    # 1. Stream reviews (streaming up to 250k reviews to get 10k clean eligible episodes)
    df_rev = stream_amazon_reviews(str(raw_path), max_reviews=250000)
    max_d = df_rev["date"].max()
    print(f"Observation window: {df_rev['date'].min().date()} to {max_d.date()}")
    
    # 2. Build customer episodes (< 14 days apart)
    episodes = build_customer_episodes(df_rev, episode_gap_days=14)
    
    # 3. Extract clean outcome-blind cohort
    cohort = extract_clean_cohort(
        episodes,
        dataset_max_date=max_d,
        followup_window_days=270,
        sample_size=10000,
        seed=42,
    )
    
    # 4. Save to parquet
    cohort.to_parquet(out_file, index=False)
    print(f"\nSaved clean cohort ({len(cohort)} episodes) -> {out_file}")
    
    # 5. Summary metrics
    print("\nCohort Summary:")
    print(f"  Total episodes: {len(cohort)}")
    print(f"  Event count (re-engaged <= 270d): {cohort['event'].sum()} ({cohort['event'].mean():.2%})")
    print(f"  Censored count (churned > 270d): {cohort['churn_270'].sum()} ({cohort['churn_270'].mean():.2%})")
    print(f"  Duration: min={cohort['duration'].min()}, median={cohort['duration'].median()}, max={cohort['duration'].max()}")
    print("\nSplit breakdown:")
    for sp in ["train", "val", "test"]:
        sub = cohort[cohort["split"] == sp]
        print(f"  {sp.upper()}: {len(sub)} episodes | event rate = {sub['event'].mean():.2%} | {sub['f_i'].min().date()} to {sub['f_i'].max().date()}")

if __name__ == "__main__":
    main()
