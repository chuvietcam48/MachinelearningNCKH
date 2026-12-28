"""
scripts/build_study4_cohort_stream.py
=====================================
Ultra-Low-RAM Streaming Cohort Builder for Study 4 (Amazon Reviews 2018).
Uses SQLite index on disk to guarantee Peak Python RAM << 2.5 GB (typically < 100 MB).

Categories:
1. Grocery_and_Gourmet_Food
2. CDs_and_Vinyl
"""

import datetime
import gzip
import json
import logging
import sqlite3
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("cohort_stream")

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "amazon_reviews"
OUTPUT_DIR = ROOT_DIR / "outputs" / "study4"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def process_category(cat_name: str, file_name: str, max_lines: int = None) -> Dict[str, Any]:
    file_path = DATA_DIR / file_name
    if not file_path.exists():
        raise FileNotFoundError(f"Missing raw review file: {file_path}")

    logger.info(f"==================================================")
    logger.info(f"Processing Category: {cat_name} ({file_name})")
    logger.info(f"==================================================")

    tracemalloc.start()
    t_start = time.time()

    # Step 1: Disk-backed SQLite DB for indexing
    db_path = OUTPUT_DIR / f"temp_{cat_name}.db"
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("PRAGMA synchronous = OFF;")
    cur.execute("PRAGMA journal_mode = OFF;")
    cur.execute("PRAGMA temp_store = FILE;")
    cur.execute("PRAGMA cache_size = -200000;")  # 200 MB cache limit
    cur.execute("CREATE TABLE reviews (uid TEXT, t INTEGER, r REAL);")

    logger.info("Pass 1: Streaming gzip file into SQLite table...")
    batch = []
    total_lines = 0
    valid_lines = 0
    data_end = 0

    with gzip.open(file_path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            total_lines += 1
            if max_lines and total_lines > max_lines:
                break
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue

            uid = obj.get("reviewerID")
            unix_time = obj.get("unixReviewTime")
            rating = obj.get("overall")

            if uid and unix_time is not None and rating is not None:
                t_int = int(unix_time)
                r_flt = float(rating)
                if t_int > data_end:
                    data_end = t_int
                batch.append((uid, t_int, r_flt))
                valid_lines += 1

                if len(batch) >= 100000:
                    cur.executemany("INSERT INTO reviews VALUES (?, ?, ?);", batch)
                    batch.clear()

        if batch:
            cur.executemany("INSERT INTO reviews VALUES (?, ?, ?);", batch)
            batch.clear()
        conn.commit()

    t_ingest = time.time() - t_start
    cur_mem, peak_ingest = tracemalloc.get_traced_memory()
    logger.info(f"Ingested {valid_lines:,} valid reviews ({total_lines:,} lines) in {t_ingest:.2f}s. Peak RAM: {peak_ingest / 1024 / 1024:.2f} MB")
    logger.info(f"Global data_end: {data_end} ({datetime.datetime.fromtimestamp(data_end, datetime.timezone.utc).strftime('%Y-%m-%d %H:%M:%S')})")

    # Step 2: Indexing by user and timestamp
    logger.info("Creating index on (uid, t)...")
    t_idx0 = time.time()
    cur.execute("CREATE INDEX idx_user_time ON reviews (uid, t);")
    conn.commit()
    logger.info(f"Index created in {time.time() - t_idx0:.2f}s.")

    # Get total unique users
    cur.execute("SELECT COUNT(DISTINCT uid) FROM reviews;")
    total_unique_users = cur.fetchone()[0]
    logger.info(f"Total unique customers: {total_unique_users:,}")

    # Step 3: Stream sorted records user-by-user and evaluate episodes
    logger.info("Pass 2: Streaming user timelines, forming episodes, and evaluating eligibility...")
    t_ep0 = time.time()
    SEC_14D = 14 * 86400
    SEC_270D = 270 * 86400

    cur.execute("SELECT uid, t, r FROM reviews ORDER BY uid, t;")

    eligible_records = []
    # Fields: [uid, ep_idx, f_i, year, event, duration, prior_revs, cur_revs, prior_eps]

    current_uid = None
    user_revs = []

    def evaluate_user(uid: str, revs: List[Tuple[int, float]]):
        n_r = len(revs)
        if n_r < 2:
            return

        # Form episodes (< 14 days gap)
        episodes = []
        c_start = revs[0][0]
        c_end = revs[0][0]
        c_count = 1

        for i in range(1, n_r):
            t_curr = revs[i][0]
            if t_curr - c_end < SEC_14D:
                c_end = t_curr
                c_count += 1
            else:
                episodes.append((c_start, c_end, c_count))
                c_start = t_curr
                c_end = t_curr
                c_count = 1
        episodes.append((c_start, c_end, c_count))

        n_eps = len(episodes)
        if n_eps < 2:
            return

        prior_cum = 0
        for ep_i in range(n_eps):
            ep_start, ep_end, ep_cnt = episodes[ep_i]
            if ep_i >= 1:
                # Eligibility:
                # 1. >=1 prior episode (ep_i >= 1)
                # 2. data_end - ep_end >= 270 days
                if (data_end - ep_end) >= SEC_270D:
                    # Outcome:
                    if ep_i + 1 < n_eps:
                        next_start = episodes[ep_i + 1][0]
                        gap = next_start - ep_end
                        if gap <= SEC_270D:
                            ev = 1
                            dur = max(14, int(round(gap / 86400.0)))
                        else:
                            ev = 0
                            dur = 271
                    else:
                        ev = 0
                        dur = 271

                    yr = datetime.datetime.fromtimestamp(ep_end, datetime.timezone.utc).year
                    eligible_records.append((uid, ep_i, ep_end, yr, ev, dur, prior_cum, ep_cnt, ep_i))

            prior_cum += ep_cnt

    row_count = 0
    for uid, t, r in cur:
        row_count += 1
        if uid != current_uid:
            if current_uid is not None:
                evaluate_user(current_uid, user_revs)
            current_uid = uid
            user_revs = [(t, r)]
        else:
            user_revs.append((t, r))

    if current_uid is not None and user_revs:
        evaluate_user(current_uid, user_revs)

    conn.close()
    if db_path.exists():
        db_path.unlink()

    cur_mem, peak_total = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    logger.info(f"Timeline streaming finished in {time.time() - t_ep0:.2f}s. Total eligible episodes: {len(eligible_records):,}. Peak RAM: {peak_total / 1024 / 1024:.2f} MB")

    # Step 4: Summary calculations
    df_eligible = pd.DataFrame(
        eligible_records,
        columns=["uid", "ep_idx", "f_i", "year", "event", "duration", "prior_rev_count", "cur_ep_rev_count", "prior_ep_count"]
    )

    n_eligible = len(df_eligible)
    n_unique_cust = df_eligible["uid"].nunique() if n_eligible > 0 else 0
    event_rate_overall = float(df_eligible["event"].mean()) if n_eligible > 0 else 0.0

    logger.info(f"Eligible Episodes: {n_eligible:,}")
    logger.info(f"Eligible Customers: {n_unique_cust:,}")
    logger.info(f"Overall Event Rate: {event_rate_overall:.4f}")

    # Event rate by year
    year_stats = {}
    if n_eligible > 0:
        for yr, grp in df_eligible.groupby("year"):
            year_stats[int(yr)] = {
                "n_episodes": int(len(grp)),
                "n_events": int(grp["event"].sum()),
                "event_rate": float(grp["event"].mean()),
            }

    # Distribution of prior_review_count
    prior_rev_quantiles = {}
    if n_eligible > 0:
        p_s = df_eligible["prior_rev_count"]
        prior_rev_quantiles = {
            "min": int(p_s.min()),
            "p25": float(p_s.quantile(0.25)),
            "p50_median": float(p_s.median()),
            "p75": float(p_s.quantile(0.75)),
            "p90": float(p_s.quantile(0.90)),
            "p95": float(p_s.quantile(0.95)),
            "max": int(p_s.max()),
            "mean": float(p_s.mean()),
        }

    # Labeling Grid: N in {5k, 10k, 20k} x K in {Full, 20, 10}
    labeling_grid = {}
    np.random.seed(42)
    for N in [5000, 10000, 20000]:
        if n_eligible < N:
            sample_df = df_eligible.copy()
            actual_n = n_eligible
        else:
            sample_idx = np.random.choice(n_eligible, size=N, replace=False)
            sample_df = df_eligible.iloc[sample_idx]
            actual_n = N

        sampled_uids = set(sample_df["uid"].unique())

        labeling_grid[f"N_{N}"] = {
            "requested_N": N,
            "actual_N": actual_n,
            "unique_customers": len(sampled_uids),
            "sampled_events": int(sample_df["event"].sum()),
            "sampled_event_rate": float(sample_df["event"].mean()),
            "K_full": int((sample_df["cur_ep_rev_count"] + sample_df["prior_rev_count"]).sum()),
            "K_20": int((sample_df["cur_ep_rev_count"] + np.minimum(sample_df["prior_rev_count"], 20)).sum()),
            "K_10": int((sample_df["cur_ep_rev_count"] + np.minimum(sample_df["prior_rev_count"], 10)).sum()),
        }

    # Save sampled episodes dataframe for power checks
    df_eligible.to_parquet(OUTPUT_DIR / f"eligible_cohort_{cat_name}.parquet", index=False)

    res = {
        "category": cat_name,
        "file": file_name,
        "total_lines": total_lines,
        "valid_lines": valid_lines,
        "total_customers": total_unique_users,
        "data_end_unix": int(data_end),
        "data_end_date": datetime.datetime.fromtimestamp(data_end, datetime.timezone.utc).strftime("%Y-%m-%d"),
        "peak_ram_mb": float(peak_total / 1024 / 1024),
        "elapsed_sec": float(time.time() - t_start),
        "eligible_episodes": n_eligible,
        "eligible_customers": n_unique_cust,
        "overall_event_rate": event_rate_overall,
        "year_stats": year_stats,
        "prior_review_distribution": prior_rev_quantiles,
        "labeling_grid": labeling_grid,
    }

    out_json = OUTPUT_DIR / f"cohort_summary_{cat_name}.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    logger.info(f"Saved cohort summary to: {out_json}")

    return res


def main():
    logger.info("Starting Study 4 Low-RAM Cohort Streaming Builder...")
    categories = [
        ("Grocery_and_Gourmet_Food", "Grocery_and_Gourmet_Food.json.gz"),
        ("CDs_and_Vinyl", "CDs_and_Vinyl.json.gz"),
    ]

    all_res = {}
    for cat, fn in categories:
        all_res[cat] = process_category(cat, fn)

    master_path = OUTPUT_DIR / "study4_cohort_all_categories.json"
    with open(master_path, "w", encoding="utf-8") as f:
        json.dump(all_res, f, indent=2)
    logger.info(f"ALL DONE! Master results saved to: {master_path}")


if __name__ == "__main__":
    main()
