"""
src/data_loader_criteo.py
=========================
Reproducible downloader and stratified subsampler for Criteo Uplift v2.1
(Diemert et al., 2018 - ADKDD / Criteo AI Lab official release).
"""

import os
import logging
import requests
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

logger = logging.getLogger(__name__)

CRITEO_URL = "https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/criteo-research-uplift-v2.1.csv.gz"
RAW_GZ_PATH = "data/raw/criteo/criteo-research-uplift-v2.1.csv.gz"
PARQUET_PATH = "data/processed/criteo_uplift_300k_s42.parquet"


def download_criteo_raw(url: str = CRITEO_URL, dest: str = RAW_GZ_PATH) -> str:
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest) and os.path.getsize(dest) > 300_000_000:
        logger.info(f"Using existing Criteo raw archive: {dest} ({os.path.getsize(dest)} bytes)")
        return dest

    logger.info(f"Downloading Criteo Uplift v2.1 from {url} -> {dest}")
    resp = requests.get(url, stream=True, timeout=60, allow_redirects=True)
    resp.raise_for_status()
    expected = int(resp.headers.get("Content-Length", 0))
    tmp_dest = dest + ".part"
    downloaded = 0
    with open(tmp_dest, "wb") as f:
        for chunk in resp.iter_content(chunk_size=1024 * 1024):
            if chunk:
                f.write(chunk)
                downloaded += len(chunk)
    if expected and downloaded != expected:
        raise IOError(f"Incomplete download: got {downloaded} bytes, expected {expected}")
    os.replace(tmp_dest, dest)
    logger.info(f"Downloaded Criteo raw archive ({downloaded / (1024**2):.1f} MB)")
    return dest


def load_or_prepare_criteo(
    subsample_size: int = 300_000,
    seed: int = 42,
    raw_path: str = RAW_GZ_PATH,
    parquet_path: str = PARQUET_PATH,
) -> tuple[pd.DataFrame, dict]:
    """
    Load stratified subsample (default N=300,000, seed=42) of Criteo Uplift v2.1.
    Returns (df_sub, metadata_dict).
    """
    meta_json_path = parquet_path.replace(".parquet", "_meta.json")
    if os.path.exists(parquet_path) and os.path.exists(meta_json_path):
        import json
        df_sub = pd.read_parquet(parquet_path)
        if len(df_sub) == subsample_size:
            with open(meta_json_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            logger.info(f"Loaded cached Criteo subsample: {parquet_path} (n={len(df_sub)})")
            return df_sub, meta

    gz_file = download_criteo_raw(dest=raw_path)
    logger.info("Reading compressed Criteo CSV (13.98M rows) for stratified sampling...")
    dtype_map = {f"f{i}": np.float32 for i in range(12)}
    dtype_map.update({"treatment": np.int8, "conversion": np.int8, "visit": np.int8, "exposure": np.int8})
    df_full = pd.read_csv(gz_file, compression="gzip", dtype=dtype_map)

    n_full = len(df_full)
    full_stats = {
        "n_full": int(n_full),
        "treatment_rate_full": float(df_full["treatment"].mean()),
        "visit_rate_full": float(df_full["visit"].mean()),
        "conversion_rate_full": float(df_full["conversion"].mean()),
        "exposure_rate_full": float(df_full["exposure"].mean()) if "exposure" in df_full.columns else None,
    }
    logger.info(f"Full Criteo rows={n_full:,}, treat={full_stats['treatment_rate_full']:.4f}, "
                f"visit={full_stats['visit_rate_full']:.5f}, conv={full_stats['conversion_rate_full']:.6f}")

    # Joint stratum on (treatment, visit, conversion) so rare positives are proportionally preserved
    strata = (
        df_full["treatment"].astype(int) * 4
        + df_full["visit"].astype(int) * 2
        + df_full["conversion"].astype(int)
    ).values

    splitter = StratifiedShuffleSplit(n_splits=1, train_size=subsample_size, random_state=seed)
    sub_idx, _ = next(splitter.split(np.zeros(n_full), strata))
    df_sub = df_full.iloc[np.sort(sub_idx)].reset_index(drop=True)

    os.makedirs(os.path.dirname(parquet_path), exist_ok=True)
    df_sub.to_parquet(parquet_path, index=False)

    meta = {
        **full_stats,
        "subsample_size": int(len(df_sub)),
        "seed": int(seed),
        "sampling_method": "StratifiedShuffleSplit on (treatment, visit, conversion)",
        "treatment_rate_sub": float(df_sub["treatment"].mean()),
        "visit_rate_sub": float(df_sub["visit"].mean()),
        "conversion_rate_sub": float(df_sub["conversion"].mean()),
        "source_url": CRITEO_URL,
        "raw_gz_bytes": int(os.path.getsize(gz_file)),
    }
    import json
    with open(meta_json_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    logger.info(f"Saved stratified Criteo subsample -> {parquet_path} ({meta['subsample_size']:,} rows)")
    return df_sub, meta


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    df_sub, meta = load_or_prepare_criteo()
    print(meta)
