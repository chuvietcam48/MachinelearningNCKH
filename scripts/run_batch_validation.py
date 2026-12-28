"""
scripts/run_batch_validation.py
===============================
Batching Validation & Schema Benchmark for Gemini (Step 2 & 3).
Tests b = 1, b = 10, b = 20 on 100 stratified reviews.
Category x Rating: (50 Grocery + 50 CDs, 10 per rating 1..5).

Measures:
- Valid JSON rate.
- ID completeness rate.
- Micro-F1 and Cohen's kappa on the 16 binary pairs (8 aspects x 2 polarities) vs b=1.
- Position-wise agreement within batch.
- Input & Output tokens per review.
- Threshold selection: Largest b with micro-F1 >= 0.90 and valid JSON >= 98%.
"""

import gzip
import json
import logging
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import pandas as pd
from google import genai
from google.genai import types
from sklearn.metrics import cohen_kappa_score, f1_score

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("batch_val")

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "amazon_reviews"
OUTPUT_DIR = ROOT_DIR / "outputs" / "study4"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ASPECTS = [
    "Domain_Experience",
    "Product_Performance_Usability",
    "Product_Condition_Quality",
    "Packaging_Presentation",
    "Delivery_Fulfillment",
    "Customer_Service_Returns",
    "Listing_Expectation_Compatibility",
    "Price_Value",
]
ALL_PAIRS = [f"{asp}|{pol}" for asp in ASPECTS for pol in ["positive", "negative"]]

COMPACT_SYSTEM_PROMPT = """You are an aspect-based sentiment extractor.
Predefined aspects:
1. Domain_Experience
2. Product_Performance_Usability
3. Product_Condition_Quality
4. Packaging_Presentation
5. Delivery_Fulfillment
6. Customer_Service_Returns
7. Listing_Expectation_Compatibility
8. Price_Value

For each review ID, output ONLY the aspects that are clearly mentioned with their polarity as "Aspect|positive" or "Aspect|negative". If no aspects are mentioned, provide an empty list.
Return strictly valid JSON with root key "reviews" mapping review IDs to lists of "Aspect|polarity" strings."""


def sample_100_stratified_reviews() -> List[Dict[str, Any]]:
    logger.info("Sampling 100 stratified reviews (50 Grocery + 50 CDs, 10 per rating 1..5)...")
    samples = []
    configs = [
        ("Grocery", "Grocery_and_Gourmet_Food.json.gz", 50),
        ("CDs", "CDs_and_Vinyl.json.gz", 50),
    ]

    for cat_name, fn, target_total in configs:
        file_path = DATA_DIR / fn
        needed = {1.0: 10, 2.0: 10, 3.0: 10, 4.0: 10, 5.0: 10}
        collected = {1.0: 0, 2.0: 0, 3.0: 0, 4.0: 0, 5.0: 0}

        with gzip.open(file_path, "rt", encoding="utf-8", errors="replace") as f:
            for idx, line in enumerate(f):
                if sum(collected.values()) >= target_total:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    rt = float(obj.get("overall", 0))
                    text = str(obj.get("reviewText", "")).strip()
                    summary = str(obj.get("summary", "")).strip()
                    full_text = f"{summary} - {text}".strip()

                    if rt in needed and collected[rt] < needed[rt] and len(full_text) >= 50:
                        # Truncate text strictly to max 600 characters
                        truncated_text = full_text[:600]
                        samples.append({
                            "id": f"{cat_name}_{int(rt)}_{collected[rt]}",
                            "category": cat_name,
                            "rating": rt,
                            "text": truncated_text,
                        })
                        collected[rt] += 1
                except Exception:
                    continue

        logger.info(f"Sampled {cat_name}: {collected}")

    return samples


def call_gemini_with_retry(client: genai.Client, model_name: str, prompt: str, max_retries: int = 3) -> Tuple[str, int, int]:
    for attempt in range(max_retries):
        try:
            # Pacing to strictly avoid 429: minimum 4.2s between calls (<= 14.3 RPM)
            resp = client.models.generate_content(
                model=model_name,
                contents=[COMPACT_SYSTEM_PROMPT, prompt],
                config=types.GenerateContentConfig(
                    temperature=0.2,
                    response_mime_type="application/json",
                )
            )
            usage = resp.usage_metadata
            in_tok = usage.prompt_token_count if usage else 0
            out_tok = usage.candidates_token_count if usage else 0
            return resp.text, in_tok, out_tok
        except Exception as e:
            logger.warning(f"Attempt {attempt+1} failed: {e}. Backing off...")
            time.sleep(5.0 * (attempt + 1))
    return "", 0, 0


def parse_response_aspects(response_text: str, expected_ids: Set[str]) -> Tuple[Dict[str, List[str]], bool]:
    is_valid_json = False
    extracted = {}
    try:
        data = json.loads(response_text)
        is_valid_json = True
        revs = data.get("reviews", data)
        if isinstance(revs, dict):
            for rid, tags in revs.items():
                if rid in expected_ids:
                    extracted[rid] = [t for t in tags if isinstance(t, str) and "|" in t]
        elif isinstance(revs, list):
            for item in revs:
                if isinstance(item, dict):
                    rid = item.get("id") or item.get("review_id")
                    tags = item.get("aspects") or item.get("tags") or []
                    if rid in expected_ids:
                        extracted[rid] = [t for t in tags if isinstance(t, str) and "|" in t]
    except Exception:
        is_valid_json = False
    return extracted, is_valid_json


def run_experiment(client: genai.Client, model_name: str, reviews: List[Dict[str, Any]], batch_size: int) -> Dict[str, Any]:
    logger.info(f"--- Running Batch Size b = {batch_size} ---")
    t0 = time.time()
    n_total = len(reviews)
    num_batches = (n_total + batch_size - 1) // batch_size

    # Split into batches
    batches = [reviews[i:i + batch_size] for i in range(0, n_total, batch_size)]

    all_extracted = {}
    total_in_tok = 0
    total_out_tok = 0
    valid_json_count = 0
    position_records = []  # (position_in_batch, rid, success)

    for b_idx, batch in enumerate(batches):
        logger.info(f"Processing Batch {b_idx + 1}/{num_batches} (size={len(batch)})...")
        # Shuffle review order inside batch (Prompt Requirement)
        shuffled_batch = list(batch)
        rng = random.Random(42 + b_idx)
        rng.shuffle(shuffled_batch)

        expected_ids = {r["id"] for r in shuffled_batch}
        id_to_pos = {r["id"]: pos for pos, r in enumerate(shuffled_batch)}

        # Build prompt
        prompt_items = []
        for r in shuffled_batch:
            prompt_items.append(f"Review ID: {r['id']}\nText: \"{r['text']}\"")
        prompt = "\n\n".join(prompt_items)

        # Call Gemini with pacing
        resp_text, in_tok, out_tok = call_gemini_with_retry(client, model_name, prompt)
        time.sleep(4.2)  # Strict rate pacing (<= 14 RPM)

        total_in_tok += in_tok
        total_out_tok += out_tok

        extracted_batch, is_valid = parse_response_aspects(resp_text, expected_ids)
        if is_valid:
            valid_json_count += 1

        # Check missing IDs and retry individually (Prompt Requirement)
        missing_ids = expected_ids - set(extracted_batch.keys())
        if missing_ids and batch_size > 1:
            logger.warning(f"Batch {b_idx + 1} missing {len(missing_ids)} IDs: {missing_ids}. Retrying individually...")
            for mid in missing_ids:
                single_r = next(r for r in batch if r["id"] == mid)
                single_prompt = f"Review ID: {single_r['id']}\nText: \"{single_r['text']}\""
                s_text, s_in, s_out = call_gemini_with_retry(client, model_name, single_prompt)
                time.sleep(4.2)
                total_in_tok += s_in
                total_out_tok += s_out
                s_extracted, _ = parse_response_aspects(s_text, {mid})
                if mid in s_extracted:
                    extracted_batch[mid] = s_extracted[mid]

        for rid in expected_ids:
            pos = id_to_pos[rid]
            has_id = rid in extracted_batch
            position_records.append((pos, rid, has_id))
            if has_id:
                all_extracted[rid] = extracted_batch[rid]
            else:
                all_extracted[rid] = []

    elapsed = time.time() - t0
    id_completion_rate = sum(1 for _, _, h in position_records if h) / n_total

    return {
        "batch_size": batch_size,
        "num_batches": num_batches,
        "elapsed_sec": elapsed,
        "total_input_tokens": total_in_tok,
        "total_output_tokens": total_out_tok,
        "tokens_per_review": (total_in_tok + total_out_tok) / n_total,
        "valid_json_rate": valid_json_count / num_batches,
        "id_completion_rate": id_completion_rate,
        "extracted": all_extracted,
        "position_records": position_records,
    }


def compute_vector_representations(extracted_dict: Dict[str, List[str]], review_ids: List[str]) -> np.ndarray:
    """Convert extracted aspects to binary matrix of shape (n_reviews, 16)."""
    matrix = np.zeros((len(review_ids), len(ALL_PAIRS)), dtype=int)
    for i, rid in enumerate(review_ids):
        tags = set(extracted_dict.get(rid, []))
        for j, pair in enumerate(ALL_PAIRS):
            if pair in tags:
                matrix[i, j] = 1
    return matrix


def evaluate_batch_agreement(b1_matrix: np.ndarray, b_matrix: np.ndarray) -> Tuple[float, float]:
    """Compute Micro-F1 and Mean Cohen's Kappa on 16 binary pairs against b=1 baseline."""
    # Micro F1 across all binary cells
    y_true = b1_matrix.ravel()
    y_pred = b_matrix.ravel()
    micro_f1 = float(f1_score(y_true, y_pred, average="micro", zero_division=1))

    # Mean Cohen's Kappa across pairs that have variation
    kappas = []
    for j in range(b1_matrix.shape[1]):
        t_col = b1_matrix[:, j]
        p_col = b_matrix[:, j]
        if len(np.unique(t_col)) > 1 or len(np.unique(p_col)) > 1:
            try:
                kappas.append(cohen_kappa_score(t_col, p_col))
            except Exception:
                pass
    mean_kappa = float(np.mean(kappas)) if kappas else 1.0
    return micro_f1, mean_kappa


def main():
    logger.info("=== Starting Step 2 & 3: Batch Validation on Gemini 3.5 Flash ===")
    model_name = "gemini-3.5-flash"
    client = genai.Client()

    # Sample 100 stratified reviews
    reviews = sample_100_stratified_reviews()
    review_ids = [r["id"] for r in reviews]

    # Save sampled reviews for verification
    with open(OUTPUT_DIR / "batch_eval_100_reviews.json", "w", encoding="utf-8") as f:
        json.dump(reviews, f, indent=2)

    # Run for b = 1, b = 10, b = 20
    results_b1 = run_experiment(client, model_name, reviews, batch_size=1)
    results_b10 = run_experiment(client, model_name, reviews, batch_size=10)
    results_b20 = run_experiment(client, model_name, reviews, batch_size=20)

    # Compute binary vectors
    mat_b1 = compute_vector_representations(results_b1["extracted"], review_ids)
    mat_b10 = compute_vector_representations(results_b10["extracted"], review_ids)
    mat_b20 = compute_vector_representations(results_b20["extracted"], review_ids)

    # Evaluate metrics vs b=1
    f1_b10, kappa_b10 = evaluate_batch_agreement(mat_b1, mat_b10)
    f1_b20, kappa_b20 = evaluate_batch_agreement(mat_b1, mat_b20)

    # Position-wise agreement analysis
    # For b=10: compare pos 0..9 agreement with b=1
    pos_agree_b10 = {}
    for pos, rid, h in results_b10["position_records"]:
        idx = review_ids.index(rid)
        agree_score = float(np.mean(mat_b1[idx] == mat_b10[idx]))
        pos_agree_b10.setdefault(pos, []).append(agree_score)
    pos_summary_b10 = {str(p): float(np.mean(scores)) for p, scores in pos_agree_b10.items()}

    # For b=20: compare pos 0..19 agreement with b=1
    pos_agree_b20 = {}
    for pos, rid, h in results_b20["position_records"]:
        idx = review_ids.index(rid)
        agree_score = float(np.mean(mat_b1[idx] == mat_b20[idx]))
        pos_agree_b20.setdefault(pos, []).append(agree_score)
    pos_summary_b20 = {str(p): float(np.mean(scores)) for p, scores in pos_agree_b20.items()}

    summary = {
        "model_name": model_name,
        "num_reviews": len(reviews),
        "b1": {
            "valid_json_rate": results_b1["valid_json_rate"],
            "id_completion_rate": results_b1["id_completion_rate"],
            "tokens_per_review": results_b1["tokens_per_review"],
            "elapsed_sec": results_b1["elapsed_sec"],
            "micro_f1_vs_b1": 1.0,
            "cohen_kappa_vs_b1": 1.0,
        },
        "b10": {
            "valid_json_rate": results_b10["valid_json_rate"],
            "id_completion_rate": results_b10["id_completion_rate"],
            "tokens_per_review": results_b10["tokens_per_review"],
            "elapsed_sec": results_b10["elapsed_sec"],
            "micro_f1_vs_b1": f1_b10,
            "cohen_kappa_vs_b1": kappa_b10,
            "position_agreement": pos_summary_b10,
        },
        "b20": {
            "valid_json_rate": results_b20["valid_json_rate"],
            "id_completion_rate": results_b20["id_completion_rate"],
            "tokens_per_review": results_b20["tokens_per_review"],
            "elapsed_sec": results_b20["elapsed_sec"],
            "micro_f1_vs_b1": f1_b20,
            "cohen_kappa_vs_b1": kappa_b20,
            "position_agreement": pos_summary_b20,
        },
    }

    # Selection rule
    # Choose largest b with micro_f1 >= 0.90 and valid_json >= 0.98
    chosen_b = 1
    for cand_b, cand_data in [(10, summary["b10"]), (20, summary["b20"])]:
        if cand_data["micro_f1_vs_b1"] >= 0.90 and cand_data["valid_json_rate"] >= 0.98:
            chosen_b = cand_b
    summary["chosen_optimal_b"] = chosen_b

    out_file = OUTPUT_DIR / "batch_validation_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"Saved batch validation summary to: {out_file}")

    print("\n" + "=" * 60)
    print("BATCH VALIDATION BENCHMARK RESULTS")
    print("=" * 60)
    print(f"Model: {model_name}")
    print(f"b = 1:  Valid JSON = {summary['b1']['valid_json_rate']*100:.1f}%, Tokens/rev = {summary['b1']['tokens_per_review']:.1f}")
    print(f"b = 10: Valid JSON = {summary['b10']['valid_json_rate']*100:.1f}%, Micro-F1 = {f1_b10:.4f}, Kappa = {kappa_b10:.4f}, Tokens/rev = {summary['b10']['tokens_per_review']:.1f}")
    print(f"b = 20: Valid JSON = {summary['b20']['valid_json_rate']*100:.1f}%, Micro-F1 = {f1_b20:.4f}, Kappa = {kappa_b20:.4f}, Tokens/rev = {summary['b20']['tokens_per_review']:.1f}")
    print(f"Selected Optimal b: {chosen_b} (Thresholds: Micro-F1 >= 0.90, JSON >= 98%)")
    print("=" * 60)


if __name__ == "__main__":
    main()
