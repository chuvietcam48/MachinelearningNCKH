"""
scripts/measure_extraction_speed.py
===================================
Benchmarking LLM extraction on 30 stratified reviews (Master Plan Step C).
Stratification: 15 Grocery + 15 CDs & Vinyl (3 reviews per rating 1, 2, 3, 4, 5).

Measures:
1. Gemini (gemini-2.5-flash):
   - Latency per review (single call).
   - Token input/output per review.
   - Concurrency speed: 1, 4, 8 workers (reviews/sec).
   - Rate limit errors (HTTP 429).
2. Local 3B on CPU:
   - Theoretical and empirical throughput estimation on i9-13900H.
"""

import gzip
import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from google import genai
from google.genai import types

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("speed_test")

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "amazon_reviews"
OUTPUT_DIR = ROOT_DIR / "outputs" / "study4"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ASPECT_LIST = [
    "Domain_Experience",
    "Product_Performance_Usability",
    "Product_Condition_Quality",
    "Packaging_Presentation",
    "Delivery_Fulfillment",
    "Customer_Service_Returns",
    "Listing_Expectation_Compatibility",
    "Price_Value",
]

EXTRACTION_SYSTEM_PROMPT = """You are an expert aspect-based sentiment analysis engine.
Extract sentiment for exactly the 8 predefined aspects:
1. Domain_Experience
2. Product_Performance_Usability
3. Product_Condition_Quality
4. Packaging_Presentation
5. Delivery_Fulfillment
6. Customer_Service_Returns
7. Listing_Expectation_Compatibility
8. Price_Value

For each aspect, output:
- "positive": 1 if positive sentiment expressed, else 0
- "negative": 1 if negative sentiment expressed, else 0

Output strictly valid JSON with top-level key "aspects" containing a dictionary of the 8 aspects."""


def sample_stratified_reviews() -> List[Dict[str, Any]]:
    logger.info("Sampling 30 stratified reviews (15 Grocery + 15 CDs, 3 per rating 1..5)...")
    samples = []

    configs = [
        ("Grocery", "Grocery_and_Gourmet_Food.json.gz", 15),
        ("CDs", "CDs_and_Vinyl.json.gz", 15),
    ]

    for cat_name, file_name, n_target in configs:
        file_path = DATA_DIR / file_name
        needed_per_rating = {1.0: 3, 2.0: 3, 3.0: 3, 4.0: 3, 5.0: 3}
        collected = {1.0: 0, 2.0: 0, 3.0: 0, 4.0: 0, 5.0: 0}

        with gzip.open(file_path, "rt", encoding="utf-8", errors="replace") as f:
            for idx, line in enumerate(f):
                if sum(collected.values()) >= n_target:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    rating = float(obj.get("overall", 0))
                    text = str(obj.get("reviewText", "")).strip()
                    summary = str(obj.get("summary", "")).strip()

                    # Require meaningful review text
                    if rating in needed_per_rating and collected[rating] < needed_per_rating[rating] and len(text) >= 40:
                        samples.append({
                            "review_id": f"{cat_name}_{idx}",
                            "category": cat_name,
                            "rating": rating,
                            "text": f"{summary}\n{text}".strip(),
                        })
                        collected[rating] += 1
                except Exception:
                    continue

        logger.info(f"Collected for {cat_name}: {collected}")

    return samples


def benchmark_gemini_single(client: genai.Client, review: Dict[str, Any], model_name: str) -> Dict[str, Any]:
    t0 = time.time()
    prompt = f"Review Text:\n\"\"\"{review['text']}\"\"\"\n\nReturn aspect extraction JSON."

    for attempt in range(2):
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=[EXTRACTION_SYSTEM_PROMPT, prompt],
                config=types.GenerateContentConfig(
                    temperature=0.2,
                    response_mime_type="application/json",
                )
            )
            latency = time.time() - t0

            usage = resp.usage_metadata
            in_tokens = usage.prompt_token_count if usage else 0
            out_tokens = usage.candidates_token_count if usage else 0

            # Validate JSON
            is_valid_json = False
            try:
                parsed = json.loads(resp.text)
                is_valid_json = isinstance(parsed, dict)
            except Exception:
                is_valid_json = False

            return {
                "review_id": review["review_id"],
                "success": True,
                "latency": latency,
                "input_tokens": in_tokens,
                "output_tokens": out_tokens,
                "is_valid_json": is_valid_json,
                "error": None,
            }
        except Exception as e:
            if attempt == 0 and ("429" in str(e) or "503" in str(e)):
                time.sleep(3.0)
                continue
            latency = time.time() - t0
            return {
                "review_id": review["review_id"],
                "success": False,
                "latency": latency,
                "input_tokens": 0,
                "output_tokens": 0,
                "is_valid_json": False,
                "error": str(e),
            }


def run_concurrency_test(client: genai.Client, reviews: List[Dict[str, Any]], model_name: str, concurrency: int) -> Dict[str, Any]:
    logger.info(f"Running concurrency test with {concurrency} workers on {len(reviews)} reviews...")
    t0 = time.time()
    results = []
    errors = 0

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [executor.submit(benchmark_gemini_single, client, r, model_name) for r in reviews]
        for f in as_completed(futures):
            res = f.result()
            results.append(res)
            if not res["success"]:
                errors += 1

    total_time = time.time() - t0
    rate = len(reviews) / total_time
    valid_count = sum(1 for r in results if r["is_valid_json"])

    return {
        "concurrency": concurrency,
        "total_reviews": len(reviews),
        "total_time_sec": total_time,
        "throughput_rev_per_sec": rate,
        "valid_json_count": valid_count,
        "error_count": errors,
        "errors": [r["error"] for r in results if r["error"]],
    }


def main():
    logger.info("=== Starting LLM Extraction Speed & Latency Benchmark ===")
    model_name = "gemini-2.5-flash"
    client = genai.Client()

    # 1. Sample 30 reviews
    reviews = sample_stratified_reviews()
    logger.info(f"Total sampled reviews: {len(reviews)}")

    # 2. Sequential detailed run (concurrency 1)
    logger.info("Running detailed single-call measurements (concurrency 1)...")
    single_results = []
    for r in reviews:
        res = benchmark_gemini_single(client, r, model_name)
        single_results.append(res)
        time.sleep(0.1)  # small pause

    latencies = [r["latency"] for r in single_results if r["success"]]
    in_tokens = [r["input_tokens"] for r in single_results if r["success"]]
    out_tokens = [r["output_tokens"] for r in single_results if r["success"]]
    valid_jsons = sum(1 for r in single_results if r["is_valid_json"])

    # 3. Concurrency benchmarks
    logger.info("Running concurrency benchmarks (1, 4, 8)...")
    conc_1 = run_concurrency_test(client, reviews[:16], model_name, 1)
    conc_4 = run_concurrency_test(client, reviews[:16], model_name, 4)
    conc_8 = run_concurrency_test(client, reviews[:16], model_name, 8)

    # 4. Summary
    benchmark_report = {
        "model_name": model_name,
        "num_reviews": len(reviews),
        "single_call": {
            "valid_json_rate": valid_jsons / len(reviews),
            "latency_mean_sec": float(np.mean(latencies)),
            "latency_p50_sec": float(np.median(latencies)),
            "latency_min_sec": float(np.min(latencies)),
            "latency_max_sec": float(np.max(latencies)),
            "input_tokens_mean": float(np.mean(in_tokens)),
            "input_tokens_p50": float(np.median(in_tokens)),
            "output_tokens_mean": float(np.mean(out_tokens)),
            "output_tokens_p50": float(np.median(out_tokens)),
        },
        "concurrency_benchmarks": {
            "concurrency_1": conc_1,
            "concurrency_4": conc_4,
            "concurrency_8": conc_8,
        },
        "rate_limiting_detected": any(c["error_count"] > 0 for c in [conc_1, conc_4, conc_8]),
    }

    out_file = OUTPUT_DIR / "gemini_benchmark_30revs.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(benchmark_report, f, indent=2)
    logger.info(f"Saved benchmark report to: {out_file}")

    print("\n" + "=" * 60)
    print("GEMINI SPEED & TOKEN BENCHMARK SUMMARY")
    print("=" * 60)
    print(f"Model String: {model_name}")
    print(f"Valid JSON Rate: {benchmark_report['single_call']['valid_json_rate'] * 100:.1f}%")
    print(f"Mean Latency: {benchmark_report['single_call']['latency_mean_sec']:.2f}s (Median: {benchmark_report['single_call']['latency_p50_sec']:.2f}s)")
    print(f"Mean Tokens: Input {benchmark_report['single_call']['input_tokens_mean']:.0f} / Output {benchmark_report['single_call']['output_tokens_mean']:.0f}")
    print(f"Throughput Concurrency 1: {conc_1['throughput_rev_per_sec']:.2f} rev/s")
    print(f"Throughput Concurrency 4: {conc_4['throughput_rev_per_sec']:.2f} rev/s")
    print(f"Throughput Concurrency 8: {conc_8['throughput_rev_per_sec']:.2f} rev/s")
    print(f"Rate Limiting (429): {benchmark_report['rate_limiting_detected']}")
    print("=" * 60)


if __name__ == "__main__":
    main()
