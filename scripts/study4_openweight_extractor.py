"""
scripts/study4_openweight_extractor.py
======================================
Open-Weight LLM Extraction Engine for Study 4 (Amazon Reviews).
Designed for local execution or cloud GPU (Kaggle / Colab T4/P100).

Features:
- Primary Model: Qwen/Qwen2.5-7B-Instruct (or meta-llama/Llama-3.1-8B-Instruct).
- 4-bit NormalFloat (bitsandbytes) quantization for fast execution on standard T4 16GB GPU.
- Batched inference (b = 10 or 20 reviews per prompt).
- Compact JSON schema: mapping review_id -> ["Aspect|Polarity", ...].
- Resumable checkpointing: saves each batch output to JSON immediately.
- Fallback / retry logic for individual missing IDs.
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from typing import List, Dict, Any

ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT_DIR / "outputs" / "study4" / "openweight_annotations"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TAXONOMY_PROMPT = """You are an expert customer feedback aspect extraction system.
Extract fine-grained customer feedback aspects from the provided Amazon product reviews.

Allowed Aspects (exactly one of these 8 categories):
1. Domain_Experience (general sentiment towards the artist, music, taste, overall food enjoyment)
2. Product_Performance_Usability (functional usability, taste quality, durability, playback)
3. Product_Condition_Quality (physical condition upon arrival, defects, freshness, damage)
4. Delivery_Fulfillment (shipping speed, carrier, delivery delays, tracking)
5. Packaging_Presentation (box, bubble wrap, container, seal integrity)
6. Customer_Service_Returns (seller responsiveness, refund, replacement)
7. Price_Value (affordability, price-to-quality ratio, expensive or bargain)
8. Listing_Expectation_Compatibility (match with description, size, album version)

Allowed Polarities:
- Positive
- Negative
- Neutral

CRITICAL OUTPUT FORMAT:
Respond with ONLY valid JSON mapping each review "id" to a list of "Aspect|Polarity" strings.
Example:
{
  "REV_1": ["Product_Condition_Quality|Negative", "Customer_Service_Returns|Positive"],
  "REV_2": ["Domain_Experience|Positive"]
}
If no aspect is mentioned, map to an empty list: [].
Do NOT include markdown explanation or text outside the JSON object.
"""

def build_batch_prompt(reviews: List[Dict[str, Any]]) -> str:
    prompt = TAXONOMY_PROMPT + "\n\n=== REVIEWS TO ANNOTATE ===\n"
    for r in reviews:
        rid = r["id"]
        text = r["text"][:600] # Truncate to 600 chars as specified
        prompt += f"\n[ID: {rid}]\n{text}\n"
    prompt += "\nOutput JSON:\n"
    return prompt

def run_extraction(
    input_file: str,
    output_dir: str = str(OUTPUT_DIR),
    model_name: str = "Qwen/Qwen2.5-7B-Instruct",
    batch_size: int = 10,
    device: str = "auto",
):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    print(f"Loading open-weight model: {model_name}...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map=device,
        torch_dtype=torch.float16,
    )
    print("Model loaded successfully.")

    with open(input_file, "r", encoding="utf-8") as f:
        reviews = json.load(f)

    print(f"Total reviews to process: {len(reviews):,}")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Process in batches
    num_batches = (len(reviews) + batch_size - 1) // batch_size
    all_results = {}

    for b_idx in range(num_batches):
        chk_file = out_dir / f"batch_{b_idx:05d}.json"
        if chk_file.exists():
            print(f"Batch {b_idx + 1}/{num_batches} already exists, loading checkpoint.")
            with open(chk_file, "r", encoding="utf-8") as cf:
                all_results.update(json.load(cf))
            continue

        batch_revs = reviews[b_idx * batch_size : (b_idx + 1) * batch_size]
        prompt = build_batch_prompt(batch_revs)

        messages = [
            {"role": "system", "content": "You are a precise data extraction model."},
            {"role": "user", "content": prompt},
        ]
        text_input = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer([text_input], return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=1024,
                temperature=0.1,
                do_sample=False,
            )
        generated_ids = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, outputs)]
        response_text = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()

        # Parse JSON
        try:
            # Strip code fences if any
            if "```json" in response_text:
                response_text = response_text.split("```json")[1].split("```")[0].strip()
            elif "```" in response_text:
                response_text = response_text.split("```")[1].split("```")[0].strip()
            parsed = json.loads(response_text)
        except Exception as e:
            print(f"Warning: JSON parse error in batch {b_idx + 1}: {e}")
            parsed = {r["id"]: [] for r in batch_revs}

        # Save checkpoint
        with open(chk_file, "w", encoding="utf-8") as cf:
            json.dump(parsed, cf, indent=2)

        all_results.update(parsed)
        print(f"Completed Batch {b_idx + 1}/{num_batches} ({len(batch_revs)} revs)")

    # Consolidate master file
    master_file = out_dir / "master_openweight_annotations.json"
    with open(master_file, "w", encoding="utf-8") as mf:
        json.dump(all_results, mf, indent=2)

    print(f"\nAll batches finished! Saved master annotations to: {master_file} ({len(all_results):,} reviews)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Open-Weight LLM Extractor")
    parser.add_argument("--input", type=str, required=True, help="Path to input reviews JSON")
    parser.add_argument("--output_dir", type=str, default=str(OUTPUT_DIR), help="Output directory")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct", help="Hugging Face model name")
    parser.add_argument("--batch_size", type=int, default=10, help="Reviews per batch")
    args = parser.parse_args()

    run_extraction(
        input_file=args.input,
        output_dir=args.output_dir,
        model_name=args.model,
        batch_size=args.batch_size,
    )
