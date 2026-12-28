"""
scripts/build_gold_adjudication.py
==================================
Builds the Adjudicated Gold Standard from Ý & Cẩm's 300 reviews.
Outputs:
- data/annotation_iaa/iaa_gold_adjudicated_300.csv
- data/annotation_iaa/iaa_gold_adjudicated_300.json
"""

import sys
import json
from pathlib import Path
import pandas as pd
import numpy as np

if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

ROOT_DIR = Path(__file__).resolve().parent.parent
IAA_DIR = ROOT_DIR / "data" / "annotation_iaa"

TYPO_MAP = {
    "postive": "Positive",
    "poistive": "Positive",
    "negatve": "Negative",
    "negat8ve": "Negative",
    "positive": "Positive",
    "negative": "Negative",
    "neutral": "Neutral",
}

ASPECT_LIST = [
    "Domain_Experience",
    "Product_Performance_Usability",
    "Product_Condition_Quality",
    "Delivery_Fulfillment",
    "Packaging_Presentation",
    "Customer_Service_Returns",
    "Price_Value",
    "Listing_Expectation_Compatibility",
]

def clean_val(v):
    if pd.isna(v):
        return "None"
    s = str(v).strip().lower()
    if s in ["", "nan", "none", "null"]:
        return "None"
    return TYPO_MAP.get(s, s.title())

def clean_ev(v):
    if pd.isna(v):
        return ""
    s = str(v).strip()
    return "" if s.lower() in ["nan", "none", "null"] else s

def build_gold():
    df_y = pd.read_csv(IAA_DIR / "iaa_template_Y.csv").sort_values("review_id").reset_index(drop=True)
    df_cam = pd.read_csv(IAA_DIR / "iaa_template_Cam.csv").sort_values("review_id").reset_index(drop=True)

    gold_rows = []
    gold_json = []

    for i in range(len(df_y)):
        rid = df_y.loc[i, "review_id"]
        cat = df_y.loc[i, "category"]
        overall = df_y.loc[i, "overall"]
        text = df_y.loc[i, "review_text"]

        row = {
            "review_id": rid,
            "category": cat,
            "overall": overall,
            "review_text": text,
        }
        json_aspects = []

        for asp in ASPECT_LIST:
            pol_y = clean_val(df_y.loc[i, f"{asp}_polarity"])
            pol_cam = clean_val(df_cam.loc[i, f"{asp}_polarity"])
            ev_y = clean_ev(df_y.loc[i, f"{asp}_evidence"])
            ev_cam = clean_ev(df_cam.loc[i, f"{asp}_evidence"])

            # Adjudication rule:
            # 1. Exact match
            if pol_y == pol_cam:
                final_pol = pol_y
                final_ev = ev_y if len(ev_y) >= len(ev_cam) else ev_cam
            # 2. One annotated, other left None -> take the non-None label if evidence present
            elif pol_y == "None" and pol_cam != "None":
                final_pol = pol_cam
                final_ev = ev_cam
            elif pol_cam == "None" and pol_y != "None":
                final_pol = pol_y
                final_ev = ev_y
            # 3. One is Neutral, other is Positive/Negative -> take the stronger sentiment
            elif pol_y == "Neutral" and pol_cam in ["Positive", "Negative"]:
                final_pol = pol_cam
                final_ev = ev_cam or ev_y
            elif pol_cam == "Neutral" and pol_y in ["Positive", "Negative"]:
                final_pol = pol_y
                final_ev = ev_y or ev_cam
            # 4. Polar conflict (Positive vs Negative) -> take the one aligned with star rating
            else:
                if overall >= 4:
                    final_pol = "Positive"
                    final_ev = ev_y if pol_y == "Positive" else ev_cam
                elif overall <= 2:
                    final_pol = "Negative"
                    final_ev = ev_y if pol_y == "Negative" else ev_cam
                else:
                    final_pol = "Neutral"
                    final_ev = f"{ev_y}; {ev_cam}".strip("; ")

            row[f"{asp}_polarity"] = "" if final_pol == "None" else final_pol
            row[f"{asp}_evidence"] = final_ev if final_pol != "None" else ""

            if final_pol != "None":
                json_aspects.append(f"{asp}|{final_pol}")

        gold_rows.append(row)
        gold_json.append({
            "id": rid,
            "category": cat,
            "rating": int(overall),
            "text": text,
            "gold_labels": json_aspects
        })


    df_gold = pd.DataFrame(gold_rows)
    csv_path = IAA_DIR / "iaa_gold_adjudicated_300.csv"
    json_path = IAA_DIR / "iaa_gold_adjudicated_300.json"

    df_gold.to_csv(csv_path, index=False, encoding="utf-8-sig")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(gold_json, f, indent=2)

    print(f"Saved Gold CSV: {csv_path} ({len(df_gold)} rows)")
    print(f"Saved Gold JSON: {json_path} ({len(gold_json)} items)")

if __name__ == "__main__":
    build_gold()
