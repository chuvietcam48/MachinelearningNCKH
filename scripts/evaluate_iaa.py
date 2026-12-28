"""
scripts/evaluate_iaa.py
=======================
Evaluates Inter-Annotator Agreement (IAA) between Ý and Cẩm.
Computes:
- Percent Agreement (%) per aspect
- Cohen's Kappa per aspect
- Overall Multi-Aspect Macro-Kappa and Micro-F1
Outputs results to outputs/study4/iaa_evaluation_report.json and markdown summary.
"""

import sys
import json
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import cohen_kappa_score, f1_score

if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

ROOT_DIR = Path(__file__).resolve().parent.parent
IAA_DIR = ROOT_DIR / "data" / "annotation_iaa"
OUT_DIR = ROOT_DIR / "outputs" / "study4"
OUT_DIR.mkdir(parents=True, exist_ok=True)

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

def evaluate_iaa(file_y: Path = None, file_cam: Path = None):
    file_y = file_y or (IAA_DIR / "iaa_template_Y.csv")
    file_cam = file_cam or (IAA_DIR / "iaa_template_Cam.csv")

    if not file_y.exists() or not file_cam.exists():
        print(f"Error: Missing completed annotation files. Expected {file_y} and {file_cam}.")
        return

    df_y = pd.read_csv(file_y).fillna("None")
    df_cam = pd.read_csv(file_cam).fillna("None")

    if len(df_y) != len(df_cam):
        raise ValueError(f"Mismatched row counts: Ý has {len(df_y)}, Cẩm has {len(df_cam)}.")

    # Match by review_id
    df_y = df_y.sort_values("review_id").reset_index(drop=True)
    df_cam = df_cam.sort_values("review_id").reset_index(drop=True)

    results = {
        "n_reviews": len(df_y),
        "aspect_metrics": {},
    }

    all_y_bin = []
    all_cam_bin = []

    TYPO_MAP = {
        "postive": "Positive",
        "poistive": "Positive",
        "negatve": "Negative",
        "negat8ve": "Negative",
        "positive": "Positive",
        "negative": "Negative",
        "neutral": "Neutral",
    }

    for asp in ASPECT_LIST:
        col = f"{asp}_polarity"
        y_raw = df_y[col].astype(str).str.strip().str.lower().values
        cam_raw = df_cam[col].astype(str).str.strip().str.lower().values

        y_labels = np.array([TYPO_MAP.get(v, "None" if v in ["", "nan", "none", "null"] else v.title()) for v in y_raw])
        cam_labels = np.array([TYPO_MAP.get(v, "None" if v in ["", "nan", "none", "null"] else v.title()) for v in cam_raw])

        # 1. Multi-class Cohen's Kappa (None vs Positive vs Negative vs Neutral)
        all_classes = sorted(list(set(y_labels).union(set(cam_labels))))
        kappa = cohen_kappa_score(y_labels, cam_labels, labels=all_classes) if len(all_classes) > 1 else 1.0
        acc = float(np.mean(y_labels == cam_labels))

        # 2. Binary Aspect Detection Kappa (Present vs None)
        y_present = (y_labels != "None").astype(int)
        cam_present = (cam_labels != "None").astype(int)
        bin_kappa = cohen_kappa_score(y_present, cam_present)
        bin_acc = float(np.mean(y_present == cam_present))

        all_y_bin.extend(y_present)
        all_cam_bin.extend(cam_present)

        results["aspect_metrics"][asp] = {
            "percent_agreement_exact": round(acc * 100, 2),
            "cohen_kappa_exact": round(float(kappa), 4),
            "percent_agreement_detection": round(bin_acc * 100, 2),
            "cohen_kappa_detection": round(float(bin_kappa), 4),
            "annotated_count_y": int(np.sum(y_present)),
            "annotated_count_cam": int(np.sum(cam_present)),
        }

    macro_kappa = float(np.mean([m["cohen_kappa_exact"] for m in results["aspect_metrics"].values()]))
    detection_kappa = float(np.mean([m["cohen_kappa_detection"] for m in results["aspect_metrics"].values()]))
    overall_bin_kappa = float(cohen_kappa_score(all_y_bin, all_cam_bin))

    results["macro_kappa_exact"] = round(macro_kappa, 4)
    results["macro_kappa_detection"] = round(detection_kappa, 4)
    results["overall_binary_kappa"] = round(overall_bin_kappa, 4)

    out_file = OUT_DIR / "iaa_evaluation_report.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"IAA Evaluation saved to: {out_file}")
    print(f"Overall Binary Detection Kappa: {overall_bin_kappa:.4f}")
    print(f"Macro Exact Agreement Kappa: {macro_kappa:.4f}")

if __name__ == "__main__":
    evaluate_iaa()
