"""
scripts/prepare_iaa_300_reviews.py
==================================
Prepares the 300-review Inter-Annotator Agreement (IAA) package for Ý and Cẩm.
Requirements:
- 300 reviews total: 150 from Grocery_and_Gourmet_Food, 150 from CDs_and_Vinyl.
- Stratified evenly across star ratings 1 to 5 (30 reviews per star rating per category).
- Seed 42 for complete reproducibility.
- Outputs:
  1. data/annotation_iaa/iaa_sample_300_reviews.csv (Master file)
  2. data/annotation_iaa/iaa_template_Y.csv (Blank annotation template for Ý)
  3. data/annotation_iaa/iaa_template_Cam.csv (Blank annotation template for Cẩm)
  4. data/annotation_iaa/CODEBOOK_IAA_GUIDELINES.md (8-aspect annotation codebook)
"""

import gzip
import json
import random
import sys
from pathlib import Path
import pandas as pd

if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "amazon_reviews"
OUT_DIR = ROOT_DIR / "data" / "annotation_iaa"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CATEGORIES = [
    ("Grocery_and_Gourmet_Food", "Grocery_and_Gourmet_Food.json.gz"),
    ("CDs_and_Vinyl", "CDs_and_Vinyl.json.gz"),
]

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

def sample_reviews():
    random.seed(42)
    sampled_records = []

    for cat_name, file_name in CATEGORIES:
        file_path = RAW_DIR / file_name
        if not file_path.exists():
            raise FileNotFoundError(f"Missing raw file: {file_path}")

        print(f"Sampling from {cat_name}...")
        pools = {1.0: [], 2.0: [], 3.0: [], 4.0: [], 5.0: []}

        with gzip.open(file_path, "rt", encoding="utf-8") as f:
            for line_idx, line in enumerate(f):
                try:
                    obj = json.loads(line)
                    overall = float(obj.get("overall", 0.0))
                    text = obj.get("reviewText", "").strip()
                    summary = obj.get("summary", "").strip()
                    uid = obj.get("reviewerID", "")
                    asin = obj.get("asin", "")

                    # Quality filters: text between 40 and 600 characters
                    combined_text = f"{summary} - {text}" if summary else text
                    if 40 <= len(combined_text) <= 600 and overall in pools:
                        if len(pools[overall]) < 150: # Candidate pool
                            pools[overall].append({
                                "category": cat_name,
                                "reviewerID": uid,
                                "asin": asin,
                                "overall": int(overall),
                                "review_text": combined_text,
                            })

                    # Stop early once each rating has >= 100 candidates
                    if all(len(p) >= 100 for p in pools.values()):
                        break
                except Exception:
                    continue

        # Draw exactly 30 reviews per star rating
        for rating in [1.0, 2.0, 3.0, 4.0, 5.0]:
            candidates = pools[rating]
            selected = random.sample(candidates, 30)
            for idx, r in enumerate(selected):
                r["review_id"] = f"{cat_name[:3].upper()}_{int(rating)}_{idx+1:02d}"
                sampled_records.append(r)

    df_master = pd.DataFrame(sampled_records)
    # Shuffle order so annotators don't see ratings grouped
    df_master = df_master.sample(frac=1.0, random_state=42).reset_index(drop=True)

    # 1. Save master file
    master_path = OUT_DIR / "iaa_sample_300_reviews.csv"
    df_master.to_csv(master_path, index=False, encoding="utf-8-sig")
    print(f"Saved master sample: {master_path} ({len(df_master)} rows)")

    # 2. Prepare templates for Ý and Cẩm
    # Columns: review_id, category, overall, review_text, followed by aspect columns
    template_cols = ["review_id", "category", "overall", "review_text"]
    for asp in ASPECT_LIST:
        template_cols.append(f"{asp}_polarity") # Annotator fills: Positive, Negative, Neutral, or blank
        template_cols.append(f"{asp}_evidence") # Short quote from text

    template_df = df_master[["review_id", "category", "overall", "review_text"]].copy()
    for asp in ASPECT_LIST:
        template_df[f"{asp}_polarity"] = ""
        template_df[f"{asp}_evidence"] = ""

    path_y = OUT_DIR / "iaa_template_Y.csv"
    path_cam = OUT_DIR / "iaa_template_Cam.csv"
    template_df.to_csv(path_y, index=False, encoding="utf-8-sig")
    template_df.to_csv(path_cam, index=False, encoding="utf-8-sig")
    print(f"Saved template for Ý: {path_y}")
    print(f"Saved template for Cẩm: {path_cam}")

    # 3. Create Codebook Guidelines Markdown
    codebook_path = OUT_DIR / "CODEBOOK_IAA_GUIDELINES.md"
    with open(codebook_path, "w", encoding="utf-8") as f:
        f.write("""# Hướng Dẫn Gán Nhãn Độc Lập (IAA Codebook) — Ý & Cẩm

**Mục tiêu:** Hai người gán nhãn độc lập trên 300 review để đo lường độ đồng thuận liên người chấm (Inter-Annotator Agreement - Cohen's Kappa & Krippendorff's Alpha).

---

## 1. Nguyên Tắc Cơ Bản
1. **Gán nhãn độc lập 100%:** Ý và Cẩm tuyệt đối không trao đổi trong quá trình gán nhãn 300 review này.
2. **Một review có thể chứa nhiều khía cạnh (Multi-aspect):** Nếu review đề cập cả chất lượng lẫn đóng gói, gán nhãn cả hai. Nếu review không nhắc đến khía cạnh nào, để trống.
3. **Giá trị Polarity được phép điền:**
   - `Positive`: Khen ngợi, hài lòng, vượt kỳ vọng.
   - `Negative`: Phàn nàn, thất vọng, khiếm khuyết, lỗi.
   - `Neutral`: Nhắc đến nhưng mang tính mô tả trung tính, không rõ khen/chê.
   - *Để trống*: Không được đề cập trong review.

---

## 2. Định Nghĩa 8 Khía Cạnh (Aspect Taxonomy)

| # | Khía cạnh | Định nghĩa | Ví dụ từ khóa / câu |
|---|---|---|---|
| 1 | **Domain_Experience** | Trải nghiệm tổng thể với sản phẩm, tác giả, nghệ sĩ, hương vị, cảm xúc chung khi thưởng thức. | "Great music", "Delicious taste", "Love this band", "Tastes terrible" |
| 2 | **Product_Performance_Usability** | Khả năng sử dụng, chức năng, độ bền bỉ, tính tiện dụng của sản phẩm. | "Works as expected", "Easy to use", "CD stopped playing", "Hard to open" |
| 3 | **Product_Condition_Quality** | Tình trạng vật lý của sản phẩm khi nhận, độ nguyên vẹn, trầy xước, đĩa xước, thực phẩm tươi/hỏng. | "Scratched CD", "Damaged case", "Expired food", "Mint condition" |
| 4 | **Delivery_Fulfillment** | Thời gian giao hàng, tốc độ vận chuyển, đúng hẹn hay chậm trễ. | "Arrived fast", "Super late shipping", "Delivered on Sunday", "Lost in transit" |
| 5 | **Packaging_Presentation** | Đóng gói bên ngoài, bọc hàng, hộp đựng, túi chống sốc. | "Great bubble wrap", "Box was crushed", "Poor packaging", "Nicely packed" |
| 6 | **Customer_Service_Returns** | Dịch vụ hỗ trợ, đổi trả, hoàn tiền, thái độ của người bán. | "Seller issued refund immediately", "Horrible customer support", "Easy return" |
| 7 | **Price_Value** | Giá tiền, tính kinh tế, đáng đồng tiền bát gạo, đắt hay rẻ. | "Great value for money", "Too expensive", "Overpriced", "Bargain deal" |
| 8 | **Listing_Expectation_Compatibility** | Khớp nối giữa mô tả trên web và hàng thực tế, tương thích định dạng, hình ảnh có đúng không. | "Smaller than pictured", "Different edition than described", "Doesn't match photo" |

---

## 3. Cách Điền Vào File Template
- Điền cột `{Aspect}_polarity`: Điền một trong `Positive`, `Negative`, `Neutral`.
- Điền cột `{Aspect}_evidence`: Trích dẫn cụm từ ngắn gọn trong review chứng minh cho nhận định đó (ví dụ: *"arrived 3 days late"*).
""")
    print(f"Saved guidelines: {codebook_path}")

if __name__ == "__main__":
    sample_reviews()
