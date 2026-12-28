# Hướng Dẫn Gán Nhãn Độc Lập (IAA Codebook) — Ý & Cẩm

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
