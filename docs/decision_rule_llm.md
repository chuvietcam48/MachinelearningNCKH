# Decision Rule for LLM Extraction Architecture & Sample Limits (Study 4)

**Document Target:** Master Plan Final Section 8.1 & Study 4 Implementation  
**Status:** Operational Decision Rule  
**Date:** 2026-10-04  

---

## 1. Objective & Decision Framework

The final configuration of the LLM extraction pipeline ($N$ episodes, prior history limit $K \ge 3$, batch size $b$, and Model Backend) is selected via an objective, pre-declared multi-criteria rule **before executing production LLM runs**.

We select the **most complete configuration** ($\max N$, then $\max K$) that **simultaneously satisfies** all three boundary conditions:

$$\max_{(N, K, b)} (N, K) \quad \text{subject to:} \quad \begin{cases} 
\text{Condition (a): } \text{Null Power Simulation: } \text{95% CI of } \Delta C_0 \subseteq [-0.03, +0.03]\ \text{(mô phỏng với cột nhiễu, chưa phải kết quả về descriptor thật)} \\ 
\text{Condition (b): } \text{Execution Window } \le T = 7 \text{ days} \\ 
\text{Condition (c): } \text{Capacity: } \text{Tổng review cả hai danh mục } \le R_{\max} = 0.8 \times 7 \times \text{RPD} \times b - 1,000\ (\text{dự phòng thử lại})
\end{cases}$$

---

## 2. Decision Priorities & Cutback Sequence

1. **Power Over Cost:**
   - Statistical power is strictly dictated by the **number of observed events in the chronological test set** ($E_{\text{test}}$).
   - Truncating customer history $K$ reduces review volume per episode without reducing the number of test episodes $N_{\text{test}}$ or the observed test event count $E_{\text{test}}$.
   - **Rule:** When capacity $R_{\max}$ is exceeded, **reduce $K$ first** (e.g. from $20 \to 10 \to 5 \to 3$) while **maintaining the largest possible $N$**.
   - **Minimum $K$ Bound:** $K \ge 3$. $K = 0$ is strictly prohibited because legacy historical descriptors (`previous_*`, streaks, `days_since_last_negative`) require past observations, and setting $K = 0$ destroys the 33-descriptor partition.
   - **Lưu ý về quy mô:** $R_{\max}$ là tổng số review phân bổ cho cả hai danh mục (Grocery và CDs), không phải cho từng danh mục riêng lẻ.

2. **Null Hypothesis Equivalence Criteria (Condition a):**
   - Đây là **phép mô phỏng kỳ vọng độ rộng CI với 33 cột nhiễu Gaussian $\mathcal{N}(0, 1)$, chưa phải kết quả thực nghiệm về descriptor LLM thật**.
   - Evaluated without LLM calls via Model A + 33 random Gaussian features $\mathcal{N}(0, 1)$ with penalizer $\lambda$ selected on the independent validation split.
   - We require the empirical 95% bootstrap confidence interval (500 customer-cluster bootstrap replicates) of $\Delta C = C_{\text{noisy}} - C_{\text{base}}$ on the test fold to satisfy:
     $$[-0.03 \le \Delta C_{\text{lower}}, \Delta C_{\text{upper}} \le +0.03]$$
   - If a given $N$ yields a confidence interval wider than $\pm 0.03$, that $N$ is statistically under-powered, and the paper must formally declare an "inconclusive power" outcome.

3. **Rate Limits & API Governance:**
   - Single project only: **No rotating API keys or shadow projects** to circumvent quota limits.
   - **Hạn mức thực tế đo được từ payload lỗi chính thức của key:** **5 RPM và 20 RPD mỗi model** (`GenerateRequestsPerMinutePerProjectPerModel-FreeTier = 5`, `GenerateRequestsPerDayPerProjectPerModel-FreeTier = 20`). Mọi giả định về hạn mức 1.500 RPD không áp dụng cho key hiện tại.
   - Daily quotas reset at midnight Pacific Time (14:00 VN Time until Nov 1, 2026; 15:00 thereafter). Scheduled runs are triggered immediately following quota refresh.
   - All batch extraction calls must maintain client-side rate pacing at 10–20% below verified RPM to prevent 429 quota exhaustion.

4. **Nominal Cost for Business & Decision Equivalence:**
   - While real cloud expenditure is 0 USD under the free tier, business deployment incurs cloud compute costs.
   - For calculating *decision equivalence*, ROI, and SESOI, the analysis uses **Nominal Cost**:
     $$\text{Nominal Cost} = (\text{Total Input Tokens} \times P_{\text{input}}) + (\text{Total Output Tokens} \times P_{\text{output}})$$
     using official Google Cloud Vertex AI / AI Studio published list prices with explicit citation of URL (`https://ai.google.dev/pricing`) and retrieval date (October 2026).

