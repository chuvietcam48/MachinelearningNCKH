# Architecture & Experimental Decisions — Re-Engagement Research Pipeline (JOItmC)

**Date Frozen:** 2026-10-04  
**Pipeline Target:** Decision-Centric Customer Re-Engagement (JOItmC)  

---

## 1. Frozen Key Decisions

| # | Decision Item | Final Frozen Specification |
|---|---|---|
| **1** | **Backend Study 4** | **Gemini Free Tier** with batched extraction ($b$ reviews per request). Strict adherence to free quota without creating multiple projects/accounts. |
| **2** | **Model Selection** | Candidate models tested in order of priority: `gemini-3.5-flash`, `gemini-3.5-flash-lite`, `gemini-2.5-flash`, `gemini-2.5-flash-lite`. Exact callable string confirmed in Step 1.<br>*Methodological Note:* If the callable free model is not `gemini-3.5-flash`, the model family differs from DSIT; this distinction is formally declared in *Methods* and *Limitations*. |
| **3** | **Budget $B$** | **0 VND / 0 USD** (Free Tier operation). |
| **4** | **Time Limit $T$** | **7 days** maximum wall-clock window. Quota resets daily at midnight Pacific Time (14:00 Vietnam Time during Daylight Saving Time until Nov 1, 2026; 15:00 thereafter). |
| **5** | **Capacity Constraint (c)** | $$\text{Total Reviews (Cả hai danh mục)} \le R_{\max} = 0.8 \times 7 \times \text{RPD} \times b - 1,000\ (\text{dự phòng thử lại})$$where $\text{RPD}$ is the verified Requests Per Day limit (5 RPM, 20 RPD on current free key) and $b$ is the verified batch size. |
| **6** | **Nominal Cost for Economics** | For calculating *decision equivalence*, return on investment, and SESOI, do **NOT** use 0 USD. Use **Nominal Cost** = Measured Tokens $\times$ Official Google Cloud / AI Studio List Price (citing exact URL and effective date). |
| **7** | **Amazon Review Categories** | **2 Categories (2018 generation, Ni et al., 2019):**<br>1. `Grocery_and_Gourmet_Food`<br>2. `CDs_and_Vinyl`<br>`Pet_Supplies` (2023) is excluded from Study 4 to prevent mixing dataset generations with divergent schemas; raw file is safely preserved in `data/amazon_reviews/`. |
| **8** | **Meta-Analysis Policy** | **NO meta-analysis** with $k = 2$. Report each category independently with descriptive cross-category comparison. |
| **9** | **Configuration $(N, K)$** | Final $(N, K)$ selected from feasibility matrix after verifying empirical quota, batching accuracy ($b$), and re-running penalized CoxPH power check ($\lambda$ tuned via validation; **đây là phép mô phỏng kỳ vọng độ rộng CI với cột nhiễu, chưa phải kết quả về descriptor thật**). History limit $K \ge 3$ (never $K=0$ to preserve 33 descriptors). |

| **10** | **33 Descriptors Partition** | Exactly **33 semantic descriptors** partitioned into **6 disjoint groups** (dominance: 1, dispersion: 1, conflict: 3, sentiment: 4, aspect_counts: 16, temporal_streak: 8). `sentiment_profile` is categorical dummy-encoded but counts as 1 descriptor. |

---

## 2. Methodological & Citation Disclosures

1. **Dataset Provenance & Citation:**
   - Both categories (`Grocery_and_Gourmet_Food` and `CDs_and_Vinyl`) are drawn from the **Amazon Reviews 2018 dataset**:
     - *Citation:* Jianmo Ni, Jiacheng Li, Julian McAuley. "Justifying Recommendations using Distantly-Labeled Reviews and Fine-Grained Aspects." *Proceedings of EMNLP-IJCNLP*, 2019, pp. 188–197.
   - Auditing legacy DSIT code confirms that prior DSIT implementations also ingested Amazon 2018 files (`reviewerID`, `unixReviewTime` in seconds) despite referencing the 2023 portal in high-level prose.
2. **Supervisor Guideline Deviation:**
   - The initial supervisory guidance recommended 3–5 categories from Amazon Reviews 2023. Our study analyzes 2 high-volume categories from the unified 2018 release to guarantee schema consistency and direct comparability with DSIT. This deviation and its rationale are formally stated in the paper's *Limitations* section.
3. **Ethics & API Terms of Service:**
   - Rate limits are managed strictly within the official quotas assigned to a single project. No rotating API keys or shadow projects are deployed.

---

## 3. Hardware Environment Diagnostic (as of 2026-10-04)

- **Operating System:** Microsoft Windows 11 Home Single Language (64-bit, Build 26200).
- **Physical Memory (RAM):** 16.0 GB total visible RAM (~2.9–3.0 GB free).
- **CPU:** 13th Gen Intel(R) Core(TM) i9-13900H (14 cores, 20 logical processors / threads).
- **GPU:** Intel(R) Iris(R) Xe Graphics (Integrated GPU, 128 MB dedicated VRAM, 2 GB shared adapter RAM). **No discrete NVIDIA GPU (`nvidia-smi` not found)**.
- **Local LLM Runtimes:** Neither `ollama` nor `llama-server` currently installed.
- **API Access:** `GEMINI_API_KEY` configured and active in system environment.
