# PROJECT_BRIEF.md — Research Project Specification

> **Source of Truth**: `materials/BM/BM02.docx` — *Đề cương Công trình Nghiên cứu Khoa học Sinh viên Năm học 2026 – 2027* (Form `TT/P.QLPTKHCN/13/BM02`).

---

## 1. Administrative Overview

- **Vietnamese Title**: *Ứng dụng mô hình ngôn ngữ lớn (LLM) và hệ thống đa tác tử (Multi-agents) hỗ trợ ra quyết định tham khảo trong phân tích tài chính và giao dịch chứng khoán.*
- **English Working Title**: *Applying Large Language Models (LLMs) and Multi-Agent Systems for Reference Decision Support in Financial Analysis and Stock Trading (Vietnamese Stock Market).*
- **Program**: Student Scientific Research (*Nghiên cứu Khoa học Sinh viên — NCKHSV*), Academic Year 2026–2027, Ton Duc Thang University (TDTU).
- **Project Period**: October 2026 – May 2027 (`10/2026 – 05/2027`).
- **Historical Data Coverage**: January 2020 – September 2026 (`01/2020 – 09/2026`, i.e., `2020-01-01` to `2026-09-30`).
- **Approved Budget**: **2,600,000 VND** (2,000,000 VND LLM API + 600,000 VND Compute/Storage via Google Colab Pro for 2 peak months).

---

## 2. Research Motivation & Problem Statement

Equity markets simultaneously produce heterogeneous information streams: daily price and trading volume, periodic financial statements, formal corporate disclosures (*công bố thông tin*), and financial news (*tin tức*). Synthesizing these sources manually is slow, susceptible to subjective bias, and struggles to systematically exploit unstructured Vietnamese financial text.

While recent international frameworks—such as **TradingAgents** (Xiao et al., 2024/2025), **FinCon** (Yu et al., 2024), **FinMem** (Yu et al., 2023), and **FinRobot** (Zhou et al., 2024)—demonstrate the promise of decomposing financial analysis across specialized LLM agents, significant gaps remain when translating this paradigm to Vietnam:
1. Prior studies predominantly target the **U.S. equity market** and **English-language text**, leaving Vietnamese corporate disclosures, accounting conventions, and HOSE market microstructure under-explored.
2. Most multi-agent trading architectures lack explicit **Market Regime Detection** (*nhận diện chế độ thị trường*; cf. Pei et al., 2024/2025) and systematic integration of **Event Study** evidence around corporate disclosure dates.
3. LLM-based financial backtests are vulnerable to **information leakage and look-ahead bias** (*Profit Mirage*, Li et al., 2025), both from asynchronous publication lags in financial data and from LLM pre-training cutoff overlap with historical test periods.

---

## 3. Research Objectives & Expected Outcomes (BM02 Section 6)

1. **System Construction**: Build an LLM-based multi-agent system capable of synthesizing quantitative market/accounting data and structured Vietnamese textual signals (news and corporate disclosures) to support **reference-only** stock trend prediction (**Up / Down / Sideways** — *tăng / giảm / đi ngang*).
2. **Empirical Evaluation**: Quantify system performance on out-of-sample historical Vietnamese data using both **predictive metrics** (`Accuracy`, `F1-score`) and **investment backtest metrics** (`Return`, `Sharpe Ratio`), benchmarked against baseline methods (*phương pháp đối chứng*) and component-level **ablation studies** (*phân tích loại bỏ từng tác tử ở mức phù hợp*).
3. **Limitation & Failure-Mode Analysis**: Empirically characterize the operational limits of LLMs and multi-agent architectures on Vietnamese stock data across four dimensions explicitly specified in BM02:
   - **Hallucination** (*ảo giác*)
   - **Information Leakage** (*rò rỉ thông tin*)
   - **Cost** (*chi phí*)
   - **Stability / Reproducibility** (*độ ổn định*)

---

## 4. Research Scope & Hard Constraints (BM02 Section 4)

| Dimension | Authoritative Constraint from `BM02.docx` | Operational Instantiation & Notes |
| :--- | :--- | :--- |
| **Exchange & Universe Size** | **5–10 listed stocks on HOSE**, prioritizing same-industry or comparable characteristics | DEC-001 locks **7 HOSE commercial banks** (`VCB, BID, CTG, MBB, ACB, TCB, VPB`) + `VNINDEX` benchmark (approved 2026-12-15; see `DECISIONS.md` `DEC-001`). |
| **Data Granularity & Window** | Daily data across **`[01/2020 – 09/2026]`** (`2020-01-01` to `2026-09-30`) | Modalities: daily OHLCV, financial statements, corporate disclosures, and Vietnamese financial news. |
| **Chronological Data Splits** | Train/Calibration: **`01/2020 – 12/2024`**<br>Validation: **`01/2025 – 12/2025`**<br>Test: **`01/2026 – 09/2026`** | **Strict temporal ordering**; zero random shuffling across or within splits. |
| **Task Formulation** | Reference-only 3-class trend analysis & prediction: **Up / Down / Sideways** (*tăng / giảm / đi ngang*) | Decision-support output only; not automated live trading or personalized financial advice. |
| **Evaluation Regime** | Historical **backtest** with explicit control of data & LLM information leakage | Point-in-time (`as_of`) filtering enforced across all inputs; LLM knowledge-cutoff & leakage audits required. |

---

## 5. Methodology Overview (BM02 Section 5)

1. **Literature Synthesis & Data Engineering**:
   - Synthesize prior art in financial LLMs, multi-agent trading, regime council weighting, event-aware sentiment, and leakage auditing.
   - Collect, clean, deduplicate, and temporally align daily OHLCV, quarterly/annual financial statements (respecting publication lags), HOSE/IR corporate disclosures, and Vietnamese financial news.
2. **LLM Structured Information Extraction**:
   - Use schema-constrained LLM prompts (`temperature = 0.0`) to extract structured representations (event category, sentiment polarity/intensity, directional impact, rationale) from Vietnamese disclosures and news, bridging qualitative text and quantitative modeling.
3. **Multi-Agent Architecture (referencing *TradingAgents*)**:
   - Coordinate specialized analytical roles with controlled synthesis:
     - **Technical Analysis Agent** (*Tác tử phân tích kỹ thuật*)
     - **Fundamental Analysis Agent** (*Tác tử phân tích cơ bản*)
     - **News & Corporate Disclosure Agent** (*Tác tử tin tức / công bố thông tin*)
   - Integrate **Market Regime Detection** (*nhận diện chế độ thị trường*) and **Risk Management** (*quản trị rủi ro*) into a controlled aggregation / judge pipeline producing auditable 3-class trend decisions (`UP` / `DOWN` / `SIDEWAYS`).
4. **Event Study Integration**:
   - Conduct statistical **Event Studies** around corporate disclosure dates to measure abnormal price reactions and inject historical event-response priors (estimated strictly without look-ahead) as supporting analytical context.
5. **Leakage-Controlled Backtesting, Baselines & Ablation**:
   - Evaluate strictly out-of-sample on `01/2026 – 09/2026` using `Accuracy`, `F1-score`, `Return`, and `Sharpe Ratio`.
   - Compare against quantitative, rule-based, passive, and single-LLM baselines.
   - Perform systematic **ablation studies** removing individual agents and supporting modules (regime detection, event study, risk management) to isolate component contributions.

---

## 6. Authoritative Reference Baseline (BM02 Section 8)

1. Xiao, Y., Sun, E., Luo, D., & Wang, W. (2024/2025). *TradingAgents: Multi-Agents LLM Financial Trading Framework*.
2. Yu, Y., Yao, Z., Li, H., et al. (2024). *FinCon: A Synthesized LLM Multi-Agent System with Conceptual Verbal Reinforcement for Enhanced Financial Decision Making*.
3. Yu, Y., Li, H., Chen, Z., et al. (2023). *FinMem: A Performance-Enhanced LLM Trading Agent with Layered Memory and Character Design*.
4. Zhou, T., Wang, P., Wu, Y., & Yang, H. (2024). *FinRobot: AI Agent for Equity Research and Valuation with Large Language Models*.
5. Lee, J., Stevens, N., Han, S. C., & Song, M. (2024). *A Survey of Large Language Models in Finance (FinLLMs)*.
6. Li, X., Zeng, Y., Xing, X., & Xu, J. (2025). *Profit Mirage: Revisiting Information Leakage in LLM-based Financial Agents*.
7. Pei, Y., Ge, Z., Zheng, J., & Cartlidge, J. (2024/2025). *Market Regime Council for Dynamic Credit Assignment in Multi-Agent LLM Decision Systems*.
8. Wang, Y., & Wei, Q. (2024/2025). *Event-Aware Sentiment Factors from LLM-Augmented Financial Tweets: A Transparent Framework for Interpretable Quant Trading*.
9. Khanh, T. Q., Dong, N. H., Huyen, N. T., Long, D. H., Hoang, N. H., & Anh, N. P. (2025). *Analyzing Effects of News on Manipulated Stock Price using Large Language Model and Statistical Tests: Evidence in Vietnam Market*. 2025 Conference on Digital Economy and Fintech Innovation (DEFI).

---

## 7. Schedule & Budget Summary (BM02 Sections 9 & 10)

### 7.1 Milestone Schedule
| Month | Key Activities | Expected Deliverable | Cumulative Progress |
| :---: | :--- | :--- | :---: |
| **10/2026** | Literature review; select 5–10 HOSE stocks & data sources; design dataset schema | Literature synthesis, research gap, stock list, data schema | **15%** |
| **11/2026** | Collect, clean, align price/financials/news/disclosures; quant features; LLM text extraction | Standardized multimodal historical dataset (`01/2020–09/2026`) | **35%** |
| **12/2026** | Design Multi-Agent architecture & coordination mechanism; build working prototype | Agent architecture, coordination protocol, validated prototype | **50%** |
| **01/2027** | Build Market Regime module, Event Study around disclosures, Risk Management; full 3-class pipeline | Complete integrated experimental system & Event Study results | **70%** |
| **02/2027** | Temporal leakage audit; run backtests (`Accuracy`, `F1-score`, `Return`, `Sharpe Ratio`), baselines & ablations | Validated backtest suite, comparison tables, ablation findings | **90%** |
| **03/2027** | Analyze limitations (hallucination, leakage, cost, stability); draft & revise Faculty defense report | Complete research report & limitation analysis | **95%** |
| **04/2027** | Faculty-level defense (*nghiệm thu cấp khoa*), post-committee revisions & dossier submission | Final revised work & Faculty acceptance dossier | **100%** |
| **05/2027** | University-level reporting (*báo cáo cấp Trường*) & award submissions (if applicable) | University-level submission package | **X** |

### 7.2 Budget Allocation
- **LLM API** (structured extraction from news/disclosures; multi-agent backtest, baseline, and ablation runs): **2,000,000 VND**
- **Compute & Storage** (Google Colab Pro, 2 peak months): **600,000 VND**
- **Total Approved / Requested Support**: **2,600,000 VND**
