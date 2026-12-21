# RESEARCH_PLAN.md — Phased Implementation Plan (Phases 00–08)

> **Alignment**: Mapped 1-to-1 against `materials/BM/BM02.docx` Sections 4, 5, 6, 9, and 10. No phase may expand scope beyond 5–10 HOSE stocks, daily data in `[01/2020 – 09/2026]`, chronological splits (`2020–2024` / `2025` / `01–09/2026`), and reference-only 3-class trend prediction (`UP` / `DOWN` / `SIDEWAYS`).

---

## Phase Overview & BM02 Timeline Mapping

| Phase | Title | BM02 Month(s) | BM02 Cumulative Target | Current Status |
| :---: | :--- | :---: | :---: | :---: |
| **00** | Research Workspace Initialization & Governance | Foundation (`10/2026`) | Pre-15% Gate | **Completed** |
| **01** | Literature Review, Stock Universe Lock & Data Schema Specification | `10/2026` | **15%** | Pending Approval |
| **02** | Multimodal Data Acquisition, Cleaning & Point-in-Time Alignment | `11/2026` (Part A) | ~25% | Pending |
| **03** | Quantitative Feature Engineering & LLM Structured Extraction | `11/2026` (Part B) | **35%** | Pending |
| **04** | Multi-Agent Architecture & Controlled Synthesis Prototype | `12/2026` | **50%** | Pending |
| **05** | Market Regime Detection, Event Study & Risk Management Integration | `01/2027` | **70%** | Pending |
| **06** | Information Leakage Audit, Out-of-Sample Backtest, Baselines & Ablation | `02/2027` | **90%** | Pending |
| **07** | Limitation Analysis (Hallucination, Leakage, Cost, Stability) & Report Drafting | `03/2027` | **95%** | Pending |
| **08** | Faculty Defense, Committee Revisions & University-Level Reporting | `04/2027 – 05/2027` | **100% / X** | Pending |

---

## Detailed Phase Specifications

### Phase 00 — Research Workspace Initialization & Governance
- **Objective**: Establish reproducible project structure, Python environment, research configuration, leakage prevention rules, and decision-tracking governance strictly aligned with `BM02.docx`.
- **Key Tasks**:
  1. Parse `BM02.docx` and audit existing repository code, data artifacts, and unit tests.
  2. Initialize modular directory tree (`configs/`, `docs/`, `scripts/`, `src/`, `prompts/`, `tests/`, `data/`, `outputs/`, `notebooks/`) and isolated Python virtual environment (`.venv`).
  3. Author governance and tracking files (`AGENTS.md`, `PROJECT_BRIEF.md`, `RESEARCH_PLAN.md`, `PROGRESS.md`, `DECISIONS.md`, `CHANGELOG.md`, `configs/research.yaml`, `README.md`).
  4. Reconcile `configs/research.yaml` with legacy `config/config.yaml` and verify unit test suite (`pytest tests/`).
- **Deliverables**:
  - Governance & documentation suite at repository root + `configs/research.yaml`.
  - Working `.venv` environment passing environment and unit checks.
- **Acceptance Criteria**:
  - Every constraint, split date, metric, reference, timeline milestone, and budget line from `BM02.docx` is accurately captured without scope creep.
  - All existing unit tests pass (`0` regressions) and open decisions requiring human sign-off are explicitly logged in `DECISIONS.md`.

---

### Phase 01 — Literature Review, Stock Universe Lock & Data Schema Specification
- **BM02 Alignment**: `10/2026` (15% milestone).
- **Objective**: Synthesize the 9 core references in BM02 (and local PDFs in `materials/Bai bao/`), formally lock the 5–10 HOSE stock universe and data sources, and specify point-in-time schemas for all datasets.
- **Key Tasks**:
  1. Produce a structured literature synthesis covering multi-agent trading (*TradingAgents, FinCon, FinMem, FinRobot*), FinLLMs (*Lee et al., 2024*), regime council weighting (*Pei et al., 2024/2025*), event-aware sentiment (*Wang & Wei, 2024/2025*), leakage auditing (*Profit Mirage, Li et al., 2025*), and Vietnamese news/price analysis (*Khanh et al., 2025*).
  2. Obtain human approval on the final 5–10 HOSE stock list (e.g., confirming the 7 HOSE commercial banks `VCB, BID, CTG, MBB, ACB, TCB, VPB` + `VNINDEX`).
  3. Define formal schemas and point-in-time timestamp contracts (`trade_date`, `period_end`, `available_date`, `published_at`, `ingested_at`) for OHLCV, financial statements, corporate disclosures, and news.
  4. Audit existing `src/data/` modules against the locked schemas and identify any gaps before bulk collection.
- **Deliverables**:
  - `docs/01_literature_review.md` (grounded strictly in verified papers; zero fabricated citations).
  - `docs/01_universe_and_data_schema.md` (stock selection justification, source priority matrix, schema contracts).
- **Acceptance Criteria**:
  - Human PI approves stock universe (`DEC-001`) and data sources.
  - Every dataset schema defines an explicit point-in-time availability column compatible with `assert_no_future`.

---

### Phase 02 — Multimodal Data Acquisition, Cleaning & Point-in-Time Alignment
- **BM02 Alignment**: `11/2026` Part A (toward 35% milestone).
- **Objective**: Collect, clean, deduplicate, and temporally align historical daily price/volume, financial statements, corporate disclosures, and Vietnamese news across `2020-01-01` to `2026-09-30`.
- **Key Tasks**:
  1. Ingest and validate daily adjusted/unadjusted OHLCV for the approved HOSE universe and `VNINDEX` (`2020-01-01` – `2026-09-30`), checking trading-calendar continuity, HOSE $\pm 7\%$ daily limits, and corporate-action adjustments.
  2. Ingest quarterly and annual financial statements; enforce `available_date` via actual disclosure dates where verifiable or statutory publication delay rules (`+45d` quarterly / `+90d` annual), never `period_end`.
  3. Collect corporate disclosures (*công bố thông tin*) and Vietnamese financial news (*tin tức*); execute text cleaning, ticker-entity linking, MinHash/near-duplicate deduplication, and strict `published_at` verification (quarantining ambiguous timestamps to `rejected_*.parquet`).
  4. Partition master tables chronologically into `train` (`2020-01-01`–`2024-12-31`), `validation` (`2025-01-01`–`2025-12-31`), and `test` (`2026-01-01`–`2026-09-30`) manifests without shuffling, and generate data coverage/quality reports.
- **Deliverables**:
  - Versioned dataset manifests and quality tables in `outputs/tables/` (`data_quality.csv`, `fundamentals_coverage.csv`, `events_coverage.csv`, `news_coverage.csv`) + coverage visualizations in `outputs/figures/`.
  - Reproducible ingestion scripts in `scripts/` + automated point-in-time tests in `tests/`.
- **Acceptance Criteria**:
  - 100% of records in `data/processed/` cover `[2020-01-01, 2026-09-30]`, pass schema & `assert_no_future` checks, and replace any tiny smoke-test fixture parquets with documented provenance.
  - Zero cross-split leakage or duplicate article IDs.

---

### Phase 03 — Quantitative Feature Engineering & LLM Structured Extraction
- **BM02 Alignment**: `11/2026` Part B (completes **35%** milestone).
- **Objective**: Construct point-in-time quantitative indicators and bridge qualitative Vietnamese text into structured features via deterministic LLM extraction, plus define the 3-class trend target (`UP` / `DOWN` / `SIDEWAYS`).
- **Key Tasks**:
  1. Lock the 3-class target label definition (`DEC-003`: horizon $h$ trading days and neutral threshold $\pm\tau$, calibrated strictly on `train` `2020–2024`).
  2. Implement `src/features/` for technical indicators (trend, momentum, volatility, volume) and sector-appropriate fundamental ratios using trailing `available_date <= as_of` data; fit any scalers/quantiles on `train` only.
  3. Design versioned extraction prompts (`prompts/extraction_*.yaml`) and `pydantic` schemas in `src/llm/` to extract structured fields from news and corporate disclosures (event type, sentiment polarity/score, expected horizon, key evidence span, confidence).
  4. Estimate token volume and API/compute cost; after human budget sign-off (`DEC-004`), run cached (`temperature=0.0`) extraction and audit extraction accuracy / JSON validity on a manually inspected `train`/`validation` sample.
- **Deliverables**:
  - `src/features/` quantitative feature pipeline + unit tests.
  - `src/llm/schemas.py` & `prompts/` extraction templates + cached structured text feature table.
  - Cost & extraction quality audit report (`docs/03_feature_and_extraction_report.md`).
- **Acceptance Criteria**:
  - Zero `NaN` look-ahead contamination; scalers serialized from `train` (`2020–2024`) only.
  - Schema validation pass rate and malformed/hallucinated JSON rate explicitly logged; API spend stays strictly within the approved phase sub-budget.

---

### Phase 04 — Multi-Agent Architecture & Controlled Synthesis Prototype
- **BM02 Alignment**: `12/2026` (**50%** milestone).
- **Objective**: Design and implement the LLM multi-agent framework (referencing *TradingAgents*) with specialized agents and a controlled coordination/synthesis protocol.
- **Key Tasks**:
  1. Implement specialized role agents in `src/agents/` with strict `pydantic` I/O contracts and versioned prompts (`prompts/agents/`):
     - **Technical Analysis Agent** (*Tác tử phân tích kỹ thuật*)
     - **Fundamental Analysis Agent** (*Tác tử phân tích cơ bản*)
     - **News & Disclosure Agent** (*Tác tử tin tức / công bố thông tin*)
  2. Implement the **Controlled Coordinator / Synthesis Mechanism** (structured evidence aggregation / bounded debate & judge referencing *TradingAgents* / *FinCon*) outputting `{trend_class: UP|DOWN|SIDEWAYS, confidence, rationale, cited_evidence_ids}`.
  3. Enforce strict anti-hallucination grounding checks (verifying cited numerical/article IDs exist in the `as_of` input context).
  4. Validate end-to-end prototype execution on `train` / early `validation` slices (never touching `test`).
- **Deliverables**:
  - `src/agents/` implementation, `prompts/agents/` templates, and architecture specification `docs/04_multi_agent_architecture.md`.
  - End-to-end offline unit/integration tests with mocked & cached LLM calls.
- **Acceptance Criteria**:
  - Every agent receives strictly `as_of`-filtered context verified by `assert_no_future`.
  - Prototype deterministically produces valid 3-class predictions (`UP` / `DOWN` / `SIDEWAYS`) with traceable evidence citations on validation dry-runs.

---

### Phase 05 — Market Regime Detection, Event Study & Risk Management Integration
- **BM02 Alignment**: `01/2027` (**70%** milestone).
- **Objective**: Build and integrate the Market Regime Detection module, corporate-disclosure Event Study module, and Risk Management layer into the complete 3-class prediction and reference trading pipeline.
- **Key Tasks**:
  1. **Market Regime Detection (`src/regime/`)**: Implement regime classification (e.g., bull / bear / sideways-volatile via rule-based + statistical/HMM estimators fit exclusively on `train` `VNINDEX` returns/volatility and filtered causally forward at `as_of`, without Viterbi full-sample smoothing look-ahead); connect regime state to dynamic agent weighting / synthesis context (cf. *Pei et al., 2024/2025*).
  2. **Event Study (`src/eventstudy/`)**: Measure abnormal returns ($AR$, $CAR$) around corporate disclosure dates using market-model / market-adjusted benchmarks estimated strictly on pre-event windows within `train`; package historical event-type reaction statistics (from `train` / prior to `as_of` only) as supporting evidence for the News/Disclosure and Coordinator agents.
  3. **Risk Management (`src/agents/` or `src/backtest/`)**: Implement risk controls (volatility/regime exposure caps, low-confidence `SIDEWAYS`/hold gating, drawdown & concentration guards, HOSE lot-size = 100 and $\pm 7\%$ price-limit awareness).
  4. Integrate all components into the unified end-to-end decision pipeline and verify on `validation` (`2025-01-01` – `2025-12-31`).
- **Deliverables**:
  - `src/regime/`, `src/eventstudy/`, and risk management modules + unit tests.
  - Event Study statistical summary tables/plots (`train` period) and `docs/05_regime_eventstudy_risk.md`.
- **Acceptance Criteria**:
  - Causal regime filtering verified (`output(as_of)` invariant when future rows $> as_of$ are truncated).
  - Event study never leaks post-`as_of` prices into decision prompts.
  - Integrated pipeline runs cleanly across `validation` (`2025`).

---

### Phase 06 — Information Leakage Audit, Out-of-Sample Backtest, Baselines & Ablation
- **BM02 Alignment**: `02/2027` (**90%** milestone).
- **Objective**: Verify leakage controls, freeze all model/prompt configurations after `validation`, and execute official out-of-sample evaluation, baseline comparisons, and ablation studies on `test` (`2026-01-01` – `2026-09-30`).
- **Key Tasks**:
  1. **Formal Leakage Audit**: Execute automated timestamp truncation invariance tests across the entire pipeline and run LLM memorization / entity-masking probes (referencing *Profit Mirage*, Li et al., 2025).
  2. **Point-in-Time Backtest Engine (`src/backtest/`)**: Simulate historical portfolio mapping 3-class reference signals (`UP` / `DOWN` / `SIDEWAYS`) to long/cash/rebalance positions under HOSE rules (lot size 100, transaction fee, 0.10% sell tax, settlement/execution lag without same-close execution bias).
  3. **Baselines (`src/experiments/`)**: Run approved baseline methods (`DEC-005`), e.g., Buy-and-Hold (equal-weight universe & `VNINDEX`), technical rule baseline, quantitative ML baseline (trained on `2020–2024`, tuned on `2025`), and single-agent / monolithic LLM baseline.
  4. **Official Test Run & Ablation Study**: Obtain human approval to unlock `test` (`2026-01-01` – `2026-09-30`); evaluate full system, baselines, and ablations (*w/o Technical Agent*, *w/o Fundamental Agent*, *w/o News/Disclosure Agent*, *w/o Market Regime*, *w/o Event Study*, *w/o Risk Management*) using **`Accuracy`**, **`F1-score`** (macro & weighted), **`Return`** (cumulative & annualized), and **`Sharpe Ratio`** (plus supporting risk metrics such as Max Drawdown).
- **Deliverables**:
  - `src/backtest/` and `src/experiments/` + leakage audit suite.
  - Official result tables (`outputs/tables/`) and figures (`outputs/figures/`) with full run manifests and git commit hashes.
- **Acceptance Criteria**:
  - `test` split (`01/2026 – 09/2026`) is evaluated under a frozen configuration logged prior to unlocking.
  - All primary BM02 metrics (`Accuracy`, `F1-score`, `Return`, `Sharpe Ratio`), baseline comparisons, and ablation tables are reproducible from cached LLM artifacts.

---

### Phase 07 — Limitation Analysis & Faculty Defense Report Preparation
- **BM02 Alignment**: `03/2027` (**95%** milestone).
- **Objective**: Conduct deep empirical analysis of the four BM02 limitation pillars and compile the complete student scientific research report for advisor review.
- **Key Tasks**:
  1. Quantify and illustrate empirical limitations on Vietnamese stock data:
     - **Hallucination**: Citation grounding failure rate, unsupported numeric claims, schema errors.
     - **Information Leakage**: Pre-cutoff (`validation`/early data) vs. post-cutoff (`2026` `test`) performance delta and masked-ticker probe outcomes.
     - **Cost**: Exact token consumption, wall-clock latency, and VND expenditure across extraction, multi-agent inference, and ablations vs. the `2,600,000 VND` budget.
     - **Stability**: Run-to-run consistency across repeated trials / slight prompt or temperature perturbations.
  2. Generate publication-ready tables and figures via `src/reporting/`.
  3. Draft the complete Vietnamese NCKHSV final report aligned with TDTU formatting requirements and iterate based on Faculty Advisor feedback.
- **Deliverables**:
  - `src/reporting/` automated table/figure builders.
  - `docs/07_limitations_analysis.md` and complete draft of the NCKHSV final report.
- **Acceptance Criteria**:
  - Every table/chart in the manuscript traces programmatically to a reproducible script and logged experiment run; zero unverified claims or fabricated references.

---

### Phase 08 — Faculty Defense, Revisions & University-Level Submission
- **BM02 Alignment**: `04/2027` (**100%**) and `05/2027` (**X**).
- **Objective**: Complete Faculty-level defense (*nghiệm thu cấp khoa*), incorporate Evaluation Committee revisions, package reproducible code/documentation archive, and prepare University-level / award dossiers.
- **Key Tasks**:
  1. Prepare defense presentation slides, executive summary, and reproducibility demonstration script.
  2. Address all critiques and revision requests from the Faculty Evaluation Committee (`04/2027`).
  3. Freeze final tagged release (`v1.0.0-defense`), verify clean-room reproduction instructions, and compile University-level reporting / student research award materials (`05/2027`).
- **Deliverables**:
  - Final revised thesis dossier, defense slides, and clean tagged repository archive.
- **Acceptance Criteria**:
  - 100% completion of Faculty acceptance requirements and full archival traceability.
