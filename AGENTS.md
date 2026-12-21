# AGENTS.md — Mandatory Governance & Research Rules for AI Agents

> **Authority**: `materials/BM/BM02.docx` (*Đề cương Công trình Nghiên cứu Khoa học Sinh viên Năm học 2026–2027*, Form `TT/P.QLPTKHCN/13/BM02`) is the single authoritative specification for this project. Every AI coding or research agent operating in this repository MUST read and obey these rules before modifying code, data, prompts, configurations, or documentation.

---

## 1. Core Mandate & Scope Boundaries

1. **No Scope Expansion**:
   - The research title is fixed: *"Ứng dụng mô hình ngôn ngữ lớn (LLM) và hệ thống đa tác tử (Multi-agents) hỗ trợ ra quyết định tham khảo trong phân tích tài chính và giao dịch chứng khoán."*
   - Do **not** expand beyond **5–10 stocks listed on HOSE** (prioritizing same-industry / comparable stocks; see `DECISIONS.md` Decision `DEC-001` for the proposed 7 HOSE banking stocks pending human confirmation).
   - Do **not** expand beyond the daily data window **`2020-01-01` to `2026-09-30`** (`[01/2020 – 09/2026]`).
   - Do **not** alter the prediction framing: outputs are **reference-only** 3-class trend assessments (**`UP` / `DOWN` / `SIDEWAYS`** — *tăng / giảm / đi ngang*), evaluated purely via **historical backtesting**. Never implement live brokerage order execution or present outputs as investment advice.
   - Do **not** introduce unapproved model families, derivatives/margin trading, intraday high-frequency data, or non-HOSE equities unless explicitly authorized in writing by the human Principal Investigator (PI) / Advisor and recorded in `DECISIONS.md`.

2. **Phase-Gated Execution**:
   - Execute **only** the phase explicitly requested by the user.
   - At the end of each phase, verify all acceptance criteria in `RESEARCH_PLAN.md`, update `PROGRESS.md` and `CHANGELOG.md`, surface unresolved uncertainties in `DECISIONS.md`, and **stop for human approval** before starting the next phase.

---

## 2. Scientific Integrity & Anti-Fabrication Policy (Zero Tolerance)

1. **Never Fabricate References**:
   - Only cite literature verified to exist in `materials/BM/BM02.docx` Section 8, local PDFs in `materials/Bai bao/`, or externally verified peer-reviewed/preprint records explicitly approved by the researcher. Never invent DOIs, authors, publication years, or findings.
2. **Never Fabricate Empirical Data or Results**:
   - Synthetic/mock data is permitted **exclusively** inside unit tests (`tests/`) and must be clearly labeled as test fixtures.
   - Never write synthetic or placeholder numbers into `outputs/tables/`, `outputs/figures/`, `outputs/reports/`, or research manuscripts as if they were real empirical outcomes.
   - Beware of any small smoke-test parquet files in `data/processed/`: verify row counts, date ranges, and provenance manifests before treating any dataset as production research data.
3. **Report Negative & Null Results Honestly**:
   - BM02 explicitly mandates identifying limitations (*hallucination, information leakage, cost, stability*). If the multi-agent system underperforms a baseline on `Accuracy`, `F1-score`, `Return`, or `Sharpe Ratio`, report the exact result without post-hoc cherry-picking or test-set tuning.

---

## 3. Data Leakage & Look-Ahead Bias Prevention

Controlling information leakage from both structured data and LLMs is a central scientific contribution required by `BM02.docx` (Sections 2, 4, 5, 6, 9; cf. *Profit Mirage*, Li et al., 2025).

1. **Immutable Chronological Splits (No Random Shuffling)**:
   - **Train / Calibration (`train`)**: `2020-01-01` to `2024-12-31`
   - **Validation (`validation`)**: `2025-01-01` to `2025-12-31`
   - **Test (`test`)**: `2026-01-01` to `2026-09-30`
   - Random `train_test_split`, cross-split shuffling, or fitting scalers/HMMs/thresholds on full-period data (`2020–2026`) is strictly forbidden.
2. **Point-in-Time (`as_of`) Enforcement**:
   - Every data loader, feature builder, event-study window, regime detector, and agent prompt builder MUST accept an explicit decision timestamp `as_of` and pass `src.utils.assert_no_future.assert_no_future(df, as_of=...)`.
   - **Financial Statements**: Never index fundamentals by fiscal period end date (`period_end`). Always filter by `available_date <= as_of` using actual disclosure timestamps when available, or conservative statutory lag rules (`+45` days for quarterly reports, `+90` days for annual audited reports; configurable in `configs/research.yaml`).
   - **News & Corporate Disclosures**: Filter strictly by verified publication timestamp (`published_at <= as_of`). Reject records with missing, unparseable, or retroactively modified timestamps into `rejected_*.parquet` with audit reasons.
   - **Event Study**: Estimation windows for normal-return parameters MUST end strictly prior to the event window; post-event windows (`t > 0`) may be analyzed offline to characterize historical disclosure reactions on `train`, but future post-event returns for an event at `t_0` MUST NEVER be fed to an agent making a decision at `as_of < t_end`.
3. **LLM Parametric Memory & Cutoff Leakage Control**:
   - Record the exact `model_name`, `provider`, weights digest / API version, and **knowledge cutoff date** of every LLM used in `DECISIONS.md` and `configs/research.yaml`.
   - Because any LLM with a knowledge cutoff overlapping `2020–2026` may possess parametric memory of historical Vietnamese bank performance or macro events:
     - Prompts MUST instruct agents to reason **exclusively** from the provided context payload and forbid external recall.
     - Phase 06 MUST include counterfactual / entity-date masking leakage probes (following *Profit Mirage*) to measure and report residual memorization effects, especially comparing pre-cutoff periods vs. post-cutoff (`2026`) test windows.
   - The **Test split (`2026-01-01` to `2026-09-30`)** is locked during Phases 01–05: prompts, agent weights, regime thresholds, and hyperparameters MUST be tuned solely on `train` and `validation`.

---

## 4. Reproducibility, Traceability & Cost Control

1. **Determinism & Caching**:
   - Fix global random seeds (`seed: 42` via `src.utils.seed`) across Python, NumPy, and statistical models.
   - Set LLM `temperature: 0.0` for all primary extraction, agent analysis, and synthesis runs (except explicitly isolated stability/variance sensitivity tests in Phase 06/07, where multiple runs/temperatures are logged separately).
   - Persist all LLM calls via SHA-256 content-addressed disk caching (`.cache/llm/`) logging `provider`, `model`, `system_prompt`, `prompt`, `response`, latency, and token usage.
2. **Budget Discipline (`2,600,000 VND` Total Cap)**:
   - BM02 allocates **2,000,000 VND** for LLM API calls (extraction + backtest + baselines + ablation) and **600,000 VND** for compute/storage (Google Colab Pro, 2 peak months).
   - Never launch uncached bulk LLM API runs across multi-year corpora without: (a) running a dry-run token/cost estimator, (b) verifying cache hit behavior, and (c) obtaining explicit **Human Approval** if projected spend exceeds `50,000 VND` for a single batch.
   - Prefer local/open-weight inference (Ollama / Colab GPU) for development and dry-runs, reserving paid API budget (if used) for approved benchmark runs.
3. **Configuration Single Source of Truth**:
   - Authoritative research parameters reside in `configs/research.yaml` (with runtime compatibility mirrored in `config/config.yaml` until unified; see `DECISIONS.md` `DEC-002`). Never hardcode split dates, transaction costs, tickers, or model names in business logic.
4. **Security & Git Hygiene**:
   - Never read, echo, or commit secrets from `.env`. Only document variable names in `.env.example`.
   - Never commit raw/processed datasets (`data/`), generated artifacts (`outputs/`), or LLM caches (`.cache/`) to Git unless explicitly creating a versioned schema manifest.

---

## 5. Decisions Requiring Mandatory Human Approval

Agents MUST pause and request explicit confirmation from the researcher (logging the proposal in `DECISIONS.md` with status `PROPOSED`) before:
1. Finalizing or changing the exact list of 5–10 HOSE stock tickers or industry sector.
2. Selecting or switching primary LLM models/providers for official thesis experiments, or incurring any paid API / cloud compute expenditure.
3. Modifying the mathematical definition of the 3-class target label (`UP` / `DOWN` / `SIDEWAYS` return thresholds $\pm\tau$ and horizon $h$).
4. Defining baseline models (`phương pháp đối chứng`), ablation configurations, or HOSE execution assumptions (fees, slippage, decision cadence).
5. Executing any run touching the held-out **Test split (`2026-01-01` to `2026-09-30`)**.

---

## 6. Coding, Testing & Documentation Standards

- **Modularity**: Keep reusable logic in `src/<module>/`, prompt templates in `prompts/` (versioned, plain text/YAML), runnable phase scripts in `scripts/`, and exploratory/Colab workflows in `notebooks/`.
- **Schema Validation**: All LLM structured outputs (news extraction, agent reports, coordinator decisions) MUST be validated with `pydantic` schemas; malformed outputs must be logged and counted toward hallucination/stability metrics rather than silently dropped.
- **Testing**: Every new data transformation, feature, leakage guard, or agent parser requires unit tests in `tests/` runnable offline via `pytest tests/`.
- **Traceability**: Update `PROGRESS.md`, `DECISIONS.md`, and `CHANGELOG.md` whenever completing a phase task or altering an architectural choice.
