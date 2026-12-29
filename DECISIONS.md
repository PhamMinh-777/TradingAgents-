# DECISIONS.md — Research Architecture Decisions & Human Approval Log

> **Purpose**: Record all methodological, architectural, and operational decisions, their supporting rationale grounded in `BM02.docx`, and open uncertainties requiring explicit human (PI / Faculty Advisor) approval.

---

## Status Legend
- `ACCEPTED`: Adopted within Phase 00 scope and strictly compliant with `BM02.docx`.
- `PROPOSED (REQUIRES HUMAN APPROVAL)`: Documented recommendation awaiting explicit researcher/advisor confirmation before locking in downstream phases.
- `SUPERSEDED`: Replaced by a newer decision record.

---

## Active Decisions & Open Uncertainties

### DEC-001 — Stock Universe Selection (5–10 Listed HOSE Equities)
- **Date**: 2026-12-15 (Phase 01, explicit human approval)
- **Status**: `ACCEPTED`
- **Context**: `BM02.docx` Section 4 specifies *"khoảng 5–10 cổ phiếu niêm yết trên HOSE, ưu tiên lựa chọn các cổ phiếu thuộc cùng một ngành hoặc có đặc điểm tương đồng để thuận lợi cho việc so sánh."* Pre-existing `config/config.yaml` and `src/data/fundamentals.py` instantiate **7 HOSE commercial bank tickers**:
  - State-owned commercial banks (*NHTM Nhà nước*): `VCB`, `BID`, `CTG`
  - Private joint-stock commercial banks (*NHTM Cổ phần tư nhân*): `MBB`, `ACB`, `TCB`, `VPB`
  - Market benchmark: `VNINDEX`
- **Rationale**:
  1. 7 stocks lies squarely inside BM02's `[5, 10]` HOSE constraint.
  2. Same-sector comparison reduces differences in reporting structure. Verify HOSE eligibility per session.
- Locked to VCB, BID, CTG, MBB, ACB, TCB, VPB and benchmark VNINDEX only.

---

### DEC-002 — Dual Configuration Compatibility (`configs/research.yaml` & `config/config.yaml`)
- **Date**: 2026-12-14 (Phase 00)
- **Status**: `ACCEPTED`
- **Context**: Phase 00 governance establishes `configs/research.yaml` as the comprehensive research parameter specification, whereas pre-existing modules (`src/utils/paths.py`, `src/utils/config.py`, and 33 unit tests) read `config/config.yaml`.
- **Decision**:
  1. Establish `configs/research.yaml` as the authoritative, full-scope research specification covering BM02 governance, chronological splits, leakage guards, 3-class target settings, multi-agent roles, regime/event-study parameters, evaluation metrics, and the `2,600,000 VND` budget cap.
  2. Expose `RESEARCH_CONFIG_PATH` and `load_research_config()` in `src/utils/` while keeping `config/config.yaml` intact and synchronized on shared runtime keys so zero existing imports or unit tests break.
- **Consequences**: Complete backward compatibility with existing `src/` tests and clean forward migration for Phases 01–08.

---

### DEC-003 — Definition of 3-Class Reference Trend Label (`UP` / `DOWN` / `SIDEWAYS`)
- **Status**: `ACCEPTED` (human approval, 2026-12-15)
- Five trading sessions. UP above +tau, DOWN below -tau, SIDEWAYS inclusive. Candidate tau 0.015. Verify solely on completed within-train outcomes. No verification on smoke data.

---

### DEC-004 - Local LLM and cost controls
- **Status**: `ACCEPTED` (human approval, 2026-12-15)
- Ollama 0.30.11, qwen2.5:3b Q4_K_M, manifest SHA-256 357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b. Exact knowledge cutoff unknown. No post-cutoff claims. See [publisher](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct).
- Local/Colab, temperature 0.0, SHA-256 disk cache .cache/llm/. Estimate before bulk calls. Paid runs disabled. Separate approval required for any expenditure and mandatory pause above 50,000 VND per batch. BM02 caps remain unchanged.

---

### DEC-005 — Baseline Methods (*Phương pháp đối chứng*) & Ablation Matrix
- **Date**: 2026-12-14 (Phase 00)
- **Status**: `PROPOSED (REQUIRES HUMAN APPROVAL)`
- **Context**: `BM02.docx` Section 5 mandates comparing against baseline methods (*một số phương pháp đối chứng*) and conducting component-level ablation (*phân tích loại bỏ từng tác tử ở mức phù hợp*) using `Accuracy`, `F1-score`, `Return`, and `Sharpe Ratio`.
- **Proposed Minimal & Fair Matrix (No Scope Creep)**:
  - **Baselines**:
    1. Passive Market / Universe Benchmarks: `VNINDEX` & Equal-Weight Buy-and-Hold (`Return`, `Sharpe Ratio`).
    2. Rule-Based Technical Baseline (e.g., MA/RSI/MACD trend rules calibrated on `train`).
    3. Supervised Quantitative ML Baseline (e.g., Logistic Regression / XGBoost on the exact point-in-time quantitative + sentiment features, trained on `2020–2024`, tuned on `2025`).
    4. Single-Agent Monolithic LLM Baseline (same multimodal context fed to a single LLM prompt without multi-agent decomposition).
  - **Ablations**:
    1. Full System minus Technical Agent
    2. Full System minus Fundamental Agent
    3. Full System minus News & Disclosure Agent
    4. Full System minus Market Regime Detection
    5. Full System minus Event Study Context
    6. Full System minus Risk Management Layer
- **Action Required Before Phase 06**: Human PI confirmation of the exact baseline and ablation roster prior to running evaluation.

---

### DEC-006 — Python Environment & `vnstock>=5.0.0` Package Index Resolution
- **Date**: 2026-12-14 (Phase 00)
- **Status**: `ACCEPTED`
- **Context**: Standard PyPI does not host `vnstock>=5.0.0` (which is distributed via `https://vnstocks.com/api/packages`, as seen in `notebooks/00_setup.ipynb`), causing plain `pip install -r requirements.txt` to fail in a fresh virtual environment unless the extra index URL is configured.
- **Decision**:
  1. Configure `.venv` on Python 3.13 (`C:\Windows\py.exe -3.13 -m venv .venv`) as the canonical local interpreter.
  2. Add `--extra-index-url https://vnstocks.com/api/packages` directly to `requirements.txt` and document it in `README.md` so `pip install -r requirements.txt` succeeds deterministically across local Windows and Google Colab environments.

---

### DEC-007 — Quarantine of Uncommitted Exploratory Notebooks & Sample Processed Parquets
- **Date**: 2026-12-14 (Phase 00)
- **Status**: `ACCEPTED`
- **Context**: Workspace audit found untracked root notebooks (`mainNCKH.ipynb`, `NCKH (1).ipynb`) and tiny parquet files (`0.6 KB – 8.3 KB`) in `data/processed/`.
- **Decision**:
  1. Do not delete user-created root notebooks (`mainNCKH.ipynb`, `NCKH (1).ipynb`), avoiding destructive actions; leave them untouched as exploratory scratch references while keeping production code strictly in `src/` and official notebooks in `notebooks/`.
  2. Treat current `data/processed/*.parquet` files solely as preliminary smoke-test artifacts—NOT validated `[01/2020 – 09/2026]` research datasets—until Phase 02 regenerates them with full provenance manifests.

## Repository layout - 2026-12-14
Keep vn_banking_agents/ isolated because the two histories have independent src and config trees. See PROJECT_LAYOUT.md. No research parameters adopted.

## HOSE metadata (PROPOSED for research use)
Keep postedDate as a candidate only until timezone, disclosure evidence, revisions and historical listing eligibility are checked. DEC-001 was provisional at pilot time and was accepted on 2026-12-15. No changes to locked test or production dataset.

### DEC-008 - Phase 01 data source hierarchy
- **Date**: 2026-12-15 (explicit human approval)
- **Status**: `ACCEPTED`
- See [source priority](docs/01_universe_and_data_schema.md#source-priority-dec-008). HOSE for official notices, calendar and listings, issuer IR for filings, vnstock (`5.1.0` KBS then VCI) for daily bars, vnstock statement/event checks reconciled against HOSE disclosures, CafeF and Vietstock for news.
- Approved for `train` (`2020-01-01..2024-12-31`) and `validation` (`2025-01-01..2025-12-31`) collection and promotion into `data/processed/{train,validation}/`. Held-out `test` (`2026-01-01..2026-09-30`) remains strictly locked under `DEC-009`.

### DEC-009 - Restricted Phase 02 Test acquisition
- Status PROPOSED (REQUIRES HUMAN APPROVAL), 2026-12-15.
- Permit only ingestion, quality checks and sealed chronological manifest creation for the configured held-out period. No modeling or tuning. DEC-008 source confirmation is separate. Until approved, keep Test locked and avoid unbounded provider calls.

### DEC-010 - Phase 05 integration defaults
- PROPOSED for review, 2026-12-15. One-sided regime filter, normalized regime multipliers, category CAR context, weighted voting and risk thresholds in configs/research.yaml phase05 are engineering defaults only. No empirical tuning, execution changes or Phase 06 approval. Confirm the thresholds and interface after upstream data and specialist reports are available.


### DEC-011 — Phase 04 Multi-Agent Architecture & Controlled Synthesis Prototype
- **Date**: 2026-12-21 (Phase 04, approved via end-to-end December plan)
- **Status**: `ACCEPTED`
- **Context**: `BM02.docx` Section 5 & 9 require a Multi-Agent LLM prototype referencing *TradingAgents* (Technical, Fundamental, News/Disclosure specialists + controlled synthesis) for the `12/2026` (50%) milestone while staying within `DEC-004` (`0 VND` local Ollama `qwen2.5:3b`) and preserving `test` (`2026`) lock (`DEC-009`).
- **Decision**:
  1. Adopt a **1-round structured synthesis architecture**: 3 independent specialist LLM agents (`technical_analyst`, `fundamental_analyst`, `news_disclosure_analyst`) $\rightarrow$ 1 `coordinator_judge` producing `{trend_class, confidence, rationale, cited_evidence_ids, dissent_summary}`.
  2. Enforce hard **verbatim `citation grounding`** against each `as_of` payload's `allowed_evidence_ids` whitelist; any `malformed_json`, `invalid_schema`, or `ungrounded_citation` is logged for Phase 07 limitation analysis and safely downgraded to `SIDEWAYS` (`confidence = 0.0`).
  3. Export specialist reports directly into Phase 05's `data/processed/validation/votes.parquet` contract (`calendar.parquet`, `risk.parquet`) so Phase 05 executes without schema translation.
  4. Lock `tau = 0.015` (`tau_verified: true` in `configs/research.yaml`) after verifying balanced `train` (`2020–2024`) outcomes (`UP: 3,159 / SIDEWAYS: 2,799 / DOWN: 2,522`).


### DEC-012 — Pre-Phase 06 Dataset Release `v2.0.0-pre-phase06-verified` & Remediation Controls
- **Date**: 2026-12-21 (Pre-Phase 06 Data Quality & Leakage Audit)
- **Status**: `ACCEPTED`
- **Context**: Independent audit at `0f9575e` exposed 64 BCTC period/scope/audit mismatches across `train` (`54`) and `validation` (`10`), 16 midnight `00:00:00` HOSE disclosures, 145 covered-warrant notices inside equity news, missing `2024-09`/`2025-11` news months, and unverified `adjustment_basis="unverified_raw"`.
- **Decision**:
  1. Enforce strict HOSE category-203 BCTC matching by fiscal period, year, consolidation scope, audit status, and plausible statutory lag (`>=10d` quarterly, `>=45d` annual audited) in `src/data/fundamentals.py`, falling back to conservative `lag45`/`lag90` whenever unverifiable.
  2. Quarantine all date-only `00:00:00+07:00` HOSE disclosures (`16`) into `rejected_disclosures.parquet` and all covered-warrant derivative rows (`145`) into `rejected_news.parquet` (zero silent deletion).
  3. Update verified OHLCV `adjustment_basis` metadata to `total_return_back_adjusted_verified_kbs_vci_yf` after 3-source empirical proof (`13/13` cash dividend ex-dates match Yahoo total-return at `2.46 bps` median; `99.59%`/`99.71%` DEC-003 agreement vs VCI) while keeping `DEC-003` and all numerical prices untouched.
  4. Freeze `train` (`2020–2024`) and `validation` (`2025`) as `dataset_release_v2.json` with SHA-256 checksums; keep `test` (`2026`) strictly locked (`DEC-009`) until PI sign-off on `DEC-005`, `DEC-009`, and `DEC-010`.

### DEC-013 — Selective software integration, 2026-12-24

- Phase 04 transport update uses Ollama NDJSON and requires a terminal completion record before caching. Preserve existing generation parameters and cache keys. No experimental settings changed.

- **Status** — Implemented under the user's merge request. Research approvals are unchanged.
- Adapted the extraction, audit and scoring patterns from [546e462](https://github.com/NamDucDoan121106/vn-banking-llm-agents/tree/546e462ca6e9521d52c22e2b5153373ab851ee3c) into the root package. The isolated snapshot at `01ac50a` stays intact. A direct merge would split imports between independent package roots.
- Keep one evidence item per prompt and use independent requests for parallelism. Retain the current signal schema, content-addressed cache keys and role-level failure statuses. Evaluate only mature DEC-003 labels. The paired comparison utility defines no models, trading assumptions or ablation roster.
- DEC-005, DEC-009 and DEC-010 remain pending. The [integration guide](docs/04_selective_integration.md) records the upstream paths and exclusions.

### Repository sync — 2026-12-29

- Merged [upstream main at a13aa03](https://github.com/NamDucDoan121106/vn-banking-llm-agents/tree/a13aa03138a7ab2c9fd2687506e6a8a77a4ef9d5) into the isolated reference tree under the existing repository layout decision. This supersedes the snapshot revision recorded in DEC-013.
- Retained the local Stage 3 path and ignore rules. The upstream history includes data and reports. The working tree excludes those files. Web, notification, simulation and experimental modules remain separate from the BM02 runtime. No change to model selection, evaluation settings or the held-out lock.

### DEC-014 — Unified application, 2026-12-29

- Implemented at the researcher's request. Supersedes the repository layout and snapshot isolation decisions. One Python package, one test tree and one web entry point use the default research configuration. Keep Phase 04 trend labels distinct from the experimental council schemas.
- The validation dashboard reads the verified local release. No upstream test-period tables, learned state or external sync are needed. Offline simulation is distinct from the stored validation replay.
- The three imported sentiment lexicons mention “nâng hạng”. The leakage scanner reports PARTIAL pending review. No official test run or new benchmark approval is implied.
