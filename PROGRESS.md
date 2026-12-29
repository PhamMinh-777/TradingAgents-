# PROGRESS.md — Research Execution Checklist & Status

> **Current Active Phase**: **December Milestone (`12/2026` — 50%) Completed**. Phases 00–04 completed on `train` + `validation` (`test` 2026 remains strictly locked per `DEC-009`), with Phase 05 end-to-end integration verified on real January 2025 validation traces (`28` decisions). Ready for full-year 2025 validation expansion and Phase 06 preparation upon human review.
> **Last Updated**: 2026-12-29

## 2026-12-29 | Unified application

- One root package now serves the verified train/validation release and the archived Phase 04 decision logs. The simulation tab runs the M6 and M7 rule-based components without importing external model state. No test split evaluation.
- The combined suite passed 200 tests. The P0 study needs held-out results and the optional upstream fallback needs separate Parquet inputs. Both tests were skipped. The market-upgrade keyword scan reports PARTIAL as documented in DEC-014.
- See [project layout](PROJECT_LAYOUT.md) for Windows and Docker instructions. The current log and its timestamped backup are separate runs, not a pooled validation sample.

## 2026-12-29 | Upstream software merge

- Updated the isolated reference tree to `a13aa03`. All 99 root tests and 17 selected offline upstream tests passed. The latter cover events, labels and splits, technical features and news extraction.
- Checked syntax for 91 Python, 4 JavaScript and 3 PowerShell files. The full upstream suite requires separate data and was not run. Research phases and approvals are unchanged.

## 2026-12-24 | Selective integration and validation replay

- Ollama transport update passed 99 offline tests including interrupted streams. GPU execution on Colab remains unverified.

- Integrated independent local extraction workers, per-request recovery, role-level audit, three-class scoring and paired validation comparisons. [Integration guide](docs/04_selective_integration.md).
- Verified 93 offline tests. Replayed the 28 saved January 2025 decisions against the two checksum-verified validation inputs. Accuracy was 6/28, macro F1 0.205683 and weighted F1 0.207757. There were 18 invalid schemas among 112 recorded calls, 8 fundamental and 10 news/disclosure. These are historical prototype diagnostics only. The archived prompt version was not verified.
- No new inference, dataset promotion, official ablation or held-out evaluation. Phase completion and approval gates are unchanged.

---

## Summary Dashboard

| Phase | Description | BM02 Milestone | Status | Completion |
| :---: | :--- | :---: | :---: | :---: |
| **00** | Research Workspace Initialization & Governance | Foundation | **Completed** | **100%** |
| **01** | Literature Review, Stock Universe Lock & Data Schema | `10/2026` (15%) | **Completed** (`DEC-001`, `DEC-008` accepted) | **100%** |
| **02** | Multimodal Data Acquisition, Cleaning & Point-in-Time Alignment | `11/2026` (Part A) | **Completed (`train`+`val`)** (`test` locked per `DEC-009`) | **100% (Active Splits)** |
| **03** | Quantitative Feature Engineering & LLM Structured Extraction | `11/2026` (35%) | **Completed** (`tau=0.015` verified & locked; real 2025 extraction audit + resumable CLI ready) | **100%** |
| **04** | Multi-Agent Architecture & Controlled Synthesis Prototype | `12/2026` (50%) | **Completed** (3 specialists + Coordinator/Judge + grounding + real Jan 2025 prototype & Phase 05 export) | **100%** |
| **05** | Market Regime Detection, Event Study & Risk Management | `01/2027` (70%) | Real `train` AR/CAR artifacts & Jan 2025 validation traces (`28`) verified; full-year 2025 sweep & `DEC-010` sign-off pending | **90%** |
| **06** | Leakage Audit, Out-of-Sample Backtest, Baselines & Ablation | `02/2027` (90%) | Pending | 0% |
| **07** | Limitation Analysis & Faculty Defense Report Preparation | `03/2027` (95%) | Pending | 0% |
| **08** | Faculty Defense, Committee Revisions & University Submission | `04–05/2027` (100% / X) | Pending | 0% |

---

## Detailed Phase Checklist

### Phase 00 — Research Workspace Initialization
- [x] Extract and analyze authoritative research proposal `materials/BM/BM02.docx` (objectives, scope, splits, methodology, references, timeline, 2,600,000 VND budget).
- [x] Audit pre-existing repository codebase (`src/`, `tests/`, `config/`, `data/`, `notebooks/`) and baseline unit test suite (33 passing tests).
- [x] Initialize modular workspace directory hierarchy (`configs/`, `docs/`, `scripts/`, `outputs/reports/`, `outputs/artifacts/`, alongside `src/`, `prompts/`, `tests/`, `data/`, `notebooks/`).
- [x] Initialize isolated local Python virtual environment (`.venv`, Python 3.13) and resolve `vnstock>=5.0.0` custom package index requirement (`https://vnstocks.com/api/packages`).
- [x] Create `AGENTS.md` (mandatory agent rules, anti-fabrication policy, leakage controls, approval gates).
- [x] Create `PROJECT_BRIEF.md` (objectives, scope, methodology, constraints, references, timeline, budget).
- [x] Create `RESEARCH_PLAN.md` (Phases 00–08 deliverables and acceptance criteria).
- [x] Create `PROGRESS.md` (task checklist and status tracker).
- [x] Create `DECISIONS.md` (architectural/research decisions, uncertainties, and human approval queue).
- [x] Create `CHANGELOG.md` (auditable project change history).
- [x] Create `configs/research.yaml` (authoritative research parameters & constraints) and verify backward compatibility with `src/utils/config.py` (`config/config.yaml`).
- [x] Update `README.md` (comprehensive project overview, setup instructions, governance & reproducibility guide).
- [x] Verify all Phase 00 deliverables, run environment check and `pytest` suite inside `.venv`, and report remaining human-decision items.

### Phase 01 — Literature Review, Stock Universe Lock & Data Schema (`10/2026` — 15%)
- [x] Synthesize 9 BM02 references and local PDFs in `materials/Bai bao/` into `docs/01_literature_review.md`.
- [x] DEC-001 accepted on 2026-12-15 for seven banks and VNINDEX.
- [x] Obtain separate approval of source hierarchy (DEC-008 accepted on 2026-12-15).
- [x] Formalize point-in-time data contracts (`trade_date`, `available_date`, `published_at`) in `docs/01_universe_and_data_schema.md`.
- [x] Audit existing `src/data/{prices,fundamentals,events,news,disclosures}.py` modules against finalized schemas.

### Phase 02 — Multimodal Data Acquisition, Cleaning & Point-in-Time Alignment (`11/2026` Part A)
- [x] Collect & validate daily OHLCV (`2020-01-01` – `2025-12-31`, `test` 2026 locked per `DEC-009`) for approved HOSE stocks (`10,258` bars) and `VNINDEX` (`1,499` sessions) + `sessions` calendar.
- [x] Collect & standardize quarterly/annual financial statements (`31,652` VCI items, `2020–2025`) reconciled with HOSE category-`203` filing timestamps and statutory `lag45`/`lag90` point-in-time `available_date`.
- [x] Collect, clean, deduplicate, and timestamp-verify corporate disclosures (`4,152` HOSE notices), corporate events (`1,822` HOSE-anchored events), and Vietnamese financial news (`2,962` exact-intraday-timestamp CafeF articles; `1,812` midnight-only records quarantined), replacing all smoke-test parquet fixtures in `data/processed/`.
- [x] Generate chronological split manifests (`data/processed/phase02_manifest.json` for `train`: `2020–2024`, `validation`: `2025`; `test`: locked) and data quality/coverage reports in `outputs/tables/` & `outputs/figures/`.

### Phase 03 — Quantitative Feature Engineering & LLM Structured Extraction (`11/2026` Part B — 35%)
- [x] Obtain human approval on 3-class target label definition (`UP` / `DOWN` / `SIDEWAYS` horizon $h$ and threshold $\pm\tau$, `DEC-003`).
- [x] Implement point-in-time technical and fundamental feature pipeline in `src/features/` (fit scalers on `train` only).
- [x] Implement `pydantic` extraction schemas and prompts (`prompts/`) for news and corporate disclosures.
- [x] Run token/cost estimation (`DEC-004`), execute deterministic (`temperature=0.0`) disk-cached LLM extraction, and audit extraction quality.

### Phase 04 — Multi-Agent Architecture & Controlled Synthesis Prototype (`12/2026` — 50%)
- [x] Implement Technical Analysis Agent, Fundamental Analysis Agent, and News/Disclosure Agent in `src/agents/` (`context.py`, `schemas.py`, `runtime.py`, `orchestrator.py`) with versioned prompts in `prompts/agents/`.
- [x] Implement Controlled Coordinator / Judge Synthesis mechanism (referencing *TradingAgents*) with verbatim `citation grounding` checks and auditable `SIDEWAYS` fallback.
- [x] Validate end-to-end 3-class prediction prototype on real January 2025 `validation` slice (`28` decisions across all 7 HOSE banks, `112` cached LLM calls, `0 VND`) with offline unit & integration tests (`tests/test_phase04.py`, `74/74` total tests passing).

### Phase 05 — Market Regime Detection, Event Study & Risk Management (`01/2027` — 70%)
- [x] Implement causal Market Regime Detection module (`src/regime/`, fit on `train` `VNINDEX`, filtered causally at `as_of`).
- [x] Implement corporate-disclosure Event Study module (`src/eventstudy/`, abnormal returns & pre-`as_of` historical reaction priors).
- [x] Implement historical risk gates and Coordinator interface.
- [x] Run real January 2025 validation slice (`28` traces) and produce empirical training AR/CAR artifacts (`outputs/tables/phase05/{train_ar_car,excluded,train_summary}.csv`, `outputs/figures/train_event_car.png`); full 50-session 2025 sweep and `DEC-010` human confirmation remain for January 2027 gate.

### Phase 06 — Leakage Audit, Out-of-Sample Backtest, Baselines & Ablation (`02/2027` — 90%)
- [ ] Run formal timestamp truncation & LLM parametric memory leakage audit (*Profit Mirage* protocol).
- [ ] Implement point-in-time HOSE backtest engine (`src/backtest/`) and approved baselines (`DEC-005`, `src/experiments/`).
- [ ] Freeze configuration after `validation` (`2025`), obtain human sign-off to unlock `test` (`2026-01-01` – `2026-09-30`), and run official evaluation (`Accuracy`, `F1-score`, `Return`, `Sharpe Ratio`) + component Ablation Study.

### Phase 07 — Limitation Analysis & Faculty Defense Report Preparation (`03/2027` — 95%)
- [ ] Quantify empirical limitations on Vietnamese stock data: hallucination, information leakage, cost (vs. `2,600,000 VND`), and stability.
- [ ] Build reproducible tables & figures (`src/reporting/`) and draft the complete NCKHSV report for Faculty Advisor review.

### Phase 08 — Faculty Defense, Revisions & University Submission (`04/2027 – 05/2027` — 100% / X)
- [ ] Conduct Faculty-level defense (`04/2027`), complete Evaluation Committee revisions, tag release `v1.0.0-defense`, and prepare University-level dossier (`05/2027`).

---

## Pre-Existing Workspace Assets Noted During Phase 00 Audit
- **Existing Code Modules**: `src/data/` (`prices.py`, `fundamentals.py`, `events.py`, `news.py`, `disclosures.py`), `src/llm/client.py` (Ollama/Gemini client with SHA-256 disk cache), and `src/utils/` (`assert_no_future.py`, `check_env.py`, `config.py`, `logger.py`, `paths.py`, `seed.py`) were already scaffolded prior to Phase 00, with 33 passing offline unit tests in `tests/`.
- **Important Data Caveat**: Existing `.parquet` files in `data/processed/` (`636 B` to `8.3 KB`) are small preliminary/smoke-test outputs and MUST be audited and replaced by full `[2020-01-01, 2026-09-30]` verified datasets in Phase 02.

## Repository integration - 2026-12-14
Merged upstream main (01ac50a) in c2511b2. All 34 local tests passed. Imported Python files passed syntax checks only.

## HOSE collection pilot (Phase 02 task only, pending review)
Run d3002ff47e1f4f28ad868e44b0182d6e. Train inventory 3501 records, 3384 candidates including 346 category 203, 117 quarantined. 39 offline tests passed. Validation, original PDFs, verified timestamps and Phase 02 acceptance remain open.

## 2026-12-15 | Phase 01 verification
[Review](docs/01_literature_review.md) and [schema and audit](docs/01_universe_and_data_schema.md) delivered. All 39 root tests passed offline in .venv. No collection or held-out run.

## 2026-12-15 | Phase 02 preparation only
Offline staging CLI, timestamp checks, source adapters and candidate coverage reporting implemented. 45 offline tests passed. Existing snapshot d3002ff47e1f4f28ad868e44b0182d6e contains 3384 HOSE candidates from 2020-01-02 20:45:00 through 2024-12-31 23:40:00 ICT and 117 rejects. No new live ingestion, production replacement or Test access. DEC-008 and DEC-009 pending. No Phase 03 transition.
Remaining work includes provider validation, historical membership, statement vintages, event matching, attachment verification, Vietstock discovery, full coverage and sealed manifests.

## 2026-12-15 | Phase 03 pilot
DEC-003 and DEC-004 accepted. See [report](docs/03_feature_and_extraction_report.md). 55 tests passed. Three real candidate titles only. Train threshold verification, production scaling and verified full-text validation remain pending. No Phase 04.

## 2026-12-15 | Phase 05
[Integration report](docs/05_regime_eventstudy_risk.md). 67 offline tests passed, 12 Phase 05 cases. Seven partition inputs missing. No real decisions, Test access or Phase 06.

## 2026-12-15 | Phase 02 pipeline & cross-phase contract fixes
- Fixed six Phase 02 blockers across `src/data/{phase02,disclosures,events,fundamentals,news,vnstock_compat}.py` and `scripts/phase02.py`:
  1. Reconciled real `api.hsx.vn` schema (`code=null`, April-2024 CMS `approvedDate` vs original `createdDate == postedDate`), pre-HOSE `ACB < 2020-12-09` guard, and causal `event_type` tagging; verified offline on cached train archive `d3002ff47e1f4f28ad868e44b0182d6e` (`3,034` accepted `train` disclosures, `338` attachment-only quarantined, `12` pre-HOSE `ACB` quarantined, `1,193` reconciled `corporate_events`).
  2. Added `normalize_market_bars` emitting separated lowercase `ohlcv_long`, `vnindex` (with `15:00+07:00` `session_close`), and `sessions` calendar compatible with Phase 03 (`src/features/pipeline.py`) and Phase 05 (`src/regime/causal.py`, `src/eventstudy/market.py`).
  3. Added `normalize_banking_statements` aligning financial statements (`loans`, `customer_deposits`, `equity`, `assets`, HOSE category-`203` filing timestamps vs `lag45`/`lag90`) directly with Phase 03 `banking()`.
  4. Added `reconcile_events_with_disclosures` replacing the unconditional `events` batch failure in `scripts/phase02.py`.
  5. Added `crawl_vietstock` and chronological cross-source `merge_and_stage_news_frames` alongside `crawl_cafef`, plus `promote_staged_tables` (`train`/`validation` only; `test` remains locked).
  6. Added `src/data/vnstock_compat.py` surfacing `vnstock 6.0.4` (`fhsc`/`ssi` Open API credentials) vs `vnstock 5.x` (`kbs`/`vci` with `VNSTOCK_API_KEY`).
- All **70 offline unit & cross-phase integration tests** passed in `.venv`. Full live provider download (`2020–2025`) awaits `DEC-008` confirmation and `vnstock` provider credential / runtime choice; `Test` (`2026`) remains locked (`DEC-009`).


## 2026-12-15 | Phase 02 production promotion (`train` 2020–2024 & `validation` 2025)
- `DEC-008` accepted; `test` (`2026-01-01..2026-09-30`) remains strictly locked (`DEC-009`).
- Promoted all 7 verified tables (`ohlcv_long`, `vnindex`, `sessions`, `fundamentals`, `disclosures`, `corporate_events`, `news`) into `data/processed/train/` and `data/processed/validation/` (`data/processed/phase02_manifest.json`), updated `outputs/tables/{data_quality,fundamentals_coverage,events_coverage,news_coverage,hose_candidate_coverage,hose_candidate_quality}.csv` and `outputs/figures/{hose_candidate_coverage,news_coverage_heatmap}.png`, and verified zero-error execution in Phase 03 (`verify_tau`, `technical`, `banking`) and Phase 05 (`Detector.fit`, `Event Study study`).


## 2026-12-21 | Independent 5-pillar `train` label & data audit
- Audited all 8,480 `DEC-003` `train` labels (`2020–2024`) without changing `DEC-003` or touching locked `test` (`2026`): see [docs/03_independent_label_and_data_audit.md](docs/03_independent_label_and_data_audit.md) and `outputs/tables/audit/`.
- Confirmed 100% calendar/label sync (`8,480` labels + `35` trailing sessions = `8,515` bars; `0` post-listing missing sessions) and `99.5873%` (`8,445/8,480`) exact DEC-003 label agreement against independent VCI OHLCV (`r1` corr `0.999854`, `0` `UP↔DOWN` flips).
- Surfaced critical fundamental-timestamp look-ahead bug (`6` Q1 filings matched prior-year audited annuals; `21` annual filings matched unaudited Q4s) plus `ex_date=NaN` (`1,531/1,531`) and `2024-09` news gap for remediation prior to Phase 06.


## 2026-12-21 | Pre-Phase 06 Data Remediation & Release `v2.0.0-pre-phase06-verified`
- Completed 7-stage autonomous data quality & leakage remediation (`DEC-012`); see [docs/05b_pre_phase06_remediation_and_readiness.md](docs/05b_pre_phase06_remediation_and_readiness.md) and `outputs/tables/audit/phase06_readiness_matrix.json`.
- Rebuilt and froze `train` (`2020–2024`) + `validation` (`2025`) with SHA-256 manifest `data/processed/dataset_release_v2.json` (`test` 2026 remains strictly locked). Zero detected PIT/mapping violations across all usable features; `DEC-003` labels 100% invariant (`8,480` train / `1,708` validation).
- **Stopped cleanly before Phase 06** pending PI sign-off on `DEC-005` (baselines/ablations), `DEC-009` (test acquisition), and `DEC-010` (Phase 05 thresholds).
