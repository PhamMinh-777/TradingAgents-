# CHANGELOG.md — Project Change History

All notable governance, configuration, data pipeline, and codebase changes to this research project are documented in this file. Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

---

## 2026-12-29 | Unified research application

- Moved the upstream implementation, extension, prompts and tests into the root tree. Added a read-only data adapter and Phase 04 replay tab, shared configuration, a Windows launcher and Docker Compose.
- Preserved the original Phase 04 workflow and kept the experimental M6 and M7 snapshots separate from scored predictions.

## 2026-12-29 | Upstream software merge

- Synced `vn_banking_agents/` from `01ac50a` to `a13aa03`, including upstream script removals and the new web and extension sources. Retained the local Stage 3 directory name and excluded datasets and generated reports.
- Kept the root code, configurations, prompts, notebooks and pytest discovery unchanged. See [project layout](PROJECT_LAYOUT.md).

## 2026-12-24 | Ollama timeout recovery

- Stream Phase 04 responses with a 600-second idle read timeout and preserve completed cache entries. The Colab package now defaults to a single-role prompt check.

## 2026-12-24 | Selective integration from vn-banking-llm-agents 546e462

- Added bounded local extraction, resumable response checkpoints and transport retries with isolated evidence per article.
- Added validation Accuracy, macro/weighted/per-class F1, confusion matrix, per-role failure counts, uncached resource accounting and a checksum-verified offline replay CLI.
- Added matched-sample comparison, contextual issuance recognition and regression tests. Preserved existing prompt, cache identity, target definition and validation-only execution.
- Documented provenance and limitations in [the integration guide](docs/04_selective_integration.md).

## 2026-12-15 | Phase 01
- Accepted DEC-001 and synchronized the brief and research configuration. Source approval tracked separately in DEC-008.
- Added the nine-paper review, point-in-time contracts and offline vnstock 6.0.4 compatibility audit for five root modules.
- Verified 39 offline tests. No production data, ingestion code or held-out evaluation changed.


## [0.1.0] — 2026-12-14 — Phase 00: Research Workspace Initialization

### Added
- **`AGENTS.md`**: Mandatory instructions and scientific governance rules for AI agents (strict `BM02.docx` scope boundary, zero-fabrication policy, point-in-time & LLM cutoff leakage prevention, `2,600,000 VND` budget discipline, human approval gates).
- **`PROJECT_BRIEF.md`**: Authoritative summary of research rationale, objectives, 5–10 HOSE stock scope, `[01/2020 – 09/2026]` data window and chronological splits, multi-agent + regime + event-study methodology, 9 core references, `10/2026 – 05/2027` schedule, and budget.
- **`RESEARCH_PLAN.md`**: Detailed implementation roadmap across Phases 00–08 with deliverables, BM02 milestone mapping, and acceptance criteria.
- **`PROGRESS.md`**: Phase-by-phase task checklist and execution tracker, including audit notes on pre-existing repository assets.
- **`DECISIONS.md`**: Architectural decision log (`DEC-001` through `DEC-007`) capturing design rationale and explicit decisions awaiting human PI/Advisor sign-off.
- **`CHANGELOG.md`**: Structured project change history.
- **`configs/research.yaml`**: Comprehensive research configuration encoding all `BM02.docx` parameters, splits, leakage guards, target/horizon candidates, agent roles, evaluation metrics, and budget constraints.
- **Directory Structure & Environment**:
  - Initialized `configs/`, `docs/`, `scripts/`, `outputs/reports/`, and `outputs/artifacts/` alongside existing `src/`, `prompts/`, `tests/`, `data/`, `outputs/`, and `notebooks/`.
  - Created and verified isolated local Python 3.13 virtual environment (`.venv`).

### Changed
- **`requirements.txt`**: Added `--extra-index-url https://vnstocks.com/api/packages` header so `vnstock>=5.0.0` installs cleanly in fresh local `.venv` and CI/Colab environments (`DEC-006`).
- **`src/utils/paths.py` & `src/utils/config.py`**: Added non-breaking `RESEARCH_CONFIG_PATH` (`configs/research.yaml`) and `load_research_config()` helper while preserving full backward compatibility with `CONFIG_PATH` (`config/config.yaml`).
- **`tests/test_utils.py`**: Added unit test verifying `configs/research.yaml` schema loading and strict chronological split integrity (`train < validation < test` covering `2020-01-01` to `2026-09-30`).
- **`README.md`**: Expanded project documentation with `BM02.docx` alignment, repository layout, reproducible `.venv` and Colab setup instructions, governance documents index, and invariant leakage-prevention rules.

---

## [0.0.1] — Pre-Phase 00 Baseline (`2026-10-22` – `2026-11-01`)

### Context (Existing Git Commits `a5d7998`..`08aad7c`)
- Initial repository scaffold (`vn-llm-agents`) with `config/config.yaml`, `src/data/` (prices, fundamentals, events, news, disclosures), `src/llm/client.py` (Ollama/Gemini disk-cached client), `src/utils/` (`assert_no_future`, `check_env`, `config`, `logger`, `paths`, `seed`), `notebooks/00_setup.ipynb`, and 33 offline unit tests in `tests/`.

## 2026-12-14
- Merged vn-banking-llm-agents main in c2511b2, renamed five verification folders and isolated pytest discovery. Data and generated outputs excluded from the working tree import.

## HOSE train inventory
Added public disclosure collector, SHA-256 page inventory, quarantine, coverage audit, offline tests and docs/HOSE.md. Existing processed tables unchanged.

## 2026-12-15 | Phase 02 staging (incomplete)
- Removed the sample-news writer, invented event dates and copied adjusted prices. Added exact-time guard, quarterly Q4 correction, vnstock long mapping, CafeF paging, MinHash and HOSE detail checks.
- Added scripts/phase02.py and scripts/phase02_coverage.py. The former stages candidates only. Events require reconciliation. No bulk collection or processed-data replacement.
- Produced outputs/tables/hose_candidate_quality.csv, hose_candidate_coverage.csv, hose_quarantine.csv and outputs/figures/hose_candidate_coverage.png from the earlier train inventory.

## 2026-12-15 | Phase 03
- Recorded DEC-003/004. Added causal features, session labels, train-only scaler, strict extraction schema, Vietnamese prompt v1 and cached local CLI.
- Audited three HOSE titles with one event classification error. Zero paid calls. Exact model cutoff remains unknown.

## 2026-12-15 | Phase 05
Added causal training quantiles, market-model event windows, mature priors, historical risk gates, Coordinator adapter, validation preflight and offline tests. Real validation blocked by missing partitions.


## 2026-12-15 | Phase 02 Bug Fixes & Cross-Phase Contract Alignment
- Fixed HOSE JSON reconciliation in `src/data/disclosures.py` (`code=null` & CMS `approvedDate` migration handling, `ACB` pre-`2020-12-09` guard, `event_type` mapping, offline snapshot staging `stage_from_hose_raw`).
- Added `normalize_market_bars` and `promote_staged_tables` in `src/data/phase02.py` generating separated `ohlcv_long`, `vnindex`, and `sessions` tables compatible with Phase 03 and Phase 05 while keeping `test` locked.
- Added `normalize_banking_statements` (`src/data/fundamentals.py`), `reconcile_events_with_disclosures` (`src/data/events.py`), `crawl_vietstock` + `merge_and_stage_news_frames` (`src/data/news.py`), `src/data/vnstock_compat.py`, and updated `scripts/phase02.py`.
- Expanded `tests/test_phase02.py` with end-to-end Phase 02 -> Phase 03 & Phase 05 contract tests (`70/70` tests passing).


## 2026-12-15 | Phase 02 Live Production Ingestion & Promotion (`train` 2020–2024 & `validation` 2025)
- Recorded human approval of `DEC-008` in `DECISIONS.md` (`test` 2026 remains locked under `DEC-009`).
- Collected live 2020–2025 HOSE disclosure inventory (`013dc360c42a4825b6a21de2aaa5fec6`: `4,164` candidates, `114` quarantined) and reconciled `4,152` verified notices (`3,372` `train` + `780` `validation`) and `1,822` HOSE-anchored `corporate_events` (`1,531` `train` + `291` `validation`).
- Added `fetch_vci_financials` in `src/data/fundamentals.py` (with exact VCI banking metric mapping `bsa53/bsb103/bsb113/bsa78`) and ingested `31,652` quarterly & annual statement items across `2020–2025` (`25,912` `train` + `5,740` `validation`), reconciling `available_date` with HOSE category-`203` timestamps.
- Staged and promoted `10,258` equity OHLCV bars (`8,515` `train` + `1,743` `validation`, `ACB` pre-`2020-12-09` excluded), `1,499` KBS+VCI reconciled `VNINDEX` & `sessions` rows (`1,250` `train` + `249` `validation`), and `2,962` exact-intraday-timestamp MinHash-deduplicated CafeF news articles (`2,851` `train` + `111` `validation`) into `data/processed/{train,validation}/` with SHA-256 manifest `data/processed/phase02_manifest.json`.
- Verified downstream real-data compatibility on `Phase 03` (`UP: 3,159`, `SIDEWAYS: 2,799`, `DOWN: 2,522` on `train`; `386` banking ratio rows) and `Phase 05` (`Detector.fit` on real `VNINDEX`; `33,429` `AR/CAR` observations across `3,039` mature `train` HOSE disclosures).


## 2026-12-21 | December Milestone (`12/2026` — 50%): Phase 03 Completion, Phase 04 Multi-Agent & Real 2025 Integration
- **Test Isolation & Real Coverage Tables**: Fixed `tests/test_prices.py` to patch `PROCESSED_DATA_DIR`/`TABLES_DIR` to `tmp_path` so `pytest` never overwrites `outputs/tables/data_quality.csv`; regenerated real 2020–2025 `outputs/tables/data_quality.csv` (`8/8 PASSED`) and `outputs/tables/news_coverage.csv` (`3,079` ticker-article links across 70 months).
- **Phase 03 Finalization**: Verified `tau = 0.015` on `train` (`UP: 3,159`, `SIDEWAYS: 2,799`, `DOWN: 2,522`), set `tau_verified: true` in `configs/research.yaml`, serialized train-only scaler to `outputs/artifacts/phase03_train_scaler.json`, upgraded `scripts/extract_phase03.py` (`--limit 0`, `--output`, `--quiet`, ticker metadata), and executed local cached extraction on `40` real 2025 `validation` documents (`25` HOSE disclosures + `15` CafeF news: `65.0% valid`, `27.5% unsupported_span`, `7.5% malformed_json`, `0.0% invalid_schema`, `0 VND`); updated `docs/03_feature_and_extraction_report.md`.
- **Phase 04 Multi-Agent Architecture**: Implemented `prompts/agents/{technical,fundamental,news_disclosure,coordinator}_v1.yaml` (v2), `src/agents/{schemas,context,runtime,orchestrator}.py`, `scripts/run_phase04.py`, `tests/test_phase04.py`, and `docs/04_multi_agent_architecture.md`.
- **Real January 2025 End-to-End Execution (Phase 04 $\rightarrow$ Phase 05)**: Executed `28` real decisions (`4` five-session dates `2025-01-02..2025-01-23` × `7` HOSE banks = `112` LLM calls, `0 VND`, `112/112` deterministic cache replay verified): `0.0% malformed_json`, `0.0% ungrounded_citation`, `83.93% valid`, `16.07% invalid_schema` (all `confidence > 1.0`, safely downgraded to `SIDEWAYS`), balanced classes (`UP: 13 / SIDEWAYS: 9 / DOWN: 6`). Exported `validation/{votes,calendar,risk}.parquet` and ran `scripts/validate_phase05.py` cleanly (`28` real validation traces, `33,429` training AR/CAR observations, `outputs/figures/train_event_car.png`).
- **Verification**: All **74/74 offline tests** pass in `.venv`; `test` (`2026-01-01..2026-09-30`) remains strictly locked (`DEC-009`).


## 2026-12-21 | Independent 5-Pillar Audit of 8,480 `train` Labels & Multimodal Data
- Added reproducible independent audit CLI (`scripts/audit_train_labels.py`), offline tests (`tests/test_audit_labels.py`), audit tables (`outputs/tables/audit/*.csv`, `independent_audit_summary.json`), and report (`docs/03_independent_label_and_data_audit.md`), keeping `DEC-003` unchanged and `test` (`2026`) locked.
- Cross-checked all `8,515` KBS equity bars and `1,250` `VNINDEX` bars (`2020–2024`) against independent VCI daily OHLCV (`0` date mismatches, `r1` corr `0.999854`, `VNINDEX` corr `1.000000`, `0` days `|Δr1| > 50 bps`, `0` ratio step-shifts, **`8,445 / 8,480` = `99.5873%` exact DEC-003 label agreement**, `0` `UP↔DOWN` flips), proving KBS `close` is empirically back-adjusted despite `adjustment_basis="unverified_raw"`.
- Identified a critical **point-in-time timestamp matching bug** in `train/fundamentals.parquet`: `6` Q1 filings (`984` rows, `lag = 1.02–3.86d`) matched prior-year audited annual reports, and `21` annual filings matched unaudited Q4 reports (`outputs/tables/audit/pillar4_fundamental_title_mismatches.csv`). Also documented `16` midnight HOSE disclosures, `0` verified PDF hashes, `0/1,531` populated `ex_date`, and missing CafeF news in `2024-09`.


## 2026-12-21 | Pre-Phase 06 Remediation & Verified Dataset Release `v2.0.0`
- Fixed all 64 historical BCTC period/scope/audit mismatches (`src/data/fundamentals.py`) and quarantined 16 midnight HOSE disclosures (`src/data/disclosures.py`), reducing PIT/mapping violations across `train` & `validation` to **0**.
- Verified KBS price adjustment methodology against VCI and Yahoo Finance (`scripts/audit_stage2_prices_and_ca.py`): `13/13` cash dividend ex-dates match total-return adjusted close (`2.46 bps` median), `18/18` split ex-dates smooth, `35/35` train label disagreements explained by 2-decimal rounding (`0` `UP↔DOWN` flips). Enriched `173` corporate events with verified `ex_date`.
- Recovered `38` exact-intraday CafeF news articles (`scripts/audit_stage3_news.py`), eliminating `2024-09` and `2025-11` gaps (`0` missing months across `2020–2025`), and quarantined `145` covered-warrant derivative rows into `rejected_news.parquet`.
- Added automated 6-dimension leakage audit & *Profit Mirage* payload anonymizer (`src/utils/leakage_audit.py`, `tests/test_leakage_audit.py`), Validation 2025 independent audit (`scripts/audit_validation_2025.py`), and reproducible v2.0.0 dataset builder (`scripts/rebuild_verified_datasets_v2.py`).
- Froze `data/processed/dataset_release_v2.json` (`test_locked: true`) and documented the Phase 06 GO / CONDITIONAL GO readiness matrix in `docs/05b_pre_phase06_remediation_and_readiness.md`.
