# Pre-Phase 06 Data Remediation, Independent Re-Audit & Dataset Release `v2.0.0`

**Date**: 2026-12-21 · **Release**: `v2.0.0-pre-phase06-verified` · **Scope**: `train` (`2020-01-01..2024-12-31`) + `validation` (`2025-01-01..2025-12-31`) · **`DEC-003`**: Unchanged (`h = 5`, `±1.5%`) · **Held-out `test` (`01/2026–09/2026`)**: **LOCKED** (`DEC-009`).

---

## 1. Quantitative Before vs. After Remediation Summary

| Audit Metric | Before (`0f9575e`) | After (`v2.0.0`) | Delta / Outcome |
| :--- | ---: | ---: | :--- |
| **`DEC-003` `train` labels** (`UP / SIDEWAYS / DOWN`) | `8,480` (`3,159 / 2,799 / 2,522`) | `8,480` (`3,159 / 2,799 / 2,522`) | **0 change (100% invariant)** |
| **`DEC-003` `validation` 2025 labels** (`UP / SIDEWAYS / DOWN`) | `1,708` (`597 / 708 / 403`) | `1,708` (`597 / 708 / 403`) | **0 change (100% invariant)** |
| **KBS vs. VCI exact `DEC-003` agreement (`train` / `val`)** | `99.59%` / `99.71%` | `99.59%` / `99.71%` | `0` `UP↔DOWN` flips; `35/35` train ticks explained by 2-dec rounding |
| **BCTC Q1 matched to prior-year audited annual (`train`)** | `6` filings (`984` rows, lag `1.02–3.86d`) | **`0`** | **100% eliminated** |
| **BCTC Annual matched to unaudited Q4 (`train` / `val`)** | `21` / `7` filings (`1,148` val rows `<45d`) | **`0` / `0`** | **100% eliminated** |
| **BCTC Consolidated matched to standalone `riêng lẻ` (`train` / `val`)** | `25` / `3` filings | **`0` / `0`** | **100% eliminated** |
| **Minimum `train` fundamental lag (`available_date - period_end`)** | `1.02` days (leaky) | **`16.93` days** (verified) | Plausible statutory floor restored |
| **HOSE midnight `00:00:00` disclosures (`train` / `val`)** | `16` / `0` | **`0` / `0`** | `16` quarantined to `rejected_disclosures.parquet` |
| **Corporate events with verified `ex_date` (`train` / `val`)** | `0` / `0` | **`138` / `35`** (`173` total) | Enriched from verified 2020–2025 corporate actions (no fabrication) |
| **News covered-warrant derivative noise (`train` / `val`)** | `145` / `0` | **`0` / `0`** | `145` quarantined to `rejected_news.parquet` |
| **News exact-intraday articles (`train` / `val`)** | `2,851` / `111` | **`2,708` / `147`** | `+38` verified CafeF articles recovered (`+32.4%` on `val`) |
| **Missing news months across `2020-01..2025-12` (72 months)** | `2` (`2024-09`, `2025-11`) | **`0` (`[]`)** | **100% monthly continuity restored** |
| **Total automated PIT / mapping violations (`stage4_leakage_audit.json`)** | `64` BCTC + `16` midnight | **`0`** | Verified offline across `train` & `validation` |

---

## 2. Classification of All Independent Checks

| Stage / Check | Classification | Machine-Readable Evidence |
| :--- | :---: | :--- |
| **1A. Fundamental PIT timestamps & period/scope/audit matching** | **PASS** | `outputs/tables/audit/independent_audit_summary.json`, `stage5_validation_2025_after.json` |
| **1B. Fundamental restatement / original-vintage PDF verification** | **PARTIAL** | `outputs/tables/audit/fundamental_restatement_notices_2020_2025.csv` (`6` HOSE notices; `CTG FY2020 KTNN`; `0` PDF hashes) |
| **1C. HOSE midnight `00:00:00` timestamp quarantine** | **PASS** | `data/processed/rejected_disclosures.parquet` (`16` quarantined) |
| **2A. Price adjustment methodology (KBS vs. VCI vs. Yahoo total-return)** | **PASS** | `outputs/tables/audit/stage2_prices_and_ca_summary.json` (`13/13` cash div `2.46 bps` vs total-return; `18/18` splits smooth) |
| **2B. `DEC-003` 35 disagreements & 323 near-threshold audit** | **PASS** | `outputs/tables/audit/stage2_near_threshold_323_audit.csv` (`35/35` within 2-dec rounding; `0` `UP↔DOWN` flips) |
| **2C. Corporate action `ex_date` completeness (`corporate_events`)** | **PARTIAL** | `173` dividend/split notices enriched with verified `ex_date`; non-dividend/rights events remain `announced_at`-anchored |
| **3A. News `2024-09` & `2025-11` gap diagnosis & recovery** | **PASS** | `outputs/tables/audit/stage3_news_integrity_summary.json` (`+38` exact-intraday recovered; `0` missing months; `858` midnight CafeF items proven quarantined) |
| **3B. Multi-source Vietnamese news diversity (CafeF + Vietstock)** | **PARTIAL** | Still single-source (`cafef` only); Vietstock ingestion deferred/unmerged |
| **4A. Temporal & scaling leakage (truncation invariance, train-only scaler)** | **PASS** | `outputs/tables/audit/stage4_leakage_audit.json` |
| **4B. News & disclosures PIT availability** | **PASS** | `outputs/tables/audit/stage4_leakage_audit.json` (`0` violations) |
| **4C. Held-out Test 2026 isolation** | **PASS** | `outputs/tables/audit/stage4_leakage_audit.json` (`test_locked: true`, `0` files, orchestrator blocks `2026`) |
| **4D. LLM parametric memory controls (*Profit Mirage*)** | **PARTIAL** | Prompts forbid recall, grounding & anonymizer verified; exact `qwen2.5:3b` cutoff unknown (Phase 06 probe required) |
| **4E. Market-upgrade (FTSE/MSCI) PIT features** | **NOT APPLICABLE** | None implemented in `src/` |
| **5. Validation 2025 independent audit & drift check** | **PASS** | `outputs/tables/audit/stage5_validation_2025_after.json` (`1,708` labels, `99.71%` VCI match, `0` boundary leaks, drift quantified) |
| **6. Offline regression, integration & leakage test suite** | **PASS** | `pytest -q` (all offline tests passing) + `scripts/validate_phase05.py` clean (`Validation traces 28`) |

---

## 3. Phase 06 Readiness Matrix (GO / CONDITIONAL GO / NO-GO by Feature Group)

| Feature Group | Readiness Decision | Frozen Dataset (`v2.0.0`) | Conditions / Residual Risks for Phase 06 |
| :--- | :---: | :--- | :--- |
| **1. `DEC-003` Labels & Calendar** | **GO** | `ohlcv_long`, `sessions` (`8,480` train / `1,708` val) | 100% reproducible; report `3.81%` near-threshold (`±10 bps`) sensitivity. |
| **2. Technical Indicators & Train-Only Scaler** | **GO** | `ohlcv_long`, `phase03_train_scaler.json` | 100% causal & truncation-invariant; 2-decimal KBS rounding noise (`~4.5 bps` median) is negligible for rolling indicators. |
| **3. Causal Market Regime (`VNINDEX`)** | **GO** | `vnindex` (`1,250` train / `249` val) | `corr = 1.000000` vs VCI; causal one-sided filter verified; confirm `DEC-010` thresholds before locking Phase 06. |
| **4. Banking Fundamentals (`available_date`)** | **CONDITIONAL GO** | `fundamentals` (`25,912` train / `5,740` val) | `0` PIT timestamp/mapping violations. **Condition**: explicitly disclose VCI current-snapshot restatement vintage risk (`6` HOSE notices, notably `CTG FY2020 KTNN`), and run sensitivity check excluding `CTG 2020` if needed. |
| **5. HOSE Disclosures & Event Study** | **CONDITIONAL GO** | `disclosures` (`3,356` / `780`), `corporate_events` (`1,524` / `291`) | `0` midnight timestamps; `173` dividend/split `ex_date` populated. **Condition**: note `0` verified PDF attachment hashes and partial `ex_date` coverage on non-dividend events. |
| **6. Financial News & LLM Text Signals** | **CONDITIONAL GO** | `news` (`2,708` train / `147` val) | `0` missing months, `0` covered-warrant noise, `0` midnight timestamps. **Condition**: single-source (`cafef`), sparse 2025 coverage (`147` articles due to CafeF's `00:00` shift), and full-year 2025 LLM extraction (`scripts/extract_phase03.py --limit 0`) must complete before Phase 06 text-ablation runs. |
| **7. Multi-Agent LLM Pipeline (`qwen2.5:3b`)** | **CONDITIONAL GO** | `prompts/agents/*_v1.yaml` (v2), `src/agents/` | `0%` malformed JSON & `0%` ungrounded citations on Jan 2025. **Condition**: run full-year 2025 validation sweep, execute *Profit Mirage* entity/date-masking counterfactual probe (`anonymize_agent_payload`), and obtain PI sign-off on `DEC-005` & `DEC-009` before touching `test` (`2026`). |
| **8. Market-Upgrade (FTSE/MSCI) Features** | **NOT APPLICABLE (NO-GO if unverified)** | None | Not implemented; do not add without verified `published_at <= as_of`. |

---

## 4. Frozen Release Provenance & Reproducible Execution

- **Versioned Manifests**: `data/processed/dataset_release_v2.json`, `data/processed/phase02_manifest.json`, `outputs/tables/audit/dataset_release_v2_manifest.json` (SHA-256 checksums for all 14 `train` & `validation` Parquets; `test_locked: true`).
- **Quarantine Registers (zero silent deletion)**:
  - `data/processed/rejected_disclosures.parquet` (`12` pre-HOSE `ACB` + `16` `date_only_midnight_timestamp`)
  - `data/processed/rejected_news.parquet` (`1,812` midnight + `372` off-topic + `81` pre-HOSE `ACB` + `145` `covered_warrant_derivative_noise`)
  - `data/interim/phase02/prod_2020_2025/rejected_prices.parquet` (`230` pre-HOSE `ACB`)

```powershell
# Reproducible offline verification of Release v2.0.0 (zero network, zero 2026 access)
.\.venv\Scripts\python.exe -X utf8 -m scripts.audit_train_labels
.\.venv\Scripts\python.exe -X utf8 -m scripts.audit_validation_2025 --tag after
.\.venv\Scripts\python.exe -X utf8 -m src.utils.leakage_audit
.\.venv\Scripts\python.exe -X utf8 -m scripts.validate_phase05
.\.venv\Scripts\python.exe -m pytest -q
```
