# Phase 03 | Feature Engineering & LLM Structured Extraction Report

**Updated**: 2026-12-21 · **Splits Used**: `train` (`2020-01-01..2024-12-31`) & `validation` (`2025-01-01..2025-12-31`) · **Held-out `test` (2026)**: LOCKED (`DEC-009`).

---

## 1. Target Label Verification (`DEC-003`) & Quantitative Features

Using verified Phase 02 `train` partitions (`data/processed/train/{ohlcv_long,sessions,fundamentals}.parquet`, cutoff `2024-12-31T23:59:59+07:00`), we verified the 3-class reference trend label (`h = 5` trading sessions, neutral deadband `tau = ±0.015`):

| Class | Completed `train` Outcomes | Share |
| :--- | ---: | ---: |
| **UP** (`r_5 > +0.015`) | 3,159 | 37.25% |
| **SIDEWAYS** (`-0.015 <= r_5 <= +0.015`) | 2,799 | 33.01% |
| **DOWN** (`r_5 < -0.015`) | 2,522 | 29.74% |
| **Total** | **8,480** | **100.00%** |

Because class balance is well-proportioned across all three classes solely on completed within-`train` sessions, `tau = 0.015` is locked (`tau_verified: true` in `configs/research.yaml`).

### Point-in-Time Quantitative Pipeline (`src/features/pipeline.py`)
- **Technical features**: trailing `trend_20`, `momentum_5`, `volatility_20`, and `volume_relative_20` computed strictly causally on the official session calendar (`8,515` `train` rows; `8,375` finite rows after warm-up).
- **Train-only scaler**: serialized to `outputs/artifacts/phase03_train_scaler.json` (`n = 8,375`, `latest = 2024-12-31T15:00:00+07:00`). `transform()` rejects any `as_of` earlier than scaler availability.
  - Means: `trend_20 = 0.0061`, `momentum_5 = 0.0040`, `volatility_20 = 0.0187`, `volume_relative_20 = 1.0178`.
  - Population SDs: `trend_20 = 0.0510`, `momentum_5 = 0.0456`, `volatility_20 = 0.0082`, `volume_relative_20 = 0.4952`.
- **Banking balance-sheet ratios**: `316` point-in-time rows on `train` (`158` `loan_deposit_proxy` + `158` `equity_assets`), strictly filtered by `available_date <= as_of` and matching filing version/source ID.

---

## 2. Deterministic Local LLM Extraction Audit (`DEC-004`)

- **Runtime & Model**: Ollama `0.30.11`, `qwen2.5:3b` (`Q4_K_M`, digest `357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b`), `temperature = 0.0`, `seed = 42`, constrained JSON schema (`src/llm/schemas.py:Signal`), prompt `prompts/extraction_v1.yaml`, SHA-256 disk cache in `.cache/llm/extraction/`.
- **Exact knowledge cutoff**: unverified by model card; historical parametric memory remains an open audit item for Phase 06 (*Profit Mirage* protocol).
- **Dry-run full `validation` (2025) estimates**:
  - `validation/disclosures.parquet`: `780` eligible rows (`747` unique uncached texts), estimated `562,662` input tokens, `239,040` output cap, **`0 VND`** API cost.
  - `validation/news.parquet`: `111` eligible rows (`111` uncached), estimated `87,453` input tokens, `35,520` output cap, **`0 VND`** API cost.

### Real 2025 `validation` Extraction Audit (`n = 40` verified documents)

| Modality | Output File | Rows | Valid | Unsupported Span | Malformed JSON | Invalid Schema | Input Tokens | Output Tokens | Wall Time (s) | API Cost |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HOSE Disclosures | `outputs/tables/phase03/val2025_disclosures_sample.parquet` | 25 | 17 (68.0%) | 5 (20.0%) | 3 (12.0%) | 0 (0.0%) | 6,688 | 3,858 | 93.76 | 0 VND |
| CafeF Financial News | `outputs/tables/phase03/val2025_news_sample.parquet` | 15 | 9 (60.0%) | 6 (40.0%) | 0 (0.0%) | 0 (0.0%) | 4,334 | 2,339 | 46.76 | 0 VND |
| **Combined 2025 Sample** | — | **40** | **26 (65.0%)** | **11 (27.5%)** | **3 (7.5%)** | **0 (0.0%)** | **11,022** | **6,197** | **140.52** | **0 VND** |

### Empirical Observations & Limitations Identified
1. **Constrained decoding eliminates schema violations (`0/40`)**, yet `qwen2.5:3b` still exhibits **27.5% `unsupported_span`** (paraphrasing or altering characters instead of verbatim substring extraction) and **7.5% `malformed_json`** (generation truncated at `num_predict = 320` on verbose disclosures).
2. **Domain polarity behavior**: All 17 valid HOSE disclosure extractions were classified `neutral` (reflecting routine administrative/ownership filings), while valid CafeF news articles showed `5 neutral` and `4 positive`.
3. **Prior title-only pilot (`d3002ff47e1f4f28ad868e44b0182d6e`)**: 3/3 valid JSON, 2/3 event-type agreement (VPB shareholder consultation misclassified `other` vs `governance` at confidence `1.0`).
4. **Resumable Full-Corpus Expansion**: Running the commands below resumes automatically from `.cache/llm/extraction/` with zero redundant compute:

```powershell
.\.venv\Scripts\python.exe -X utf8 -m scripts.extract_phase03 data/processed/validation/disclosures.parquet --as-of 2025-12-31T23:59:59+07:00 --limit 0 --execute --quiet --output outputs/tables/phase03/val2025_disclosures.parquet
.\.venv\Scripts\python.exe -X utf8 -m scripts.extract_phase03 data/processed/validation/news.parquet --as-of 2025-12-31T23:59:59+07:00 --limit 0 --execute --quiet --output outputs/tables/phase03/val2025_news.parquet
```
