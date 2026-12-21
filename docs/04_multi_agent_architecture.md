# Phase 04 | Multi-Agent Architecture & Controlled Synthesis Prototype

**Date**: 2026-12-21 · **BM02 Milestone**: `12/2026` (**50%**) · **Splits Used**: `train` (`2020–2024`) + `validation` (`2025`) · **Held-out `test` (`01/2026–09/2026`)**: **LOCKED** (`DEC-009`).

---

## 1. Architecture Overview (Referencing *TradingAgents* & *FinCon*)

The Phase 04 prototype decomposes financial analysis for the 7 approved HOSE commercial banks (`VCB, BID, CTG, MBB, ACB, TCB, VPB`) into **three strictly isolated specialist LLM agents** followed by a **Controlled Coordinator / Judge** synthesis layer:

```
Point-in-Time Data (as_of <= cutoff, assert_no_future verified)
   ├── [1] Technical Analysis Agent       (prompts/agents/technical_v1.yaml, v2)
   │        └─ trailing OHLCV, trend_20, momentum_5, volatility_20, volume_relative_20, train-only z-scores
   ├── [2] Fundamental Analysis Agent     (prompts/agents/fundamental_v1.yaml, v2)
   │        └─ balance-sheet ratios (loan_deposit_proxy, equity_assets) strictly by available_date <= as_of
   └── [3] News & Disclosure Agent        (prompts/agents/news_disclosure_v1.yaml, v2)
            └─ 30-day HOSE disclosures + CafeF news + Phase 03 structured signals (published_at <= as_of)
                     │
                     ▼  (Pydantic SpecialistReport + Verbatim Citation Grounding)
   └── [4] Controlled Coordinator / Judge (prompts/agents/coordinator_v1.yaml, v2)
            └─ Grounded synthesis -> {trend_class: UP|DOWN|SIDEWAYS, confidence, rationale, cited_evidence_ids, dissent_summary}
                     │
                     ▼  (Exports Phase 05-compatible validation/votes.parquet)
   └── Phase 05 Integration: Causal VNINDEX Regime + Event Study Priors + Risk Gates (src/agents/phase05.py)
```

### Codebase Modules
- **Schemas & Citation Grounding**: `src/agents/schemas.py` (`SpecialistReport`, `CoordinatorDecision`, `validate_grounded_output`).
- **Point-in-Time Context Builders**: `src/agents/context.py` (`build_technical_context`, `build_fundamental_context`, `build_news_disclosure_context`).
- **Deterministic Cached Runtime**: `src/agents/runtime.py` (`LocalAgentLLM` — Ollama `0.30.11`, `qwen2.5:3b`, `temperature=0.0`, `seed=42`, SHA-256 disk cache in `.cache/llm/agents/`, zero paid calls per `DEC-004`).
- **Orchestrator**: `src/agents/orchestrator.py` (`MultiAgentPipeline`).
- **CLI Runner**: `scripts/run_phase04.py` (produces `outputs/tables/phase04/decisions.{jsonl,parquet,csv}`, `audit_summary.{json,csv}`, and exports `data/processed/validation/{votes,calendar,risk}.parquet` for `scripts/validate_phase05.py`).
- **Offline Tests**: `tests/test_phase04.py` (4 comprehensive tests covering `as_of` look-ahead invariance, test-split lock, citation grounding fallback, SHA-256 cache replay, and Phase 05 integration).

---

## 2. Anti-Hallucination & Leakage Controls

1. **Point-in-Time Isolation (`assert_no_future`)**: Every input table (`ohlcv_long`, `sessions`, `fundamentals`, `disclosures`, `news`, `extracted_signals`) is filtered via `eligible(..., as_of=cutoff)` and verified by `assert_no_future` prior to prompt serialization. `tests/test_phase04.py::test_context_builders_no_future_leakage` confirms byte-identical contexts when future rows (`> as_of`) are arbitrarily mutated.
2. **Held-out Test Lock**: `MultiAgentPipeline.decide()` and `scripts/run_phase04.py` raise `ValueError` for any `as_of >= 2026-01-01` while `dates.splits.test.locked: true`.
3. **Hard Citation Grounding**: Every context builder emits an explicit `allowed_evidence_ids` whitelist (`TECH:{ticker}:{date}`, `FUND:{source_id}:{period_end}`, verified HOSE/CafeF `source_id`, or `*:NONE:*` fallback). `validate_grounded_output()` verifies that every element of `cited_evidence_ids` matches `allowed_evidence_ids` verbatim.
4. **Auditable Safe Fallback**: Any `malformed_json`, `invalid_schema`, or `ungrounded_citation` output is explicitly logged (never silently dropped) and safely downgraded to `SIDEWAYS` (`confidence = 0.0`, deterministic fallback evidence ID).

---

## 3. Real Empirical Prototype Results (`validation` January 2025)

### Iteration 1 vs. Iteration 2 (Validation Prompt Engineering)
- **Prompt v1 (`num_predict=256/300`, `2025-01-02`, 7 decisions / 28 calls)**: surfaced **14.29% `malformed_json`** (generation truncated at token limit) and **7.14% `ungrounded_citation`** (technical agent fabricating prior-date IDs), with all 7 decisions collapsing to `SIDEWAYS`.
- **Prompt v2 (`num_predict=448/512`, full January 2025: 4 five-session decision dates `2025-01-02`, `2025-01-09`, `2025-01-16`, `2025-01-23` × 7 HOSE banks = 28 decisions / 112 LLM calls)**:

| Metric | Value (Jan 2025 Validation Prototype) |
| :--- | ---: |
| Decision Sessions × Tickers | 4 sessions × 7 HOSE banks = **28 decisions** |
| Total LLM Calls | **112 calls** (`89,546` input tokens, `13,315` output tokens) |
| Wall Time (uncached / cached replay) | **320.14 s** (RTX 3050 4GB) / **16 s** (`112/112` cache hits) |
| API / Compute Cost | **0 VND** (local Ollama `qwen2.5:3b`) |
| **Valid & Grounded Rate** | **83.93%** (`94/112`: Technical `28/28`, Coordinator `28/28`, Fundamental `20/28`, News `18/28`) |
| **Malformed JSON Rate** | **0.00%** (`0/112`) |
| **Ungrounded Citation Rate** | **0.00%** (`0/112`) |
| **Invalid Schema Rate** | **16.07%** (`18/112`: all 18 caused by `confidence > 1.0`, e.g., percentage scale; safely downgraded to `SIDEWAYS`) |
| Predicted 3-Class Distribution | **UP: 13** (46.4%), **SIDEWAYS: 9** (32.1%), **DOWN: 6** (21.4%) |
| Diagnostic Validation Accuracy (Raw Phase 04, `n=28`) | **21.43%** (`6/28`) — reported honestly without tuning |
| Diagnostic Validation Accuracy (After Phase 05 Regime + Risk Gates, `n=28`) | **42.86%** (`12/28`, `sideways` regime + `low_confidence` gating on `12/28` decisions) |

> **Scientific Honesty Note**: The January 2025 diagnostic accuracy (`21.43%` raw Phase 04 vs. `42.86%` with Phase 05 regime/risk gating on `n = 28`) is a preliminary 1-month validation slice using an uncalibrated 3B local model (`qwen2.5:3b`). It demonstrates end-to-end executability, balanced 3-class behavior, zero citation hallucination under prompt v2, and concrete empirical failure modes (`confidence` scale violations on constrained decoding) — **not** an out-of-sample performance claim. Full 2025 validation, baselines, ablations, and locked `2026` test evaluation belong to Phases 05–06.

---

## 4. Resumable Full-Year 2025 Execution Command

Because every LLM call is SHA-256 cached in `.cache/llm/agents/`, expanding from the verified January 2025 slice (4 sessions) to the **entire 2025 validation split (50 five-session dates × 7 banks = 350 decisions)** automatically reuses the first 112 cached calls and can be resumed after any interruption:

```powershell
# 1. Run Phase 04 across all 2025 validation decision dates (resumes automatically from .cache/llm/agents/)
.\.venv\Scripts\python.exe -X utf8 -m scripts.run_phase04 --start 2025-01-01 --end 2025-12-31 --step-sessions 5 --quiet

# 2. Run Phase 05 Causal Regime + Event Study + Risk Integration on the generated 2025 votes
.\.venv\Scripts\python.exe -X utf8 -m scripts.validate_phase05
```
