# Phase 05 | Historical decision integration

15 December 2026 · Engineering tests passed. Real validation blocked. Test remains locked.

## What ran

The root validation preflight found no isolated input partitions. The existing root smoke files contain only five VNINDEX rows and ten equity rows with no verified availability column. The seven disclosure rows lack the reviewed event type, ticker and disclosure ID contract. The prior HOSE title inventory is provisional. The root agents package had no Phase 04 Coordinator or dated specialist reports. No upstream mixed-period dataset was opened to work around the split lock.

Consequently there are **zero real validation decisions** and no empirical regime counts, AR/CAR estimates, event plots or validation accuracy. Missing coverage is not a null result. All 67 offline tests passed, including 12 Phase 05 cases.

## Input and execution contract

Run from the project root in PowerShell.

~~~powershell
.\.venv\Scripts\python.exe -m scripts.validate_phase05
.\.venv\Scripts\python.exe -m pytest tests/test_phase05.py -q -s
~~~

The first command requires these files under data/processed. The second prints only synthetic unit-test traces.

| Partition | Required files | Columns beyond Phase 01 or required mapping |
|---|---|---|
| train | vnindex.parquet, ohlcv_long.parquet | Verified daily close, ticker, trade_date, available_at. Join official session_close to VNINDEX. |
| train | disclosures.parquet | Verified published_at, ticker, disclosure_id and point-in-time event_type. |
| validation | vnindex.parquet, calendar.parquet | Matching index schema and the reviewed complete schedule of distinct decision_at timestamps. |
| validation | votes.parquet | ticker, agent, decision_at, available_at, label, confidence, evidence_id, event_type. One report per configured specialist per decision. |
| validation | risk.parquet | ticker, decision_at, available_at, shares, official reference, close, exposure, concentration, drawdown. Fractions use [0,1]. |

All instants must have a timezone. Supply only approved historical inputs. The runner assumes an externally verified session calendar and complete upstream partitions. Missing benchmark dates cannot be reconstructed from adjacent returns. No state is inferred from future prices. The runner expects all seven tickers at every scheduled decision. It cannot certify completeness of a supplied schedule on its own.

## Methods

**Regime.** Compute trailing daily VNINDEX return means and sample standard deviations, followed by a one-sided exponentially weighted filter. The configured training quantiles of absolute trend and volatility define a symmetric direction band and a separate high-volatility flag. Recompute only through the cutoff. Reject decisions before fit completion. No two-sided smoothing, future decoding or validation refit.

**Credit.** Normalize configured regime factors in specialist order after applying the volatility modifiers. The link between state and specialist influence follows the question posed by Pei et al. in the local Market Regime Council paper. These factors are provisional heuristics. They do not estimate Shapley contributions, learn credit from realized validation outcomes or reproduce that paper. See [Phase 01 review](01_literature_review.md).

**Event study.** The first exchange close at or after publication defines session zero. On the training calendar fit stock return = alpha + beta × VNINDEX return + residual by ordinary least squares over offsets −120 through −21. For offsets −5 through +5, AR is observed return minus the fitted market return and CAR is its running sum. Require actual availability of estimation data before the window opens. Reject singular fits, gaps and incomplete windows. The entire event becomes eligible only after its final required prices and publication are available. Pool the final CAR by event type across training issuers. Preserve counts, latest eligibility and disclosure IDs. These descriptive averages cannot isolate overlapping events or establish causality.

**Coordinator.** The callable adapter receives filtered event priors and regime information before generating reports. Replay mode accepts existing reports without claiming that their authors saw this context. A matching prior accompanies the decision as evidence and does not independently vote. Specialist confidence times normalized credit contributes to each class. Ties or any failed risk check yield SIDEWAYS. This deterministic interface does not replace the missing Phase 04 LLM prototype.

**Risk.** Evaluate a supplied historical snapshot. Flag negative shares, nonmultiples of 100, moves at or beyond the configured ±7% reference band, low weighted support, excessive drawdown, concentration or exposure. A volatile regime tightens the exposure check. The simplified band and board-lot assumptions do not implement tick rounding, special sessions or execution. DOWN remains a class only. No orders, position construction, fees or backtesting. New thresholds and weights under phase05 are provisional engineering choices pending review.

## Trace walkthrough — synthetic tests only

The test fixture moves an after-close disclosure to the following session. A cutoff just before the last event return yields no prior. At maturity the event enters its category. The detector emits a bear, nonvolatile fixture state and normalized weights. The test adapter verifies the evidence ID. Unanimous fixture votes exercise each of UP, DOWN and SIDEWAYS. Lower confidence triggers the SIDEWAYS gate. Future reports are filtered and a missing specialist causes rejection. Separate tests isolate each risk flag. These traces are confined to tests/test_phase05.py.

After a successful real run the script writes train_ar_car.csv, excluded.csv, train_summary.csv and validation.jsonl under outputs/tables/phase05 and train_event_car.png under outputs/figures. No such research artifacts were produced on this blocked invocation.

## Review gate

Verify source provenance, calendar completeness, Phase 04 report lineage and the proposed rule settings before interpreting a replay. Phase 05 remains open pending the real 2025 run. Await explicit human approval before Phase 06.


---

## 2026-12-21 | Real January 2025 Validation Run & Training Event Study Artifacts

Following completion of the Phase 04 Multi-Agent prototype (`scripts/run_phase04.py`), `data/processed/validation/{votes,calendar,risk}.parquet` were generated for all 4 January 2025 five-session decision dates (`2025-01-02`, `2025-01-09`, `2025-01-16`, `2025-01-23`) across all 7 HOSE banks (`28` decisions). Running `.\.venv\Scripts\python.exe -X utf8 -m scripts.validate_phase05` succeeded with **zero errors**, producing:

- `outputs/tables/phase05/train_ar_car.csv` (`33,429` AR/CAR session rows from `3,039` mature `train` disclosures)
- `outputs/tables/phase05/excluded.csv` (`333` excluded disclosures: `297` insufficient estimation/event windows + `36` missing returns)
- `outputs/tables/phase05/train_summary.csv` & `outputs/figures/train_event_car.png`
- `outputs/tables/phase05/validation.jsonl` (`28` real 2025 decision traces)

### Empirical Training Event Study Summary (`CAR[-5, +5]` at `offset = +5`, `train` `2020–2024`)

| Event Type | Mean `AR(+5)` | Mean `CAR[-5, +5]` |
| :--- | ---: | ---: |
| `stock_dividend` | `-0.039%` | `+0.653%` |
| `issuance` | `+0.091%` | `-0.164%` |
| `other` | `-0.051%` | `-0.225%` |
| `earnings` | `-0.053%` | `-0.290%` |
| `cash_dividend` | `+0.024%` | `-0.341%` |
| `agm_egm` | `-0.328%` | `-1.024%` |

### January 2025 Validation Integration Summary (`n = 28`)
- Causal `VNINDEX` regime detected across all 4 January 2025 dates: `sideways`, `volatile = False`.
- Risk gates triggered `low_confidence` on `12/28` decisions (final distribution: `SIDEWAYS: 24`, `UP: 4`).
- Diagnostic 1-month validation accuracy: `42.86%` (`12/28`) vs. `21.43%` (`6/28`) for uncalibrated raw Phase 04 coordinator output. Full-year 2025 validation remains runnable via `scripts/run_phase04.py` + `scripts/validate_phase05.py` without touching locked `test` (`2026`).
