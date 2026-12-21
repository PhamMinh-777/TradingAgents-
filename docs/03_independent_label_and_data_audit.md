# Independent Verification Audit — 8,480 `train` Labels & Multimodal Data Integrity

**Date**: 2026-12-21 · **Scope**: `train` (`2020-01-01..2024-12-31`) · **Label Definition**: `DEC-003` **unchanged** (`h = 5` trading sessions, `UP > +0.015`, `DOWN < -0.015`, `SIDEWAYS` inclusive) · **Held-out `test` (`2026`)**: **LOCKED** (`DEC-009`).

**Reproducible Audit Script**: `scripts/audit_train_labels.py` (offline replay uses cached independent VCI benchmark `data/interim/audit/vci_cross_check_2020_2024.parquet`; machine-readable outputs in `outputs/tables/audit/`).

---

## Executive Verdict Across the 5 Independent Audit Pillars

| # | Audit Pillar | Verdict | Key Empirical Evidence |
| :---: | :--- | :---: | :--- |
| **1** | **Historical Price Accuracy & Adjustment** | **PASS (with metadata caveat)** | KBS vs. independent VCI (`8,515/8,515` bars matched): `r1` corr **`0.999854`**, **`0`** days with `|Δr1| > 50 bps`, **`0`** HOSE `>7.05%` cliff jumps, **`0`** ratio step-shifts. KBS `close` IS empirically back-adjusted despite `adjustment_basis="unverified_raw"` / `adj_close=NaN`. DEC-003 label agreement: **`8,445 / 8,480` (`99.5873%`)**, **`0`** `UP↔DOWN` flips. |
| **2** | **Trading Calendar & Label Synchronization** | **PASS** | Independent reconstruction matches pipeline **`8,480 / 8,480` (`100%`)** (`UP: 3,159`, `SIDEWAYS: 2,799`, `DOWN: 2,522`). `8,515` bars = `8,480` labels + `35` trailing boundary sessions (`5/bank`, `2024-12-25..31`). `sessions` == `vnindex` == `1,250` dates; `0` weekends; `0` cross-split labels; `100%` exact 5-session gap (`7–14` calendar days across Tết). |
| **3** | **Cross-Source Data Consistency** | **PASS (prices) / CAVEAT (news & events)** | KBS vs. VCI: `0` date mismatches on equities (`8,515`) & `VNINDEX` (`1,250`, `corr=1.000000`, `0.00%` close diff). News is single-source (`cafef` only, `2024-09` missing `0` articles; `1,812` midnight articles quarantined). Corporate events lack secondary broker feed (`vnstock 6.0.4` dropped KBS `events`). |
| **4** | **Actual Disclosure / Availability Timestamps** | **FINDING — ACTION REQUIRED FOR FUNDAMENTALS** | **Critical leakage bug detected in `train/fundamentals.parquet`**: out of `129` distinct `verified` HOSE category-203 filings, **`6` Q1 filings (`984` rows, `lag = 1.02–3.86d`)** erroneously matched the **prior year's audited annual report**, and **`21` annual filings** erroneously matched **unaudited Q4 reports** (`lag = 21–39d`). Also `16/3,372` HOSE disclosures have `00:00:00` midnight timestamps and `0` PDFs have verified `attachment_hashes`. |
| **5** | **Missing Sessions & Corporate Actions** | **PASS (sessions) / GAP (`ex_date`)** | **`0`** missing trading sessions post-HOSE listing across all 7 banks (`ACB` properly starts `2020-12-09`, `230` pre-HOSE bars quarantined). **`4,244 / 8,480` (`50.05%`)** label windows overlap a HOSE event disclosure (`2,976` overlap dividend/issuance notices), but **`ex_date` is `NaN` for `1,531 / 1,531` (`100%`)** corporate events. |

---

## Pillar 1 — Historical Price Accuracy & Price Adjustment Verification

1. **Structural Integrity (`train/ohlcv_long.parquet`, `8,515` rows)**:
   - Non-positive prices: `0` · OHLC bound violations: `0` · Zero-volume bars: `0` · Single-day moves `|r_1| > 7.05%` (HOSE daily band): **`0`**.
2. **Independent Cross-Source Benchmark (KBS vs. VCI Public Chart API, `2020-01-01..2024-12-31`)**:
   - Full results in `outputs/tables/audit/pillar1_kbs_vs_vci_by_ticker.csv`:
     - Matched equity bars: **`8,515 / 8,515`** (`0` KBS-only, `0` VCI-only).
     - Matched `VNINDEX` bars: **`1,250 / 1,250`** (`corr = 1.000000`, max close diff = **`0.0000%`**).
     - Per-bank daily return correlation (`ret1_corr`): `0.999619` (`MBB`) to `0.999985` (`VCB`), overall **`0.999854`**.
     - Days with `|ret1_kbs - ret1_vci| > 0.50%` (50 bps): **`0` across all 8,515 bars**.
     - Step-shifts `> 0.50%` in `close_kbs * 1000 / close_vci`: **`0` across all 7 banks**.
3. **Empirical Proof of Back-Adjustment vs. Metadata Caveat**:
   - Although `train/ohlcv_long.parquet` stores `adjustment_basis = "unverified_raw"` and `adj_close = NaN`, zero `>7.05%` cliffs across major 2020–2024 stock dividends/splits (e.g., TCB 100% in 2024, VPB 80%/50%, VCB 27.6%/18.1%, MBB 35%) and `0` step-shifts vs. VCI **prove KBS `close` is empirically back-adjusted**.
   - **BID constant ratio (`1.1797`, range `1.1788–1.1803`, `0` step-shifts)**: VCI (fetched `2026-12-21`) back-adjusted a post-2024 corporate action by a constant ~`1.18×` scale factor across `2020–2024` relative to the earlier KBS snapshot. Because a constant scale factor cancels out in percentage returns (`(k·P_{t+5})/(k·P_t) - 1`), daily return correlation for BID remains **`0.999972`**.
4. **DEC-003 Label Robustness (KBS vs. VCI)**:
   - Recomputing all `8,480` labels independently on VCI prices yields **`8,445 / 8,480` (`99.5873%`) exact agreement** (VCI counts: `UP: 3,160`, `SIDEWAYS: 2,794`, `DOWN: 2,526`).
   - All **`35` disagreements (`0.4127%`)** (`outputs/tables/audit/pillar1_dec003_label_disagreements.csv`) are minor `±1.50%` boundary crossings (`SIDEWAYS ↔ UP` or `SIDEWAYS ↔ DOWN`) caused by KBS's 2-decimal `thousand_VND` rounding vs. VCI's integer `VND` precision — **`0` `UP ↔ DOWN` inversions**.

---

## Pillar 2 — Trading Calendar & Label Synchronization

- **Independent Reconstruction**: Matches `src.features.pipeline.targets` on **`8,480 / 8,480` (`100.0%`)** labels (`UP: 3,159`, `SIDEWAYS: 2,799`, `DOWN: 2,522`).
- **Exact Row Reconciliation**: `8,515` `train` OHLCV bars = `8,480` completed labels + **`35`** trailing sessions (`5` per bank on `2024-12-25..2024-12-31`, cleanly excluded so **`0`** labels cross into `validation` `2025`).
- **Calendar Hygiene**: `sessions` (`1,250`) == `vnindex` (`1,250`), `0` weekend sessions, `0` rows where `available_at != 15:00:00+07:00` or `available_at != session_close`.
- **Session vs. Calendar Span**: `100%` of labels span exactly **5 exchange sessions**, corresponding to **7–14 calendar days** (median `7`, max `14` across Tết Nguyên Đán holidays).
- **Threshold Boundary Density**: **`323` labels (`3.81%`)** have `||r_5| - 0.015| <= 0.001` (`±10 bps`), and **`159` (`1.88%`)** lie within `±5 bps` — explaining why 2-decimal rounding produces `35` boundary flips vs. VCI.

---

## Pillar 3 — Cross-Source Consistency

- **Prices & Index (KBS vs. VCI)**: 100% identical trading-date sets across all 7 banks (`8,515` bars) and `VNINDEX` (`1,250` bars).
- **Financial News (`train/news.parquet`, `2,851` rows)**: Currently **single-source (`cafef` only)** with **`2024-09` completely empty (`0` articles)**. Quarantine (`rejected_news.parquet`, `2,265` rows) properly filtered `1,812` date-only midnight timestamps, `372` non-portfolio articles, and `81` pre-HOSE `ACB` articles.
- **Corporate Events (`train/corporate_events.parquet`, `1,531` rows)**: Sourced exclusively from HOSE disclosures (`rejected_events.parquet` logs that `vnstock 6.0.4` dropped legacy `kbs` on `events`).

---

## Pillar 4 — Actual Disclosure & Availability Timestamps (Key Leakage Finding)

1. **Fundamentals (`train/fundamentals.parquet`, `25,912` rows — `129` distinct `verified` filings)**:
   - Availability method breakdown: `verified = 21,156`, `lag45 = 4,264`, `lag90 = 492`; `0` rows with `available_date <= period_end`.
   - **CRITICAL FINDING A — 6 Q1 Filings (`984` rows) Matched Prior-Year Audited Annual Reports** (`outputs/tables/audit/pillar4_short_lag_fundamentals.csv`):
     - `TCB 2022-03-31` (`lag = 1.02d`) $\rightarrow$ `1664204` (*BCTC Riêng lẻ đã kiểm toán năm 2021*)
     - `CTG 2022-03-31` (`lag = 1.71d`) $\rightarrow$ `1663742` (*BCTC hop nhat nam 2021 da kiem toan*)
     - `VCB 2024-03-31` (`lag = 1.89d`) $\rightarrow$ `1764585` (*BCTC Hop nhat kiem toan nam 2023*)
     - `VCB 2021-03-31` (`lag = 1.90d`) $\rightarrow$ `1657440` (*BCTC HN kiem toan 2020*)
     - `CTG 2023-03-31` (`lag = 3.85d`) $\rightarrow$ `1668633` (*BCTC hop nhat nam 2022 da kiem toan*)
     - `VCB 2023-03-31` (`lag = 3.86d`) $\rightarrow$ `1668886` (*BCTC HN nam 2022 da kiem toan*)
     - *Root Cause*: Prior-year audited annual reports are disclosed on April 1–3, falling inside `(Y-03-31, Y-03-31 + 45d]`, so the category-203 matcher stamped Q1 financials ~20–28 days early (**look-ahead risk for Q1 fundamental features**!).
   - **CRITICAL FINDING B — 21 Annual (`12-31`) Filings Matched Unaudited Q4 Reports** (`outputs/tables/audit/pillar4_fundamental_title_mismatches.csv`):
     - Annual audited records (`frequency = annual`, `12-31`) were matched to Q4 unaudited filings published Jan 20 – Feb 7 (`lag = 21–39d`) instead of late-March audited reports (`lag = 70–90d`).
   - *Note*: This finding affects **fundamental feature `available_date`**, NOT the **8,480 price-based `DEC-003` labels**, and MUST be fixed in `src/data/fundamentals.py` (filtering HOSE category-203 titles by period keyword / minimum plausible lag) before Phase 06 official backtesting!
2. **HOSE Disclosures (`train/disclosures.parquet`, `3,372` rows)**:
   - `1,407` intraday (`< 15:00`), `1,965` after-close (`>= 15:00`), **`16` exact `00:00:00` midnight timestamps** (candidates for conservative next-session shift or audit review), and **`0` verified PDF `attachment_hashes`**.
3. **CafeF News (`train/news.parquet`, `2,851` rows)**:
   - `0` midnight-only records, `0` records with `published_at > crawled_at`.

---

## Pillar 5 — Missing Sessions & Corporate Actions

- **Post-Listing Missing Sessions**: **`0`** across all 7 HOSE banks (`outputs/tables/audit/pillar5_missing_sessions.csv`). `ACB` has `1,015` sessions starting `2020-12-09` (HOSE transfer date), with `230` pre-HOSE bars (`2020-01-02..2020-12-08`) cleanly quarantined in `rejected_prices.parquet` and `12` pre-HOSE disclosures in `rejected_disclosures.parquet`.
- **Corporate Actions Overlap**:
  - `4,244 / 8,480` (`50.05%`) of `train` label windows `[t, t+5]` overlap at least one HOSE corporate event disclosure, and `2,976 / 8,480` (`35.09%`) overlap a `stock_dividend` / `cash_dividend` / `issuance` disclosure.
  - Because Pillar 1 proved both KBS and VCI prices are smoothly back-adjusted (`0` jumps `> 7.05%`, `0` ratio step-shifts), these overlapping corporate actions **do NOT corrupt the 8,480 `DEC-003` returns**.
  - **Remaining Gap**: `ex_date` is `NaN` for `1,531 / 1,531` (`100%`) corporate events in `train/corporate_events.parquet`; populating `ex_date` (from HOSE notice text or an authorized corporate-actions feed) is recommended before final ex-date event-study decomposition.

---

## Reproducibility Command

```powershell
# Offline replay (uses cached VCI 2020-2024 benchmark, zero network calls)
.\.venv\Scripts\python.exe -X utf8 -m scripts.audit_train_labels

# Fresh VCI cross-check fetch (strictly 2020-01-01..2024-12-31, never touches 2026 test)
.\.venv\Scripts\python.exe -X utf8 -m scripts.audit_train_labels --fetch-vci
```
