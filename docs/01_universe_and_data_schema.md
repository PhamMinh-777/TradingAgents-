# Phase 01 | Universe, data contracts and ingestion audit

Version 1 | 2026-12-15 | BM02 sections 4-6 | Applies to the root project. These are required contracts for future implementation. Existing tables are not certified.

## Population and time

DEC-001 ACCEPTED. VCB, BID, CTG, MBB, ACB, TCB and VPB are the only issuers. VNINDEX is the benchmark only. Shared commercial-bank reporting supports comparison, while common shocks limit independence. Confirm exchange membership against dated notices on each session, including transfers. Exclude non-HOSE intervals and distinguish ineligibility, suspension, holiday and missing observations. Never backfill pre-listing prices.

| Split | Inclusive local dates | Permitted use |
|---|---|---|
| train | 2020-01-01 through 2024-12-31 | Fitting and calibration |
| validation | 2025-01-01 through 2025-12-31 | Development evaluation only |
| test | 2026-01-01 through 2026-09-30 | Locked pending explicit approval |

Use the decision timestamp for assessment splits and first eligibility for evidence partitions. Prior evidence can be referenced by ID across decisions. Never duplicate articles across partitions. Purge outcomes crossing the split boundary. Fit transformations on train only. No shuffling or unapproved test access.

## Source priority (DEC-008)

| Evidence | Primary | Fallback or check |
|---|---|---|
| Sessions, eligibility, listings | HOSE calendar and notices | Issuer investor relations (IR) for corroboration |
| Daily bank bars and VNINDEX | vnstock KBS | VCI then MSN, subject to instrument, coverage, units and adjustment checks |
| Statements | Issuer IR original filing and HOSE disclosure time | HOSE original attachment, vnstock figures for reconciliation |
| Disclosures and events | HOSE public notices and original attachments | Issuer IR, vnstock events as cross-check only |
| Vietnamese news | CafeF and Vietstock | Cross-check with original disclosures, retain publisher identity |

Record the actual provider per row. Reject unresolved conflicts and report holes. An unsupported provider is a gap, never silent permission to switch. Source approval is separate from DEC-001.

## Parquet contracts

All input columns are required unless marked ?. S = UTF-8 string, D = date32 in the local calendar, T = timestamp[us, Asia/Ho_Chi_Minh], I = int64, N = decimal128(38,8), B = bool, L = list of unique S. Reject overflow and non-finite numbers. Every accepted row adds source S, source_url S, source_id S, raw_sha256 S (64 lowercase hex), version S, ingested_at T and run_id S. Version is part of every key. Retain immutable versions. ingested_at is collection provenance, never evidence of historical publication. Each version needs independent availability evidence.

| Dataset | Key in addition to version | Other fields | Guard column |
|---|---|---|---|
| sessions | ticker S, trade_date D | exchange S, status S, session_close T?, announced_at T | announced_at |
| ohlcv_long and vnindex | ticker S, trade_date D | open N, high N, low N, close N, volume I?, price_unit S, adjustment_basis S, adj_close N?, available_at T | available_at |
| fundamentals | ticker S, period_end D, frequency S, scope S, statement_type S, item_code S, basis S | value N, unit S, audited B, disclosure_id S?, published_at T?, available_date T, availability_method S | available_date |
| corporate_events | ticker S, event_id S | event_type S, disclosure_id S, announced_at T, ex_date D?, record_date D?, effective_date D?, value N?, unit S? | announced_at |
| disclosures | ticker S, disclosure_id S | title S, body S?, attachment_urls L, attachment_hashes L, published_at T, modified_at T?, supersedes_id S? | published_at |
| news | article_id S | canonical_url S, title S, lead S?, body S, tickers L, cluster_id S, published_at T, modified_at T? | published_at |

- Sessions include the benchmark calendar. Bars require a confirmed session and availability at or after close, positive prices, low <= open and close <= high, nonnegative volume (nullable only for index). Bank prices use thousand VND, volume shares, index points. Record raw versus adjusted basis. Never infer adjustment by copying close. Require dated corporate-action evidence for historical adjustments.
- Statements separate quarter from annual, consolidated from separate, balance/income/cash flow and instant/quarter/YTD/year basis. Prefer verified publication time for available_date. With no verified time use the configured fallback only for an identifiable original vintage. Add 45 calendar days to period_end for every quarter including Q4, 90 for audited annual. Use the last microsecond of the resulting local date when only the day is known. Respect any later known release bound. Store method verified, lag45 or lag90 and report separately. No fallback for unverified revisions, unaudited annual or text. Derived ratios inherit the latest input availability.
- Events require an actual verified announcement. Ex-date and record date are attributes only. Event-study estimation ends before the event window. Future reactions stay outside decision evidence.
- Disclosures require body or verified attachments with matching URL/hash positions. Preserve stable exchange IDs. News IDs are SHA-256 of canonical URL after removal of fragments and known tracking parameters. Keep substantive query keys. Cluster syndicated copies in publication order, retain the earliest verified version and record issuer links once. Require full timestamps and documented source timezone. Quarantine date-only, invalid, ambiguous and retroactively edited text. A separately issued correction receives its own publication time and linkage.
- Audit-only rejected_<dataset>.parquet contains run_id S, source S, raw_sha256 S, source_id S?, reason S, raw_timestamp S?, ingested_at T. Never join it into research inputs. Manifest per snapshot records schema version, file hashes, request bounds, source, counts, key conflicts, rejected reasons and min/max availability by ticker and split.

### Exact decision-time guard

Require timezone-aware as_of on every read, cache hit and downstream join. Convert instants to Asia/Ho_Chi_Minh before comparing. Reject missing or naive instants upstream. The existing helper normalizes to midnight, so it misses same-day future times. Apply both checks below for the table's guard column before choosing the latest eligible version per logical key. Recheck the maximum evidence time after each join.

```python
cutoff = pd.Timestamp(as_of).tz_convert("Asia/Ho_Chi_Minh")
if df[col].isna().any() or df[col].dt.tz is None:
    raise ValueError("Unverified time")
eligible = df.loc[df[col] <= cutoff].copy()
assert_no_future(eligible, as_of=cutoff, date_col=col)
if (eligible[col] > cutoff).any():
    raise ValueError("Intraday look-ahead")
```

## Offline compatibility audit

Inspected root src/data and installed .venv vnstock 6.0.4 via package source, bound signatures and route documentation. No provider requests. requirements.txt permits >=5.0.0, so a fresh installation can differ. Record the tested build in a future environment lock. Backend permissions, historical depth and actual payloads remain unverified.

| Module and evidence | Finding and required correction before production |
|---|---|
| prices.py, fetch_ohlcv_chunk, fetch_ohlcv, process_and_save_dataset | Market().equity(symbol) and .index(symbol) accept ohlcv(start, end, interval="1D", source=...). Year chunks and retries exist. Fallback on empty chunks misses partial gaps. Cache omits provider version and adjustments. Removing timezone before conversion, keeping the first duplicate date and writing date/TitleCase fields loses required semantics. Verify session coverage, ticker eligibility, units, adjustment lineage and index support. Replace hardcoded index and unrestricted full-window runner with configured bounds and a guarded reader. |
| fundamentals.py, fetch_raw_financials and standardize_statements_to_long | All three Fundamental equity methods accept period and default to format="long". Balance sheet documents FHSC and report_period, item_id, line_code, item_unit, item_value. Year-bearing column detection can silently produce zero rows. Cache returns combined instead of three keys and fetch lacks a matching write. Exceptions become empty frames. Builder requests quarters only. Map provider fields, confirm complete periods and annual coverage, retain actual filing evidence, units, scope and revisions. calc_available_date treats Q4 as annual and normalizes actual timestamps. get_fundamentals checks days only. |
| events.py, fetch_raw_events and standardize_corporate_events | Reference.company.events accepts start/end and source. Documented sources are FHSC and SSI. Caller ignores source, dates and cache vintage. ex_right_date, event_title and issue_date require explicit mapping. No documented publication field. Remove the ex-date minus 15 days estimate and quarantine unverifiable announcements. get_corporate_events normalizes away the time. |
| news.py, parse_vn_datetime, clean_and_deduplicate_news, run_sample_pipeline | Reference.company.news is a generation-6 unavailable stub. Local HTML parsers and pairwise shingle comparisons provide no archive discovery or historical fetch. Date-only parsing can invent midnight. Imported guard is unused. The sample writer can overwrite processed news with fixtures. Isolate it under tests. Add verified timestamps, revision checks, canonical IDs, chronological cross-source clustering and guarded reads. |
| disclosures.py, HOSEDisclosureSource and save_disclosures | Generic HTML selectors and an unchecked Parquet writer can accept arbitrary or empty frames. No historical enumeration, attachment retrieval, issuer reconciliation or guarded read. Separate hose.py stages paginated candidates only. postedDate, category and title do not certify release evidence, file contents or historical membership. |

### Historical coverage blockers

For both text streams create an issuer by month by source inventory across the configured window, separately gated by split. Track request ranges, page cursors, oldest/newest returned timestamps, response hashes and completion state. Detect repeated pages, truncation, inaccessible archives and missing attachments. Resume from checkpoints with bounded retries and respect source access rules. Distinguish confirmed empty months from failed crawls. Validate publication against the original article or exchange notice and preserve the document version. Reconcile release versus fiscal year independently. No claim of complete 2020-2026 ingestion follows from parser tests.

Before acceptance require offline fixtures for same-day future releases, Q4 versus audited annual, late revisions, cache parity, malformed timestamps, provider shape changes, duplicate pages and split-boundary duplicates. These are Phase 02 requirements only. This audit authorizes no collection.
