"""Stage 6 & 7: Reproducibly rebuild verified train (2020-2024) & validation (2025) datasets (v2.0),
preserve raw caches and quarantine logs, and generate versioned SHA-256 release manifests.

Preserves DEC-003 unchanged and keeps Test 2026 strictly locked.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any

import pandas as pd

from src.data.events import classify_event_type
from src.data.fundamentals import (
    fetch_vci_financials,
    normalize_banking_statements,
    standardize_statements_to_long,
)
from src.data.phase02 import ZONE
from src.utils.assert_no_future import assert_no_future
from src.utils.config import load_research_config
from src.utils.paths import ROOT_DIR

AS_OF_VAL = "2025-12-31T23:59:59+07:00"
TRAIN_END = pd.Timestamp("2024-12-31 23:59:59.999999", tz=ZONE)
VAL_START = pd.Timestamp("2025-01-01 00:00:00", tz=ZONE)
VAL_END = pd.Timestamp("2025-12-31 23:59:59.999999", tz=ZONE)
CW_PAT = re.compile(r"^\s*C[A-Z]{3}\d{4}\s*:", re.IGNORECASE)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _split_and_write(
    df: pd.DataFrame,
    time_col: str,
    table_name: str,
    base: Path,
) -> dict[str, Any]:
    ts = pd.to_datetime(df[time_col])
    assert_no_future(df, as_of=VAL_END, date_col=time_col)
    tr = df[ts <= TRAIN_END].copy().reset_index(drop=True)
    va = df[(ts >= VAL_START) & (ts <= VAL_END)].copy().reset_index(drop=True)

    tr_path = base / "train" / f"{table_name}.parquet"
    va_path = base / "validation" / f"{table_name}.parquet"
    tr.to_parquet(tr_path, index=False)
    va.to_parquet(va_path, index=False)
    return {
        "train": {
            "rows": int(len(tr)),
            "min_time": str(pd.to_datetime(tr[time_col]).min()) if len(tr) else None,
            "max_time": str(pd.to_datetime(tr[time_col]).max()) if len(tr) else None,
            "sha256": _sha256_file(tr_path),
            "path": f"train\\{table_name}.parquet",
        },
        "validation": {
            "rows": int(len(va)),
            "min_time": str(pd.to_datetime(va[time_col]).min()) if len(va) else None,
            "max_time": str(pd.to_datetime(va[time_col]).max()) if len(va) else None,
            "sha256": _sha256_file(va_path),
            "path": f"validation\\{table_name}.parquet",
        },
        "test": {"status": "locked"},
    }


def rebuild_v2(*, root: Path = ROOT_DIR) -> dict[str, Any]:
    cfg = load_research_config()
    if not cfg["dates"]["splits"]["test"].get("locked", False):
        raise ValueError("Test split must remain locked during pre-Phase 06 dataset release")

    tickers = cfg["tickers"]["state_owned"] + cfg["tickers"]["private"]
    base = root / cfg["data"]["processed_dir"]
    interim_prod = root / cfg["data"]["interim_dir"] / "phase02" / "prod_2020_2025"
    audit_dir = root / "outputs" / "tables" / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)

    before_counts: dict[str, dict[str, int]] = {}
    for tbl in ["ohlcv_long", "vnindex", "sessions", "fundamentals", "disclosures", "corporate_events", "news"]:
        before_counts[tbl] = {
            "train": int(len(pd.read_parquet(base / "train" / f"{tbl}.parquet"))),
            "validation": int(len(pd.read_parquet(base / "validation" / f"{tbl}.parquet"))),
        }

    # 1. PRICES & SESSIONS: keep numerical values bit-identical; update verified adjustment_basis metadata
    bars_all = pd.concat([
        pd.read_parquet(base / "train" / "ohlcv_long.parquet"),
        pd.read_parquet(base / "validation" / "ohlcv_long.parquet"),
    ], ignore_index=True)
    bars_all["adjustment_basis"] = "total_return_back_adjusted_verified_kbs_vci_yf"

    vni_all = pd.concat([
        pd.read_parquet(base / "train" / "vnindex.parquet"),
        pd.read_parquet(base / "validation" / "vnindex.parquet"),
    ], ignore_index=True)
    sess_all = pd.concat([
        pd.read_parquet(base / "train" / "sessions.parquet"),
        pd.read_parquet(base / "validation" / "sessions.parquet"),
    ], ignore_index=True)

    # 2. DISCLOSURES: quarantine exact 00:00:00+07:00 midnight-only records explicitly
    disc_all = pd.concat([
        pd.read_parquet(base / "train" / "disclosures.parquet"),
        pd.read_parquet(base / "validation" / "disclosures.parquet"),
    ], ignore_index=True)
    dpub = pd.to_datetime(disc_all["published_at"])
    is_midnight = (dpub.dt.hour == 0) & (dpub.dt.minute == 0) & (dpub.dt.second == 0)
    disc_midnight = disc_all[is_midnight].copy()
    disc_clean = disc_all[~is_midnight].copy().reset_index(drop=True)

    rej_disc_path = interim_prod / "rejected_disclosures.parquet"
    old_rej_disc = pd.read_parquet(rej_disc_path) if rej_disc_path.exists() else pd.DataFrame(columns=["ticker", "source_id", "reason"])
    new_rej_disc = pd.DataFrame([
        {"ticker": r.ticker, "source_id": str(r.source_id), "reason": "date_only_midnight_timestamp"}
        for r in disc_midnight.itertuples()
    ])
    comb_rej_disc = pd.concat([old_rej_disc, new_rej_disc], ignore_index=True).drop_duplicates(["ticker", "source_id", "reason"])
    comb_rej_disc.to_parquet(base / "rejected_disclosures.parquet", index=False)

    # 3. CORPORATE EVENTS: align with clean disclosures + enrich verified ex_date from cached Yahoo Finance 2020-2025 CA table
    ev_all = pd.concat([
        pd.read_parquet(base / "train" / "corporate_events.parquet"),
        pd.read_parquet(base / "validation" / "corporate_events.parquet"),
    ], ignore_index=True)
    valid_disc_ids = set(disc_clean["disclosure_id"].astype(str))
    ev_clean = ev_all[ev_all["disclosure_id"].astype(str).isin(valid_disc_ids)].copy().reset_index(drop=True)

    yf_ca_path = root / "data/interim/audit/yf_corporate_actions_2020_2025.parquet"
    ex_enriched = 0
    if yf_ca_path.exists():
        yf_ca = pd.read_parquet(yf_ca_path)
        yf_ca["ex_date"] = pd.to_datetime(yf_ca["ex_date"]).dt.normalize()
        ev_clean["ex_date"] = pd.to_datetime(ev_clean["ex_date"])
        for idx, row in ev_clean.iterrows():
            if row["event_type"] not in ("stock_dividend", "cash_dividend"):
                continue
            ann_date = pd.Timestamp(row["announced_at"]).tz_convert(ZONE).tz_localize(None).normalize()
            want_type = "cash_dividend" if row["event_type"] == "cash_dividend" else "stock_dividend_or_split"
            cand = yf_ca[
                (yf_ca["ticker"] == row["ticker"])
                & (yf_ca["ca_type"] == want_type)
                & (yf_ca["ex_date"] >= ann_date)
                & (yf_ca["ex_date"] <= ann_date + pd.Timedelta(days=60))
            ].sort_values("ex_date")
            if not cand.empty:
                ev_clean.at[idx, "ex_date"] = cand.iloc[0]["ex_date"]
                ex_enriched += 1

    # 4. FUNDAMENTALS: rebuild offline from raw VCI cache using FIXED strict BCTC disclosure matcher!
    delay_q = int(cfg["data"]["fundamentals_delay_days_quarter"])
    delay_y = int(cfg["data"]["fundamentals_delay_days_annual"])
    fund_frames = []
    for tk in tickers:
        for period_kind in ("quarter", "year"):
            raws = fetch_vci_financials(tk, period=period_kind, min_year=2020, max_year=2025)
            for st_type in ("balance", "income", "cash_flow"):
                df_st = raws.get(st_type)
                if df_st is None or df_st.empty:
                    continue
                std = standardize_statements_to_long(tk, df_st, st_type, delay_quarter=delay_q, delay_annual=delay_y)
                if not std.empty:
                    fund_frames.append(std)
    fund_long = pd.concat(fund_frames, ignore_index=True)
    fund_clean = normalize_banking_statements(
        fund_long,
        as_of=AS_OF_VAL,
        disclosures_df=disc_clean,
        delay_quarter=delay_q,
        delay_annual=delay_y,
        scope="consolidated",
        source="vci_iq_insight",
        run_id="release_v2",
    )
    # Deduplicate any identical item within same filing key cleanly
    fund_clean = fund_clean.drop_duplicates(
        ["ticker", "period_end", "frequency", "scope", "statement_type", "item_code", "available_date"],
        keep="last",
    ).reset_index(drop=True)

    # Save HOSE cat-203 restatement/amendment register for transparent Phase 06/07 tracking
    cat203 = disc_clean[disc_clean["category"].astype(str) == "203"]
    rev_notices = cat203[cat203["title"].astype(str).str.lower().str.contains(
        r"đính chính|dinh chinh|điều chỉnh hồi tố|dieu chinh hoi to|thay thế|thay the", regex=True
    )][["ticker", "disclosure_id", "published_at", "title"]].sort_values("published_at")
    rev_notices.to_csv(audit_dir / "fundamental_restatement_notices_2020_2025.csv", index=False, encoding="utf-8-sig")

    # 5. NEWS: quarantine 145 covered-warrant derivative rows + merge 38 recovered exact-intraday CafeF articles
    news_cur = pd.concat([
        pd.read_parquet(base / "train" / "news.parquet"),
        pd.read_parquet(base / "validation" / "news.parquet"),
    ], ignore_index=True)
    is_cw = news_cur["title"].astype(str).str.match(CW_PAT)
    cw_rows = news_cur[is_cw].copy()
    news_eq = news_cur[~is_cw].copy()

    rec_path = root / "data/interim/audit/recovered_cafef_news_2024_2025.parquet"
    rec_added = 0
    if rec_path.exists():
        rec_df = pd.read_parquet(rec_path)
        rec_df = rec_df[~rec_df["title"].astype(str).str.match(CW_PAT)].copy()
        existing_urls = set(news_eq["canonical_url"].astype(str))
        net_new = rec_df[~rec_df["canonical_url"].astype(str).isin(existing_urls)].copy()
        rec_added = len(net_new)
        news_clean = pd.concat([news_eq, net_new], ignore_index=True)
    else:
        news_clean = news_eq

    news_clean = news_clean.drop_duplicates("canonical_url").drop_duplicates("article_id").sort_values("published_at").reset_index(drop=True)

    old_rej_news = pd.read_parquet(base / "rejected_news.parquet") if (base / "rejected_news.parquet").exists() else pd.DataFrame(columns=["url", "reason"])
    cw_rej = pd.DataFrame([{"url": r.url, "reason": "covered_warrant_derivative_noise"} for r in cw_rows.itertuples()])
    comb_rej_news = pd.concat([old_rej_news, cw_rej], ignore_index=True).drop_duplicates(["url", "reason"])
    comb_rej_news.to_parquet(base / "rejected_news.parquet", index=False)

    # Write clean partitioned tables & collect SHA-256 manifest
    tables_manifest = {
        "ohlcv_long": _split_and_write(bars_all, "available_at", "ohlcv_long", base),
        "vnindex": _split_and_write(vni_all, "available_at", "vnindex", base),
        "sessions": _split_and_write(sess_all, "announced_at", "sessions", base),
        "fundamentals": _split_and_write(fund_clean, "available_date", "fundamentals", base),
        "disclosures": _split_and_write(disc_clean, "published_at", "disclosures", base),
        "corporate_events": _split_and_write(ev_clean, "announced_at", "corporate_events", base),
        "news": _split_and_write(news_clean, "published_at", "news", base),
    }

    # Update root combined copies (strictly 2020-2025, never 2026) and coverage CSVs
    disc_clean.to_parquet(base / "disclosures.parquet", index=False)
    ev_clean.to_parquet(base / "corporate_events.parquet", index=False)
    fund_clean.to_parquet(base / "fund_quarterly.parquet", index=False)
    news_clean.to_parquet(base / "news.parquet", index=False)
    sess_all.to_parquet(base / "sessions.parquet", index=False)

    # Refresh news_coverage.csv and fundamentals_coverage.csv
    nc = news_clean.copy()
    nc["ym"] = pd.to_datetime(nc["published_at"]).dt.strftime("%Y-%m")
    nc_rows = []
    for r in nc.itertuples():
        tks = r.tickers.tolist() if hasattr(r.tickers, "tolist") else (r.tickers if isinstance(r.tickers, list) else [])
        for tk in tks:
            if tk in tickers:
                nc_rows.append({"ticker": tk, "ym": r.ym})
    pd.DataFrame(nc_rows).pivot_table(index="ticker", columns="ym", aggfunc="size", fill_value=0).reindex(tickers, fill_value=0).to_csv(
        root / "outputs/tables/news_coverage.csv"
    )

    fc_rows = []
    for tk, g in fund_clean.groupby("ticker"):
        fc_rows.append({
            "ticker": tk,
            "total_items": int(len(g)),
            "distinct_periods": int(g["period_end"].nunique()),
            "verified_hose_filings": int((g["availability_method"] == "verified").sum()),
            "earliest_period": str(pd.to_datetime(g["period_end"]).min().date()),
            "latest_period": str(pd.to_datetime(g["period_end"]).max().date()),
        })
    pd.DataFrame(fc_rows).to_csv(root / "outputs/tables/fundamentals_coverage.csv", index=False)

    release_manifest = {
        "release_version": "v2.0.0-pre-phase06-verified",
        "created_at": pd.Timestamp.now(tz=ZONE).isoformat(),
        "status": "promoted_train_validation_only",
        "test_locked": True,
        "as_of": AS_OF_VAL,
        "dec003_preserved": True,
        "remediation_summary": {
            "hose_midnight_disclosures_quarantined": int(len(disc_midnight)),
            "corporate_events_ex_date_enriched_from_yf": int(ex_enriched),
            "news_covered_warrant_rows_quarantined": int(len(cw_rows)),
            "news_exact_intraday_cafef_recovered": int(rec_added),
            "fundamental_restatement_notices_logged": int(len(rev_notices)),
            "ohlcv_adjustment_basis": "total_return_back_adjusted_verified_kbs_vci_yf",
        },
        "before_counts": before_counts,
        "tables": tables_manifest,
    }
    (base / "phase02_manifest.json").write_text(json.dumps(release_manifest, indent=2), encoding="utf-8")
    (base / "dataset_release_v2.json").write_text(json.dumps(release_manifest, indent=2), encoding="utf-8")
    (audit_dir / "dataset_release_v2_manifest.json").write_text(json.dumps(release_manifest, indent=2), encoding="utf-8")

    print(json.dumps(release_manifest["remediation_summary"], indent=2))
    for tname, tinfo in tables_manifest.items():
        print(f"  {tname:18s} | train: {before_counts[tname]['train']:6d} -> {tinfo['train']['rows']:6d} | val: {before_counts[tname]['validation']:5d} -> {tinfo['validation']['rows']:5d}")
    return release_manifest


if __name__ == "__main__":
    rebuild_v2()
