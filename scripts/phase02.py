"""Run independent Phase 02 staging or controlled train/validation promotion jobs.

Never accesses the locked Test split (2026-01-01..2026-09-30).
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional
from uuid import uuid4

import pandas as pd

from src.data.phase02 import (
    ZONE,
    normalize_market_bars,
    promote_staged_tables,
    stage,
    window,
)
from src.data.vnstock_compat import resolve_provider
from src.utils.config import load_research_config
from src.utils.paths import ROOT_DIR

PROMOTABLE_TABLES: Dict[str, str] = {
    "ohlcv_long": "available_at",
    "vnindex": "available_at",
    "sessions": "announced_at",
    "fundamentals": "available_date",
    "disclosures": "published_at",
    "corporate_events": "announced_at",
    "news": "published_at",
}


def _load_staged_disclosures(disclosures_dir: Optional[Path]) -> Optional[pd.DataFrame]:
    if disclosures_dir is None:
        return None
    parts = [
        pd.read_parquet(p)
        for p in sorted(Path(disclosures_dir).glob("disclosures_*.parquet"))
        if p.is_file()
    ]
    return pd.concat(parts, ignore_index=True) if parts else None


def run(
    job: str,
    *,
    as_of: str,
    staging_dir: Optional[Path] = None,
    hose_snapshot: Optional[str] = None,
    offline_hose: bool = False,
    disclosures_dir: Optional[Path] = None,
    fundamentals_source: str = "auto",
    news_sources: str = "cafef",
    tables_to_promote: Optional[List[str]] = None,
):
    start, end = window(as_of)
    cfg = load_research_config()
    symbols = cfg["tickers"]
    tickers = symbols["state_owned"] + symbols["private"]
    benchmark = symbols["benchmark"]

    if job == "promote":
        if staging_dir is None:
            raise ValueError("--staging-dir is required for job='promote'")
        selected = (
            {k: PROMOTABLE_TABLES[k] for k in tables_to_promote}
            if tables_to_promote
            else {
                k: g
                for k, g in PROMOTABLE_TABLES.items()
                if (Path(staging_dir) / f"{k}.json").is_file()
            }
        )
        if not selected:
            raise ValueError(f"No staged manifests found in {staging_dir}")
        return promote_staged_tables(Path(staging_dir), selected, as_of=end)

    root = Path(staging_dir) if staging_dir else (ROOT_DIR / "data" / "interim" / "phase02" / uuid4().hex)
    root.mkdir(parents=True, exist_ok=True)
    print(root, flush=True)

    if job == "disclosures":
        from src.data.disclosures import crawl_disclosures, stage_from_hose_raw

        if offline_hose:
            if not hose_snapshot:
                raise ValueError("--hose-snapshot is required when --offline-hose is set")
            return stage_from_hose_raw(hose_snapshot, root, as_of=end)
        return crawl_disclosures(root, as_of=end, snapshot=hose_snapshot)

    if job == "news":
        from src.data.news import crawl_cafef, crawl_vietstock, merge_and_stage_news_frames

        requested = [s.strip().lower() for s in news_sources.split(",") if s.strip()]
        if requested == ["cafef"]:
            return crawl_cafef(tickers, root, as_of=end)
        if requested == ["vietstock"]:
            return crawl_vietstock(tickers, root, as_of=end)

        collected_frames: List[pd.DataFrame] = []
        if "cafef" in requested:
            sub_c = root / "cafef"
            crawl_cafef(tickers, sub_c, as_of=end)
            collected_frames.extend(pd.read_parquet(p) for p in sorted(sub_c.glob("news_*.parquet")))
        if "vietstock" in requested:
            sub_v = root / "vietstock"
            crawl_vietstock(tickers, sub_v, as_of=end)
            collected_frames.extend(pd.read_parquet(p) for p in sorted(sub_v.glob("vietstock_news_*.parquet")))
        return merge_and_stage_news_frames(collected_frames, root, as_of=end)

    dates = dict(start=str(start.date()), end=str(end.date()))

    if job == "prices":
        from src.data.prices import fetch_ohlcv, get_yearly_ranges
        from src.utils.paths import RAW_DATA_DIR

        req_source = cfg["data"]["prices_source"]
        yearly = get_yearly_ranges(dates["start"], dates["end"])
        all_cached = all(
            (RAW_DATA_DIR / f"{sym}_{req_source}_{s0}_{s1}.parquet").is_file()
            for sym in [*tickers, benchmark]
            for s0, s1 in yearly
        )
        if all_cached:
            primary, fallbacks = req_source, []
        else:
            providers = resolve_provider(
                "ohlcv",
                req_source,
                cfg["data"]["fallback_sources"],
            )
            primary, fallbacks = providers[0], providers[1:]
        raw_bars: Dict[str, pd.DataFrame] = {}
        errors = []
        for sym in [*tickers, benchmark]:
            try:
                df = fetch_ohlcv(
                    sym,
                    **dates,
                    is_index=(sym == benchmark),
                    source=primary,
                    fallback_sources=fallbacks,
                )
                if df.empty:
                    errors.append(dict(ticker=sym, reason="empty_provider_response"))
                else:
                    raw_bars[sym] = df
            except Exception as exc:
                errors.append(dict(ticker=sym, reason=f"{type(exc).__name__}: {exc}"))

        ohlcv_df, vnindex_df, sessions_df, rej_bars = normalize_market_bars(
            raw_bars,
            benchmark=benchmark,
            source=f"vnstock:{primary}",
            run_id=root.name,
            as_of=end,
        )
        if not rej_bars.empty or errors:
            all_rej = pd.concat(
                [rej_bars, pd.DataFrame(errors)],
                ignore_index=True,
            )
            all_rej.to_parquet(root / "rejected_prices.parquet", index=False)
        if ohlcv_df.empty or vnindex_df.empty or sessions_df.empty:
            raise RuntimeError("Incomplete market bar batch. Inspect rejected_prices.parquet.")
        if errors:
            raise RuntimeError("Partial market bar batch. Inspect rejected_prices.parquet.")

        rep_eq = stage(ohlcv_df, root, "ohlcv_long", "available_at", as_of=end)
        rep_ix = stage(vnindex_df, root, "vnindex", "available_at", as_of=end)
        rep_ss = stage(sessions_df, root, "sessions", "announced_at", as_of=end)
        return {"ohlcv_long": rep_eq, "vnindex": rep_ix, "sessions": rep_ss}

    if job == "fundamentals":
        from src.data.fundamentals import (
            fetch_raw_financials,
            fetch_vci_financials,
            normalize_banking_statements,
            standardize_statements_to_long,
        )

        use_vci = fundamentals_source.lower() == "vci"
        if not use_vci and fundamentals_source.lower() == "auto":
            try:
                prov = resolve_provider("fundamentals", cfg["data"]["prices_source"])[0]
            except RuntimeError:
                use_vci = "vci" in [s.lower() for s in cfg["data"].get("fallback_sources", [])]
                if not use_vci:
                    raise
                prov = "vci"
        else:
            prov = "vci" if use_vci else resolve_provider("fundamentals", fundamentals_source)[0]

        limits = cfg["leakage_control"]
        disc_df = _load_staged_disclosures(disclosures_dir or root)
        frames = []
        errors = []
        for ticker in tickers:
            try:
                for period in ("quarter", "year"):
                    raw_dict = (
                        fetch_vci_financials(ticker, period, min_year=start.year, max_year=end.year)
                        if use_vci
                        else fetch_raw_financials(ticker, period)
                    )
                    for kind, raw in raw_dict.items():
                        if raw is None or raw.empty:
                            errors.append(dict(ticker=ticker, reason=f"empty_{kind}_{period}"))
                            continue
                        raw.to_parquet(root / f"raw_{ticker}_{period}_{kind}.parquet", index=False)
                        long_df = standardize_statements_to_long(
                            ticker,
                            raw,
                            kind,
                            limits["fundamentals_delay_days_quarter"],
                            limits["fundamentals_delay_days_annual"],
                        )
                        norm_df = normalize_banking_statements(
                            long_df,
                            as_of=end,
                            disclosures_df=disc_df,
                            delay_quarter=limits["fundamentals_delay_days_quarter"],
                            delay_annual=limits["fundamentals_delay_days_annual"],
                            source="vci_iq_insight" if use_vci else f"vnstock:{prov}",
                            run_id=root.name,
                        )
                        if not norm_df.empty:
                            frames.append(norm_df)
            except Exception as exc:
                errors.append(dict(ticker=ticker, reason=f"{type(exc).__name__}: {exc}"))

        if errors:
            pd.DataFrame(errors).to_parquet(root / "rejected_fundamentals.parquet", index=False)
        if not frames:
            raise RuntimeError("No verified fundamentals batch. Inspect rejected_fundamentals.parquet.")
        report = stage(pd.concat(frames, ignore_index=True), root, "fundamentals", "available_date", as_of=end)
        if errors:
            raise RuntimeError("Partial fundamentals batch. Inspect rejected_fundamentals.parquet.")
        return report

    if job == "events":
        from src.data.events import (
            fetch_raw_events,
            reconcile_events_with_disclosures,
            standardize_corporate_events,
        )

        disc_df = _load_staged_disclosures(disclosures_dir or root)
        if disc_df is None or disc_df.empty:
            raise RuntimeError(
                "Events reconciliation requires staged official HOSE disclosures "
                "(pass --disclosures-dir pointing to a staged disclosures run)."
            )

        provider_frames = []
        provider_errors = []
        try:
            prov = resolve_provider("events", cfg["data"]["prices_source"])[0]
            for ticker in tickers:
                raw = fetch_raw_events(ticker, source=prov, **dates)
                if raw is not None and not raw.empty:
                    provider_frames.append(standardize_corporate_events(raw, ticker))
        except RuntimeError as exc:
            # Provider attributes are optional enrichment; official HOSE disclosures remain authoritative.
            provider_errors.append(dict(ticker="ALL", event_type="provider_unavailable", ex_date=None, reason=str(exc)))

        prov_all = pd.concat(provider_frames, ignore_index=True) if provider_frames else pd.DataFrame()
        acc_events, rej_events = reconcile_events_with_disclosures(
            prov_all,
            disc_df,
            as_of=end,
            run_id=root.name,
        )
        if provider_errors:
            rej_events = pd.concat([rej_events, pd.DataFrame(provider_errors)], ignore_index=True)
        if not rej_events.empty:
            rej_events.to_parquet(root / "rejected_events.parquet", index=False)
        if acc_events.empty:
            raise RuntimeError("No reconciled corporate events found.")
        return stage(acc_events, root, "corporate_events", "announced_at", as_of=end)

    raise ValueError(f"Unsupported Phase 02 job: {job}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "job",
        choices=["prices", "fundamentals", "events", "news", "disclosures", "promote"],
    )
    parser.add_argument("--as-of", required=True)
    parser.add_argument("--staging-dir", type=Path, default=None)
    parser.add_argument("--hose-snapshot", default=None)
    parser.add_argument("--offline-hose", action="store_true")
    parser.add_argument("--disclosures-dir", type=Path, default=None)
    parser.add_argument("--fundamentals-source", default="auto")
    parser.add_argument("--news-sources", default="cafef")
    parser.add_argument("--tables", default=None, help="Comma-separated table names for promote")
    args = parser.parse_args()
    tables_arg = [t.strip() for t in args.tables.split(",") if t.strip()] if args.tables else None
    print(
        run(
            args.job,
            as_of=args.as_of,
            staging_dir=args.staging_dir,
            hose_snapshot=args.hose_snapshot,
            offline_hose=args.offline_hose,
            disclosures_dir=args.disclosures_dir,
            fundamentals_source=args.fundamentals_source,
            news_sources=args.news_sources,
            tables_to_promote=tables_arg,
        )
    )
