"""Versioned staging, HOSE eligibility, session-calendar builder, and controlled promotion."""
from __future__ import annotations

from datetime import date
from hashlib import sha256
import json
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from src.utils.assert_no_future import assert_no_future
from src.utils.config import load_research_config
from src.utils.paths import PROCESSED_DATA_DIR

ZONE = "Asia/Ho_Chi_Minh"
HOSE_CLOSE_OFFSET = pd.Timedelta(hours=15)  # Official HOSE ATC session close 15:00 ICT

# Verified first HOSE trading dates for tickers that transferred during 2020-2026.
# VCB (2009), CTG (2009), MBB (2011), BID (2014), VPB (2017), TCB (2018) were already on HOSE before 2020-01-01.
# ACB transferred from HNX and commenced trading on HOSE on 2020-12-09.
HOSE_LISTING_DATES: Mapping[str, date] = {
    "ACB": date(2020, 12, 9),
}


def window(as_of):
    dates = load_research_config()["dates"]["splits"]
    start = pd.Timestamp(dates["train"]["start"], tz=ZONE)
    limit = pd.Timestamp(dates["test"]["start"], tz=ZONE)
    cutoff = pd.Timestamp(as_of)
    if cutoff.tz is None or not start <= cutoff < limit:
        raise ValueError("Timezone required. Test remains locked.")
    return start, cutoff.tz_convert(ZONE)


def eligible(frame, column, *, as_of):
    start, end = window(as_of)
    values = frame[column]
    if values.isna().any() or not isinstance(values.dtype, pd.DatetimeTZDtype):
        raise ValueError("Unverified evidence time")
    df = frame.loc[values.between(start, end)].copy()
    df[column] = df[column].dt.tz_convert(ZONE)
    df = df.sort_values(column, kind="stable")
    assert_no_future(df, as_of=end, date_col=column)
    return df


def stage(frame, directory, name, column, *, as_of):
    """Write chronological candidate partitions and an integrity manifest."""
    df = eligible(frame, column, as_of=as_of)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    stats = {}
    for split, bounds in load_research_config()["dates"]["splits"].items():
        if bounds.get("locked"):
            stats[split] = {"status": "locked"}
            continue
        lo = pd.Timestamp(bounds["start"], tz=ZONE)
        hi = pd.Timestamp(bounds["end"], tz=ZONE) + pd.Timedelta(days=1)
        part = df[df[column].between(lo, hi, inclusive="left")]
        path = directory / f"{name}_{split}.parquet"
        part.to_parquet(path, index=False)
        stats[split] = dict(
            rows=len(part),
            sha256=sha256(path.read_bytes()).hexdigest(),
            first=str(part[column].min()) if len(part) else None,
            last=str(part[column].max()) if len(part) else None,
        )
    report = dict(status="candidates_only", as_of=str(as_of), guard=column, splits=stats)
    (directory / f"{name}.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    return report


def normalize_market_bars(
    raw_frames: Mapping[str, pd.DataFrame],
    *,
    benchmark: str = "VNINDEX",
    source: str = "vnstock",
    run_id: str = "phase02",
    as_of,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Standardize raw ticker + benchmark bars into Phase 01/03/05 contract tables.

    Returns:
        (ohlcv_long, vnindex, sessions, rejected_bars)
    """
    start, end = window(as_of)
    ingested_at = min(pd.Timestamp.now(tz=ZONE), end)
    equity_rows = []
    index_rows = []
    rejected = []

    for ticker, raw in raw_frames.items():
        if raw is None or raw.empty:
            rejected.append(dict(ticker=ticker, trade_date=None, reason="empty_frame"))
            continue

        df = raw.copy()
        lower_map = {c: str(c).strip().lower() for c in df.columns}
        date_col = next((c for c, lc in lower_map.items() if lc in ("trade_date", "date", "time")), None)
        if date_col is None:
            rejected.append(dict(ticker=ticker, trade_date=None, reason="missing_date_column"))
            continue

        col_lookup = {}
        for target in ("open", "high", "low", "close", "volume", "adj_close", "adj close"):
            match = next((c for c, lc in lower_map.items() if lc == target), None)
            if match is not None:
                col_lookup[target.replace(" ", "_")] = match

        if not {"open", "high", "low", "close"} <= set(col_lookup):
            rejected.append(dict(ticker=ticker, trade_date=None, reason="missing_ohlc_columns"))
            continue

        is_bench = ticker == benchmark
        min_hose_date = HOSE_LISTING_DATES.get(ticker)

        seen_dates = set()
        for _, r in df.iterrows():
            ts = pd.to_datetime(r[date_col], errors="coerce")
            if pd.isna(ts):
                rejected.append(dict(ticker=ticker, trade_date=None, reason="invalid_trade_date"))
                continue
            if ts.tzinfo is not None:
                ts = ts.tz_convert(ZONE)
            t_date = ts.date()

            if not is_bench and min_hose_date is not None and t_date < min_hose_date:
                rejected.append(dict(ticker=ticker, trade_date=str(t_date), reason="pre_hose_listing"))
                continue

            session_close = pd.Timestamp(t_date, tz=ZONE) + HOSE_CLOSE_OFFSET
            if not (start <= session_close <= end):
                continue

            if t_date in seen_dates:
                rejected.append(dict(ticker=ticker, trade_date=str(t_date), reason="duplicate_trade_date"))
                continue

            try:
                o = float(r[col_lookup["open"]])
                h = float(r[col_lookup["high"]])
                l = float(r[col_lookup["low"]])
                c = float(r[col_lookup["close"]])
                vol_raw = r[col_lookup["volume"]] if "volume" in col_lookup else (np.nan if is_bench else -1.0)
                v = float(vol_raw) if not pd.isna(vol_raw) else (0.0 if is_bench else np.nan)
            except (TypeError, ValueError):
                rejected.append(dict(ticker=ticker, trade_date=str(t_date), reason="non_numeric_bar"))
                continue

            if not np.isfinite([o, h, l, c]).all() or min(o, h, l, c) <= 0:
                rejected.append(dict(ticker=ticker, trade_date=str(t_date), reason="nonpositive_or_nonfinite_price"))
                continue
            if l > min(o, c) or h < max(o, c) or l > h:
                rejected.append(dict(ticker=ticker, trade_date=str(t_date), reason="ohlc_envelope_violation"))
                continue
            if not is_bench and (not np.isfinite(v) or v < 0):
                rejected.append(dict(ticker=ticker, trade_date=str(t_date), reason="invalid_volume"))
                continue

            adj_val = float("nan")
            if "adj_close" in col_lookup and not pd.isna(r[col_lookup["adj_close"]]):
                try:
                    cand_adj = float(r[col_lookup["adj_close"]])
                    if np.isfinite(cand_adj) and cand_adj > 0:
                        adj_val = cand_adj
                except (TypeError, ValueError):
                    pass

            seen_dates.add(t_date)
            payload_sig = f"{source}|{ticker}|{t_date}|{o:.6f}|{h:.6f}|{l:.6f}|{c:.6f}|{v}"
            digest = sha256(payload_sig.encode("utf8")).hexdigest()
            rec = dict(
                ticker=ticker,
                trade_date=pd.Timestamp(t_date),
                open=o,
                high=h,
                low=l,
                close=c,
                volume=int(round(v)) if np.isfinite(v) else 0,
                price_unit="index_points" if is_bench else "thousand_VND",
                adjustment_basis="provider_verified" if np.isfinite(adj_val) else "unverified_raw",
                adj_close=adj_val,
                session_close=session_close,
                available_at=session_close,
                source=source,
                source_url=f"vnstock://{source}/{ticker}",
                source_id=f"{ticker}_{t_date}",
                raw_sha256=digest,
                version=digest[:16],
                ingested_at=ingested_at,
                run_id=run_id,
            )
            if is_bench:
                index_rows.append(rec)
            else:
                equity_rows.append(rec)

    vnindex_df = pd.DataFrame(index_rows)
    ohlcv_df = pd.DataFrame(equity_rows)
    rejected_df = pd.DataFrame(rejected, columns=["ticker", "trade_date", "reason"])

    if not vnindex_df.empty:
        vnindex_df = vnindex_df.sort_values(["ticker", "trade_date"], kind="stable").reset_index(drop=True)
        assert_no_future(vnindex_df, as_of=end, date_col="available_at")
    if not ohlcv_df.empty:
        ohlcv_df = ohlcv_df.sort_values(["ticker", "trade_date"], kind="stable").reset_index(drop=True)
        assert_no_future(ohlcv_df, as_of=end, date_col="available_at")

    # Build exchange sessions calendar aligned strictly to benchmark trading dates
    session_rows = []
    if not vnindex_df.empty:
        for row in vnindex_df.itertuples():
            sig = f"session|HOSE|{row.trade_date.date()}|{row.session_close.isoformat()}"
            s_hash = sha256(sig.encode("utf8")).hexdigest()
            session_rows.append(
                dict(
                    ticker=benchmark,
                    trade_date=row.trade_date,
                    exchange="HOSE",
                    status="settled",
                    session_close=row.session_close,
                    announced_at=row.session_close,
                    source=source,
                    source_url=f"vnstock://{source}/{benchmark}",
                    source_id=f"HOSE_{row.trade_date.date()}",
                    raw_sha256=s_hash,
                    version=s_hash[:16],
                    ingested_at=ingested_at,
                    run_id=run_id,
                )
            )
    sessions_df = pd.DataFrame(session_rows)
    if not sessions_df.empty:
        assert_no_future(sessions_df, as_of=end, date_col="announced_at")

    return ohlcv_df, vnindex_df, sessions_df, rejected_df


def promote_staged_tables(
    staging_dir: Path,
    tables: Mapping[str, str],
    *,
    as_of,
    processed_dir: Optional[Path] = None,
) -> Dict[str, Dict[str, object]]:
    """Promote verified staged split parquets into data/processed/<split>/<name>.parquet.

    Never writes to locked splits (e.g. test 2026-01-01..2026-09-30).
    Args:
        staging_dir: Directory holding `<name>_<split>.parquet` and `<name>.json`.
        tables: Mapping of `{table_name: guard_column}`.
        as_of: Timezone-aware cutoff strictly before Test split.
        processed_dir: Target root directory (defaults to PROCESSED_DATA_DIR).
    """
    _, end = window(as_of)
    staging_dir = Path(staging_dir)
    target_root = Path(processed_dir) if processed_dir is not None else PROCESSED_DATA_DIR
    cfg = load_research_config()
    splits_cfg = cfg["dates"]["splits"]

    promoted_manifest: Dict[str, Dict[str, object]] = {}
    for name, guard_col in tables.items():
        meta_path = staging_dir / f"{name}.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Missing staging manifest for '{name}': {meta_path}")
        meta = json.loads(meta_path.read_text(encoding="utf8"))
        if meta.get("guard") != guard_col:
            raise ValueError(f"Guard column mismatch for '{name}': {meta.get('guard')} != {guard_col}")

        table_stats: Dict[str, object] = {}
        for split, bounds in splits_cfg.items():
            if bounds.get("locked"):
                table_stats[split] = {"status": "locked"}
                continue
            src_parquet = staging_dir / f"{name}_{split}.parquet"
            if not src_parquet.is_file():
                raise FileNotFoundError(f"Missing staged partition: {src_parquet}")
            actual_hash = sha256(src_parquet.read_bytes()).hexdigest()
            expected_hash = meta["splits"][split]["sha256"]
            if actual_hash != expected_hash:
                raise ValueError(f"Checksum mismatch on {src_parquet}")

            df = pd.read_parquet(src_parquet)
            if not df.empty:
                df = eligible(df, guard_col, as_of=end)
                lo = pd.Timestamp(bounds["start"], tz=ZONE)
                hi = pd.Timestamp(bounds["end"], tz=ZONE) + pd.Timedelta(days=1)
                if not df[guard_col].between(lo, hi, inclusive="left").all():
                    raise ValueError(f"Split boundary violation in {name}_{split}")

            dst_dir = target_root / split
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst_parquet = dst_dir / f"{name}.parquet"
            df.to_parquet(dst_parquet, index=False)
            table_stats[split] = dict(
                rows=len(df),
                sha256=sha256(dst_parquet.read_bytes()).hexdigest(),
                path=str(dst_parquet.relative_to(target_root)),
            )
        promoted_manifest[name] = table_stats

    target_root.mkdir(parents=True, exist_ok=True)
    summary = dict(
        status="promoted_train_validation_only",
        test_locked=bool(splits_cfg.get("test", {}).get("locked", True)),
        as_of=end.isoformat(),
        staging_dir=str(staging_dir),
        tables=promoted_manifest,
    )
    (target_root / "phase02_manifest.json").write_text(
        json.dumps(summary, indent=2), encoding="utf8"
    )
    return summary
