"""Independent 5-pillar verification audit for the 8,480 DEC-003 train labels (2020-2024).

Preserves DEC-003 unchanged (h=5 trading sessions, UP > +0.015, DOWN < -0.015, SIDEWAYS inclusive)
and strictly excludes locked test split (2026-01-01..2026-09-30).
"""
from __future__ import annotations

import argparse
from decimal import Decimal
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from src.data.phase02 import ZONE
from src.features.pipeline import targets, verify_tau
from src.utils.config import load_research_config
from src.utils.paths import ROOT_DIR

VCI_CHART_URL = "https://trading.vietcap.com.vn/api/chart/OHLCChart/gap-chart"
VCI_HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Origin": "https://trading.vietcap.com.vn",
    "Referer": "https://trading.vietcap.com.vn/",
}


def fetch_vci_train_benchmark(
    tickers: list[str],
    cache_path: Path,
    *,
    force: bool = False,
) -> pd.DataFrame:
    """Fetch independent VCI daily OHLCV for train window (2020-01-01..2024-12-31) and cache locally."""
    if cache_path.exists() and not force:
        return pd.read_parquet(cache_path)

    rows: list[dict[str, Any]] = []
    # 2025-01-01 00:00:00 UTC = 1735689600 (strictly excludes 2025/2026)
    to_ts = int(pd.Timestamp("2025-01-01T00:00:00Z").timestamp())
    for sym in tickers:
        resp = requests.post(
            VCI_CHART_URL,
            json={"timeFrame": "ONE_DAY", "symbols": [sym], "to": to_ts, "countBack": 1400},
            headers=VCI_HEADERS,
            timeout=20,
        )
        resp.raise_for_status()
        payload = resp.json()
        if not payload or not isinstance(payload, list):
            raise ValueError(f"Empty VCI chart response for {sym}")
        item = payload[0]
        times = pd.to_datetime([int(x) for x in item["t"]], unit="s", utc=True).tz_convert(ZONE)
        for dt, o, h, l, c, v in zip(times, item["o"], item["h"], item["l"], item["c"], item["v"]):
            d_naive = pd.Timestamp(dt.date())
            if pd.Timestamp("2020-01-01") <= d_naive <= pd.Timestamp("2024-12-31"):
                rows.append({
                    "ticker": sym,
                    "trade_date": d_naive,
                    "vci_open": float(o),
                    "vci_high": float(h),
                    "vci_low": float(l),
                    "vci_close": float(c),
                    "vci_volume": float(v),
                })

    df = pd.DataFrame(rows).drop_duplicates(["ticker", "trade_date"]).sort_values(["ticker", "trade_date"])
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache_path, index=False)
    return df


def compute_dec003_labels_independent(
    bars: pd.DataFrame,
    sessions: pd.DataFrame,
    *,
    price_col: str = "close",
    h: int = 5,
    tau: Decimal = Decimal("0.015"),
) -> pd.DataFrame:
    """Independent from-scratch DEC-003 label reconstruction strictly within 2020-01-01..2024-12-31."""
    cal_dates = sorted(pd.to_datetime(sessions["trade_date"]).dt.normalize().unique())
    date_to_idx = {d: i for i, d in enumerate(cal_dates)}
    rows = []
    for ticker, grp in bars.groupby("ticker"):
        g = grp.copy()
        g["trade_date"] = pd.to_datetime(g["trade_date"]).dt.normalize()
        g = g.sort_values("trade_date").set_index("trade_date").reindex(cal_dates)
        for i in range(len(cal_dates) - h):
            d0, d1 = cal_dates[i], cal_dates[i + h]
            p0, p1 = g.loc[d0, price_col], g.loc[d1, price_col]
            if pd.isna(p0) or pd.isna(p1):
                continue
            ret = Decimal(str(float(p1))) / Decimal(str(float(p0))) - Decimal("1")
            label = "UP" if ret > tau else "DOWN" if ret < -tau else "SIDEWAYS"
            rows.append({
                "ticker": ticker,
                "trade_date": d0,
                "target_date": d1,
                "session_gap": date_to_idx[d1] - date_to_idx[d0],
                "calendar_days": int((d1 - d0).days),
                "close_t": float(p0),
                "close_th": float(p1),
                "ret_5": float(ret),
                "label": label,
            })
    return pd.DataFrame(rows)


def run_audit(
    *,
    root: Path = ROOT_DIR,
    fetch_vci: bool = False,
) -> dict[str, Any]:
    cfg = load_research_config()
    h = int(cfg["task"]["horizon_h_trading_days"])
    tau = Decimal(str(cfg["task"]["sideways_threshold_tau"]))
    tickers = cfg["tickers"]["state_owned"] + cfg["tickers"]["private"]
    benchmark = cfg["tickers"]["benchmark"]
    train_cutoff = cfg["dates"]["splits"]["train"]["end"] + "T23:59:59+07:00"

    train_dir = root / cfg["data"]["processed_dir"] / "train"
    interim_dir = root / cfg["data"]["interim_dir"] / "phase02" / "prod_2020_2025"
    out_dir = root / "outputs" / "tables" / "audit"
    out_dir.mkdir(parents=True, exist_ok=True)

    bars = pd.read_parquet(train_dir / "ohlcv_long.parquet")
    vni = pd.read_parquet(train_dir / "vnindex.parquet")
    sessions = pd.read_parquet(train_dir / "sessions.parquet")
    fundamentals = pd.read_parquet(train_dir / "fundamentals.parquet")
    disclosures = pd.read_parquet(train_dir / "disclosures.parquet")
    events = pd.read_parquet(train_dir / "corporate_events.parquet")
    news = pd.read_parquet(train_dir / "news.parquet")

    # ------------------------------------------------------------------
    # PILLAR 2: Trading Calendar & Label Synchronization (DEC-003 intact)
    # ------------------------------------------------------------------
    pipe_labels = targets(bars, sessions, as_of=train_cutoff)
    pipe_counts = verify_tau(bars, sessions, as_of=train_cutoff).to_dict()
    indep_labels = compute_dec003_labels_independent(bars, sessions, price_col="close", h=h, tau=tau)

    merged_lbl = pipe_labels.assign(
        trade_date=pd.to_datetime(pipe_labels["trade_date"]).dt.normalize()
    ).merge(indep_labels, on=["ticker", "trade_date"], suffixes=("_pipe", "_indep"), how="outer")
    exact_repro_match = bool(
        len(merged_lbl) == len(pipe_labels) == len(indep_labels)
        and (merged_lbl["label_pipe"] == merged_lbl["label_indep"]).all()
    )

    sess_dates = set(pd.to_datetime(sessions["trade_date"]).dt.normalize())
    vni_dates = set(pd.to_datetime(vni["trade_date"]).dt.normalize())
    weekend_sessions = int(pd.to_datetime(sessions["trade_date"]).dt.day_of_week.isin([5, 6]).sum())
    non_15h_avail = int(
        (pd.to_datetime(bars["available_at"]).dt.strftime("%H:%M:%S") != "15:00:00").sum()
    )
    avail_vs_sess_close_mismatch = int(
        (pd.to_datetime(bars["available_at"]) != pd.to_datetime(bars["session_close"])).sum()
    )
    cross_boundary = int(
        (pd.to_datetime(pipe_labels["observed_at"]) > pd.Timestamp(train_cutoff)).sum()
    )

    # Account for excluded rows (8,515 - 8,480 = 35 trailing sessions)
    bars_key = set(zip(bars["ticker"], pd.to_datetime(bars["trade_date"]).dt.normalize()))
    lbl_key = set(zip(indep_labels["ticker"], indep_labels["trade_date"]))
    excluded_bar_keys = sorted(bars_key - lbl_key)
    excluded_by_ticker = pd.Series([k[0] for k in excluded_bar_keys]).value_counts().to_dict()

    near_boundary_001 = int((indep_labels["ret_5"].abs() - float(tau)).abs().le(0.001).sum())
    near_boundary_0005 = int((indep_labels["ret_5"].abs() - float(tau)).abs().le(0.0005).sum())

    pillar2 = {
        "train_ohlcv_rows": int(len(bars)),
        "train_label_rows": int(len(pipe_labels)),
        "excluded_trailing_rows": int(len(excluded_bar_keys)),
        "excluded_by_ticker": excluded_by_ticker,
        "dec003_counts": {k: int(v) for k, v in pipe_counts.items()},
        "independent_reconstruction_100pct_match": exact_repro_match,
        "sessions_count": int(len(sess_dates)),
        "vnindex_count": int(len(vni_dates)),
        "sessions_equals_vnindex_dates": sess_dates == vni_dates,
        "weekend_sessions": weekend_sessions,
        "cross_split_labels": cross_boundary,
        "all_labels_exact_5_sessions": bool((indep_labels["session_gap"] == h).all()),
        "calendar_days_span_min": int(indep_labels["calendar_days"].min()),
        "calendar_days_span_median": int(indep_labels["calendar_days"].median()),
        "calendar_days_span_max": int(indep_labels["calendar_days"].max()),
        "non_15h_available_at": non_15h_avail,
        "available_at_ne_session_close": avail_vs_sess_close_mismatch,
        "labels_within_10bps_of_tau": near_boundary_001,
        "labels_within_5bps_of_tau": near_boundary_0005,
    }

    # ------------------------------------------------------------------
    # PILLAR 1 & 3: Historical Price Accuracy, Adjustment & VCI Cross-Check
    # ------------------------------------------------------------------
    bars_s = bars.sort_values(["ticker", "trade_date"]).copy()
    bars_s["trade_date_norm"] = pd.to_datetime(bars_s["trade_date"]).dt.normalize()
    bars_s["ret1_kbs"] = bars_s.groupby("ticker")["close"].pct_change()
    hose_band_gt_705 = int((bars_s["ret1_kbs"].abs() > 0.0705).sum())
    nonpositive_price = int((bars_s[["open", "high", "low", "close"]] <= 0).any(axis=1).sum())
    ohlc_bound_err = int(
        (
            (bars_s["high"] < bars_s["low"])
            | (bars_s["open"] > bars_s["high"])
            | (bars_s["open"] < bars_s["low"])
            | (bars_s["close"] > bars_s["high"])
            | (bars_s["close"] < bars_s["low"])
        ).sum()
    )
    zero_vol = int((bars_s["volume"] <= 0).sum())

    vci_cache = root / "data" / "interim" / "audit" / "vci_cross_check_2020_2024.parquet"
    vci_summary: dict[str, Any] = {"available": False}
    per_ticker_comp_rows: list[dict[str, Any]] = []
    discrepancy_rows: list[dict[str, Any]] = []
    label_diff_rows: list[dict[str, Any]] = []

    if fetch_vci or vci_cache.exists():
        vci_df = fetch_vci_train_benchmark(tickers + [benchmark], vci_cache, force=fetch_vci)
        vci_eq = vci_df[vci_df["ticker"].isin(tickers)].copy()
        vci_vni = vci_df[vci_df["ticker"] == benchmark].copy()

        # Respect ACB HOSE listing date 2020-12-09 for apples-to-apples comparison
        vci_eq = vci_eq[~((vci_eq["ticker"] == "ACB") & (vci_eq["trade_date"] < pd.Timestamp("2020-12-09")))]

        comp = bars_s.merge(
            vci_eq,
            left_on=["ticker", "trade_date_norm"],
            right_on=["ticker", "trade_date"],
            how="outer",
            suffixes=("_kbs", "_vci"),
        )
        comp = comp.sort_values(["ticker", "trade_date_norm"])
        comp["ret1_vci"] = comp.groupby("ticker")["vci_close"].pct_change()
        comp["ret1_diff"] = comp["ret1_kbs"] - comp["ret1_vci"]
        # Normalize price units (KBS is thousand_VND, VCI is VND -> multiply KBS by 1000)
        comp["price_ratio_kbs1000_over_vci"] = (comp["close"] * 1000.0) / comp["vci_close"]

        matched = comp.dropna(subset=["close", "vci_close"]).copy()
        kbs_only = comp[comp["close"].notna() & comp["vci_close"].isna()]
        vci_only = comp[comp["close"].isna() & comp["vci_close"].notna()]

        for tk, g in matched.groupby("ticker"):
            r_valid = g.dropna(subset=["ret1_kbs", "ret1_vci"])
            corr = float(r_valid["ret1_kbs"].corr(r_valid["ret1_vci"]))
            abs_diff = r_valid["ret1_diff"].abs()
            ratio = g["price_ratio_kbs1000_over_vci"]
            # Check step changes in price ratio (>0.5% day-over-day shift indicates different adjustment factor)
            ratio_chg = ratio.pct_change().abs()
            step_shifts = int((ratio_chg > 0.005).sum())
            per_ticker_comp_rows.append({
                "ticker": tk,
                "matched_bars": int(len(g)),
                "kbs_only_bars": int((kbs_only["ticker"] == tk).sum()),
                "vci_only_bars": int((vci_only["ticker"] == tk).sum()),
                "ret1_corr": round(corr, 6),
                "ret1_median_abs_diff_bps": round(float(abs_diff.median() * 1e4), 3),
                "ret1_p99_abs_diff_bps": round(float(abs_diff.quantile(0.99) * 1e4), 3),
                "ret1_max_abs_diff_pct": round(float(abs_diff.max() * 100), 4),
                "days_ret1_diff_gt_50bps": int((abs_diff > 0.005).sum()),
                "ratio_min": round(float(ratio.min()), 4),
                "ratio_median": round(float(ratio.median()), 4),
                "ratio_max": round(float(ratio.max()), 4),
                "ratio_step_shifts_gt_50bps": step_shifts,
            })

        # Flag every day where |ret1_kbs - ret1_vci| > 0.5% (50 bps)
        big_diff = matched[matched["ret1_diff"].abs() > 0.005]
        for r in big_diff.itertuples():
            discrepancy_rows.append({
                "ticker": r.ticker,
                "trade_date": str(r.trade_date_norm.date()),
                "close_kbs_kVND": round(float(r.close), 4),
                "close_vci_VND": round(float(r.vci_close), 2),
                "ret1_kbs_pct": round(float(r.ret1_kbs * 100), 4),
                "ret1_vci_pct": round(float(r.ret1_vci * 100), 4),
                "diff_pct": round(float(r.ret1_diff * 100), 4),
                "ratio_kbs1000_over_vci": round(float(r.price_ratio_kbs1000_over_vci), 4),
            })

        # Recompute DEC-003 labels independently from VCI close prices!
        vci_labels = compute_dec003_labels_independent(
            vci_eq, sessions, price_col="vci_close", h=h, tau=tau
        )
        lbl_comp = indep_labels.merge(
            vci_labels, on=["ticker", "trade_date"], suffixes=("_kbs", "_vci"), how="inner"
        )
        lbl_comp["ret5_diff"] = lbl_comp["ret_5_kbs"] - lbl_comp["ret_5_vci"]
        agree = (lbl_comp["label_kbs"] == lbl_comp["label_vci"])
        disagree_df = lbl_comp[~agree].copy()
        for r in disagree_df.itertuples():
            label_diff_rows.append({
                "ticker": r.ticker,
                "trade_date": str(r.trade_date.date()),
                "target_date": str(r.target_date_kbs.date()),
                "ret5_kbs_pct": round(float(r.ret_5_kbs * 100), 4),
                "ret5_vci_pct": round(float(r.ret_5_vci * 100), 4),
                "ret5_diff_pct": round(float(r.ret5_diff * 100), 4),
                "label_kbs": r.label_kbs,
                "label_vci": r.label_vci,
            })

        # VNINDEX comparison
        vni_s = vni.assign(trade_date_norm=pd.to_datetime(vni["trade_date"]).dt.normalize()).sort_values("trade_date_norm")
        vni_comp = vni_s.merge(vci_vni, left_on="trade_date_norm", right_on="trade_date", how="outer")
        vni_m = vni_comp.dropna(subset=["close", "vci_close"]).copy()
        vni_m["r_kbs"] = vni_m["close"].pct_change()
        vni_m["r_vci"] = vni_m["vci_close"].pct_change()
        vni_corr = float(vni_m["r_kbs"].corr(vni_m["r_vci"]))
        vni_max_diff_pct = float(((vni_m["close"] - vni_m["vci_close"]).abs() / vni_m["vci_close"]).max() * 100)

        vci_summary = {
            "available": True,
            "matched_equity_bars": int(len(matched)),
            "kbs_only_equity_bars": int(len(kbs_only)),
            "vci_only_equity_bars": int(len(vci_only)),
            "overall_ret1_corr": round(float(matched["ret1_kbs"].corr(matched["ret1_vci"])), 6),
            "days_ret1_diff_gt_50bps": int(len(discrepancy_rows)),
            "compared_dec003_labels": int(len(lbl_comp)),
            "dec003_exact_label_agreement_count": int(agree.sum()),
            "dec003_exact_label_agreement_pct": round(float(agree.mean() * 100), 4),
            "dec003_label_disagreements": int(len(disagree_df)),
            "dec003_vci_counts": vci_labels["label"].value_counts().to_dict(),
            "vnindex_matched_bars": int(len(vni_m)),
            "vnindex_kbs_only": int((vni_comp["close"].notna() & vni_comp["vci_close"].isna()).sum()),
            "vnindex_vci_only": int((vni_comp["close"].isna() & vni_comp["vci_close"].notna()).sum()),
            "vnindex_ret1_corr": round(vni_corr, 6),
            "vnindex_max_close_pct_diff": round(vni_max_diff_pct, 4),
        }

    pd.DataFrame(per_ticker_comp_rows).to_csv(out_dir / "pillar1_kbs_vs_vci_by_ticker.csv", index=False)
    pd.DataFrame(discrepancy_rows).to_csv(out_dir / "pillar1_daily_return_discrepancies.csv", index=False)
    pd.DataFrame(label_diff_rows).to_csv(out_dir / "pillar1_dec003_label_disagreements.csv", index=False)

    pillar1 = {
        "adjustment_basis_metadata": bars["adjustment_basis"].value_counts(dropna=False).to_dict(),
        "adj_close_non_null": int(bars["adj_close"].notna().sum()),
        "hose_daily_band_gt_705pct": hose_band_gt_705,
        "nonpositive_prices": nonpositive_price,
        "ohlc_bound_violations": ohlc_bound_err,
        "zero_volume_bars": zero_vol,
        "vci_cross_check": vci_summary,
    }

    # ------------------------------------------------------------------
    # PILLAR 4: Actual Disclosure / Availability Timestamps Audit
    # ------------------------------------------------------------------
    pe = pd.to_datetime(fundamentals["period_end"]).dt.tz_localize(ZONE)
    ad = pd.to_datetime(fundamentals["available_date"])
    fund_audit = fundamentals.copy()
    fund_audit["lag_days"] = (ad - pe).dt.total_seconds() / 86400.0
    avail_methods = fund_audit["availability_method"].value_counts(dropna=False).to_dict()

    # Inspect short-lag (<15 days) and negative-lag fundamentals joined with HOSE disclosure title
    disc_lookup = disclosures[["disclosure_id", "title", "category", "published_at"]].drop_duplicates("disclosure_id")
    short_fund = fund_audit[fund_audit["lag_days"] < 15.0].drop_duplicates(
        ["ticker", "period_end", "frequency", "available_date", "disclosure_id"]
    ).merge(disc_lookup, on="disclosure_id", how="left", suffixes=("", "_hose"))
    short_fund_out = short_fund[[
        "ticker", "period_end", "frequency", "available_date", "lag_days",
        "availability_method", "disclosure_id", "title"
    ]].sort_values("lag_days")
    short_fund_out.to_csv(out_dir / "pillar4_short_lag_fundamentals.csv", index=False, encoding="utf-8-sig")

    # Audit verified fundamental filings for title vs period mismatches
    ver_distinct = fund_audit[fund_audit["availability_method"] == "verified"].drop_duplicates(
        ["ticker", "period_end", "frequency", "available_date", "disclosure_id"]
    ).merge(disc_lookup, on="disclosure_id", how="left", suffixes=("", "_hose"))
    t_low = ver_distinct["title"].fillna("").str.lower()
    q1_matched_audited_annual = ver_distinct[
        (ver_distinct["frequency"] == "quarter")
        & ver_distinct["period_end"].astype(str).str.endswith("03-31")
        & t_low.str.contains("kiểm toán|kiem toan")
        & (~t_low.str.contains("quý 1|quy 1|q1"))
    ]
    annual_matched_q4_unaudited = ver_distinct[
        (ver_distinct["frequency"] == "annual")
        & t_low.str.contains("quý iv|quy iv|quý 4|quy 4|q4")
        & (~t_low.str.contains("kiểm toán|kiem toan"))
    ]
    pd.concat([
        q1_matched_audited_annual.assign(mismatch_type="q1_matched_prior_audited_annual"),
        annual_matched_q4_unaudited.assign(mismatch_type="annual_matched_unaudited_q4"),
    ], ignore_index=True)[[
        "mismatch_type", "ticker", "period_end", "frequency", "available_date", "lag_days", "disclosure_id", "title"
    ]].to_csv(out_dir / "pillar4_fundamental_title_mismatches.csv", index=False, encoding="utf-8-sig")

    disc_pub = pd.to_datetime(disclosures["published_at"])
    disc_midnight = int(((disc_pub.dt.hour == 0) & (disc_pub.dt.minute == 0) & (disc_pub.dt.second == 0)).sum())
    disc_intraday = int((disc_pub.dt.hour < 15).sum())
    disc_after_close = int((disc_pub.dt.hour >= 15).sum())
    attach_verified = int(
        disclosures["attachment_hashes"].apply(lambda x: len(x) > 0 if hasattr(x, "__len__") else False).sum()
    )

    news_pub = pd.to_datetime(news["published_at"])
    news_midnight = int(((news_pub.dt.hour == 0) & (news_pub.dt.minute == 0) & (news_pub.dt.second == 0)).sum())
    news_cr = pd.to_datetime(news["crawled_at"], utc=True).dt.tz_convert(ZONE)
    news_after_crawl = int((news_pub > news_cr).sum())

    pillar4 = {
        "fundamentals_total_rows": int(len(fund_audit)),
        "fundamentals_availability_methods": {str(k): int(v) for k, v in avail_methods.items()},
        "fundamentals_lag_days_min": round(float(fund_audit["lag_days"].min()), 2),
        "fundamentals_lag_days_p05": round(float(fund_audit["lag_days"].quantile(0.05)), 2),
        "fundamentals_lag_days_median": round(float(fund_audit["lag_days"].median()), 2),
        "fundamentals_lag_days_max": round(float(fund_audit["lag_days"].max()), 2),
        "fundamentals_negative_or_zero_lag_rows": int((fund_audit["lag_days"] <= 0).sum()),
        "fundamentals_short_lag_lt10d_rows": int((fund_audit["lag_days"] < 10.0).sum()),
        "fundamentals_short_lag_lt15d_distinct_filings": int(len(short_fund_out)),
        "fundamentals_verified_distinct_filings": int(len(ver_distinct)),
        "fundamentals_q1_matched_prior_audited_annual": int(len(q1_matched_audited_annual)),
        "fundamentals_annual_matched_unaudited_q4": int(len(annual_matched_q4_unaudited)),
        "disclosures_total": int(len(disclosures)),
        "disclosures_intraday_lt15h": disc_intraday,
        "disclosures_after_close_ge15h": disc_after_close,
        "disclosures_midnight_00_00_00": disc_midnight,
        "disclosures_verified_pdf_attachments": attach_verified,
        "news_total": int(len(news)),
        "news_midnight_00_00_00": news_midnight,
        "news_published_after_crawled": news_after_crawl,
    }

    # ------------------------------------------------------------------
    # PILLAR 3 & 5: Missing Sessions, Rejections & Corporate Actions Overlap
    # ------------------------------------------------------------------
    missing_session_rows = []
    for tk in tickers:
        tk_dates = set(bars_s.loc[bars_s["ticker"] == tk, "trade_date_norm"])
        expected = {d for d in sess_dates if not (tk == "ACB" and d < pd.Timestamp("2020-12-09"))}
        missing_in_elig = sorted(expected - tk_dates)
        extra = sorted(tk_dates - sess_dates)
        missing_session_rows.append({
            "ticker": tk,
            "expected_hose_sessions_2020_2024": len(expected),
            "observed_sessions": len(tk_dates),
            "missing_sessions_post_listing": len(missing_in_elig),
            "extra_non_calendar_sessions": len(extra),
            "pre_hose_excluded_sessions": len(sess_dates) - len(expected),
        })
    pd.DataFrame(missing_session_rows).to_csv(out_dir / "pillar5_missing_sessions.csv", index=False)

    # Check how many of the 8,480 label windows [trade_date, target_date] overlap corporate events
    ev_dates = events.copy()
    ev_dates["event_date"] = pd.to_datetime(ev_dates["announced_at"]).dt.tz_convert(ZONE).dt.tz_localize(None).dt.normalize()
    ev_by_tk = {
        tk: g[["event_date", "event_type"]].to_dict("records")
        for tk, g in ev_dates.groupby("ticker")
    }
    overlap_any = 0
    overlap_div_iss = 0
    for r in indep_labels.itertuples():
        evs = ev_by_tk.get(r.ticker, [])
        hit_any = False
        hit_ca = False
        for e in evs:
            if r.trade_date <= e["event_date"] <= r.target_date:
                hit_any = True
                if e["event_type"] in ("stock_dividend", "cash_dividend", "issuance"):
                    hit_ca = True
        if hit_any:
            overlap_any += 1
        if hit_ca:
            overlap_div_iss += 1

    # Inspect interim rejected files
    rejected_summary: dict[str, Any] = {}
    for rname in ["rejected_prices", "rejected_disclosures", "rejected_events", "rejected_news"]:
        rp = interim_dir / f"{rname}.parquet"
        if rp.exists():
            rdf = pd.read_parquet(rp)
            rejected_summary[rname] = {
                "rows": int(len(rdf)),
                "reasons": rdf["reason"].value_counts().to_dict() if "reason" in rdf.columns else {},
            }

    # Missing months in news
    ym_counts = news_pub.dt.strftime("%Y-%m").value_counts()
    all_yms = pd.period_range("2020-01", "2024-12", freq="M").strftime("%Y-%m")
    missing_news_months = [m for m in all_yms if m not in ym_counts.index]

    pillar5 = {
        "missing_sessions_post_listing_total": int(sum(r["missing_sessions_post_listing"] for r in missing_session_rows)),
        "acb_pre_hose_excluded_sessions": 235,
        "corporate_events_total_train": int(len(events)),
        "corporate_events_ex_date_non_null": int(events["ex_date"].notna().sum()),
        "corporate_events_by_type": events["event_type"].value_counts().to_dict(),
        "labels_overlapping_any_event_disclosure": overlap_any,
        "labels_overlapping_dividend_or_issuance_disclosure": overlap_div_iss,
        "missing_news_months_train": missing_news_months,
        "rejected_interim_audit": rejected_summary,
    }

    report = {
        "scope": "train (2020-01-01..2024-12-31), DEC-003 unchanged, test (2026) strictly locked",
        "pillar1_price_accuracy_and_adjustment": pillar1,
        "pillar2_calendar_and_label_sync": pillar2,
        "pillar4_disclosure_timestamps": pillar4,
        "pillar5_missing_sessions_and_corporate_actions": pillar5,
    }
    (out_dir / "independent_audit_summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch-vci", action="store_true", help="Fetch fresh VCI 2020-2024 cross-check benchmark")
    args = parser.parse_args()
    run_audit(fetch_vci=args.fetch_vci)
