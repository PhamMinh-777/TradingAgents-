"""Strictly point-in-time (as_of) context builders for Phase 04 specialist agents."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.data.phase02 import ZONE, eligible, window
from src.features.pipeline import FEATURES, banking, technical, transform
from src.utils.assert_no_future import assert_no_future


def _round_or_none(val: Any, digits: int = 4) -> float | None:
    if val is None or pd.isna(val):
        return None
    f = float(val)
    return None if not np.isfinite(f) else round(f, digits)


def build_technical_context(
    ticker: str,
    as_of: str | pd.Timestamp,
    bars: pd.DataFrame,
    sessions: pd.DataFrame,
    scaler_stats: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Build point-in-time technical evidence packet for `ticker` at `as_of`."""
    _, cutoff = window(as_of)
    sub_bars = eligible(bars[bars["ticker"] == ticker], "available_at", as_of=cutoff)
    if sub_bars.empty:
        ev_id = f"TECH:NONE:{ticker}:{cutoff.date().isoformat()}"
        payload = {
            "ticker": ticker,
            "as_of": cutoff.isoformat(),
            "status": "no_price_history",
            "allowed_evidence_ids": [ev_id],
        }
        return payload, [ev_id]

    assert_no_future(sub_bars, as_of=cutoff, date_col="available_at")
    tech = technical(sub_bars, sessions, as_of=cutoff)
    if tech.empty:
        ev_id = f"TECH:NONE:{ticker}:{cutoff.date().isoformat()}"
        return {
            "ticker": ticker,
            "as_of": cutoff.isoformat(),
            "status": "insufficient_sessions",
            "allowed_evidence_ids": [ev_id],
        }, [ev_id]

    tech = tech.sort_values("trade_date")
    latest_feat = tech.iloc[-1]
    z_scores: dict[str, float | None] = {}
    if scaler_stats is not None:
        scaled = transform(tech, scaler_stats, as_of=cutoff).sort_values("trade_date")
        latest_z = scaled.iloc[-1]
        z_scores = {f"z_{k}": _round_or_none(latest_z[k], 3) for k in FEATURES}

    recent_bars = sub_bars.sort_values("trade_date").tail(5)
    latest_bar = recent_bars.iloc[-1]
    latest_date = pd.Timestamp(latest_bar["trade_date"]).date().isoformat()
    ev_id = f"TECH:{ticker}:{latest_date}"

    recent_series = [
        {
            "trade_date": pd.Timestamp(r.trade_date).date().isoformat(),
            "close": _round_or_none(r.close, 2),
            "volume": int(r.volume) if pd.notna(r.volume) else 0,
        }
        for r in recent_bars.itertuples()
    ]

    payload = {
        "ticker": ticker,
        "as_of": cutoff.isoformat(),
        "latest_trade_date": latest_date,
        "latest_close": _round_or_none(latest_bar["close"], 2),
        "latest_volume": int(latest_bar["volume"]) if pd.notna(latest_bar["volume"]) else 0,
        "indicators": {
            "trend_20": _round_or_none(latest_feat["trend_20"], 4),
            "momentum_5": _round_or_none(latest_feat["momentum_5"], 4),
            "volatility_20": _round_or_none(latest_feat["volatility_20"], 4),
            "volume_relative_20": _round_or_none(latest_feat["volume_relative_20"], 3),
            **z_scores,
        },
        "recent_5_sessions": recent_series,
        "allowed_evidence_ids": [ev_id],
    }
    return payload, [ev_id]


def build_fundamental_context(
    ticker: str,
    as_of: str | pd.Timestamp,
    fundamentals: pd.DataFrame,
) -> tuple[dict[str, Any], list[str]]:
    """Build point-in-time fundamental evidence packet strictly filtered by available_date <= as_of."""
    _, cutoff = window(as_of)
    sub = eligible(fundamentals[fundamentals["ticker"] == ticker], "available_date", as_of=cutoff)
    if sub.empty:
        ev_id = f"FUND:NONE:{ticker}:{cutoff.date().isoformat()}"
        return {
            "ticker": ticker,
            "as_of": cutoff.isoformat(),
            "status": "no_available_filings",
            "ratios": [],
            "allowed_evidence_ids": [ev_id],
        }, [ev_id]

    assert_no_future(sub, as_of=cutoff, date_col="available_date")
    ratios_df = banking(sub, as_of=cutoff)
    if ratios_df.empty:
        ev_id = f"FUND:NONE:{ticker}:{cutoff.date().isoformat()}"
        return {
            "ticker": ticker,
            "as_of": cutoff.isoformat(),
            "status": "no_complete_balance_ratios",
            "ratios": [],
            "allowed_evidence_ids": [ev_id],
        }, [ev_id]

    ratios_df = ratios_df.sort_values(["period_end", "available_date"])
    recent_periods = sorted(ratios_df["period_end"].unique())[-2:]
    recent = ratios_df[ratios_df["period_end"].isin(recent_periods)]

    ratio_records = []
    allowed_ids: list[str] = []
    for row in recent.itertuples():
        period_str = str(row.period_end)[:10]
        ev_id = f"FUND:{row.source_id}:{period_str}"
        if ev_id not in allowed_ids:
            allowed_ids.append(ev_id)
        ratio_records.append({
            "evidence_id": ev_id,
            "period_end": period_str,
            "frequency": str(row.frequency),
            "ratio": str(row.ratio),
            "value": _round_or_none(row.value, 4),
            "available_date": pd.Timestamp(row.available_date).isoformat(),
        })

    payload = {
        "ticker": ticker,
        "as_of": cutoff.isoformat(),
        "latest_periods_ratios": ratio_records,
        "allowed_evidence_ids": allowed_ids,
    }
    return payload, allowed_ids


def _ticker_in_news_row(row: Any, ticker: str) -> bool:
    if hasattr(row, "ticker") and pd.notna(row.ticker) and str(row.ticker) == ticker:
        return True
    if hasattr(row, "tickers") and row.tickers is not None:
        vals = row.tickers
        if isinstance(vals, str):
            return ticker in [x.strip() for x in vals.split(",")]
        if hasattr(vals, "tolist"):
            vals = vals.tolist()
        if isinstance(vals, (list, tuple, set)):
            return ticker in vals
    return False


def build_news_disclosure_context(
    ticker: str,
    as_of: str | pd.Timestamp,
    disclosures: pd.DataFrame,
    news: pd.DataFrame,
    extracted_signals: pd.DataFrame | None = None,
    lookback_days: int = 30,
    max_disclosures: int = 5,
    max_news: int = 5,
) -> tuple[dict[str, Any], list[str]]:
    """Build point-in-time HOSE disclosure & news evidence packet for `ticker` at `as_of`."""
    _, cutoff = window(as_of)
    since = cutoff - pd.Timedelta(days=lookback_days)

    sig_lookup: dict[str, dict[str, Any]] = {}
    if extracted_signals is not None and not extracted_signals.empty:
        valid_sigs = eligible(extracted_signals, "evidence_time", as_of=cutoff)
        valid_sigs = valid_sigs[valid_sigs["status"] == "valid"]
        for row in valid_sigs.itertuples():
            sig_lookup[str(row.source_id)] = {
                "extracted_event_type": getattr(row, "event_type", None),
                "sentiment_polarity": getattr(row, "sentiment_polarity", None),
                "sentiment_score": _round_or_none(getattr(row, "sentiment_score", None), 3),
                "salience": _round_or_none(getattr(row, "salience", None), 3),
                "expected_horizon": getattr(row, "expected_horizon", None),
            }

    disc_sub = eligible(disclosures[disclosures["ticker"] == ticker], "published_at", as_of=cutoff)
    disc_sub = disc_sub[disc_sub["published_at"] >= since].sort_values("published_at").tail(max_disclosures)
    assert_no_future(disc_sub, as_of=cutoff, date_col="published_at")

    news_eligible = eligible(news, "published_at", as_of=cutoff)
    news_eligible = news_eligible[news_eligible["published_at"] >= since]
    if not news_eligible.empty:
        mask = [_ticker_in_news_row(r, ticker) for r in news_eligible.itertuples()]
        news_sub = news_eligible.loc[mask].sort_values("published_at").tail(max_news)
    else:
        news_sub = news_eligible
    assert_no_future(news_sub, as_of=cutoff, date_col="published_at")

    items: list[dict[str, Any]] = []
    allowed_ids: list[str] = []

    for row in disc_sub.itertuples():
        ev_id = str(row.source_id)
        if ev_id not in allowed_ids:
            allowed_ids.append(ev_id)
        entry = {
            "evidence_id": ev_id,
            "modality": "hose_disclosure",
            "published_at": pd.Timestamp(row.published_at).isoformat(),
            "event_type": str(getattr(row, "event_type", "other")),
            "title": str(row.title)[:240],
        }
        if ev_id in sig_lookup:
            entry["llm_signal"] = sig_lookup[ev_id]
        items.append(entry)

    for row in news_sub.itertuples():
        ev_id = str(row.source_id)
        if ev_id not in allowed_ids:
            allowed_ids.append(ev_id)
        entry = {
            "evidence_id": ev_id,
            "modality": "financial_news",
            "published_at": pd.Timestamp(row.published_at).isoformat(),
            "title": str(row.title)[:240],
        }
        if ev_id in sig_lookup:
            entry["llm_signal"] = sig_lookup[ev_id]
        items.append(entry)

    if not allowed_ids:
        fallback_id = f"NEWS:NONE:{ticker}:{cutoff.date().isoformat()}"
        allowed_ids = [fallback_id]

    payload = {
        "ticker": ticker,
        "as_of": cutoff.isoformat(),
        "lookback_days": lookback_days,
        "evidence_items": items,
        "allowed_evidence_ids": allowed_ids,
    }
    return payload, allowed_ids
