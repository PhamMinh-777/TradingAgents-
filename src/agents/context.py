"""Strictly point-in-time (as_of) context builders for Phase 04 specialist agents (v3 enriched)."""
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


def _compute_rsi_14(closes: pd.Series) -> float | None:
    if len(closes) < 15:
        return None
    delta = closes.diff().dropna()
    if len(delta) < 14:
        return None
    gains = delta.clip(lower=0.0).rolling(14).mean()
    losses = (-delta.clip(upper=0.0)).rolling(14).mean()
    avg_gain = float(gains.iloc[-1])
    avg_loss = float(losses.iloc[-1])
    if not np.isfinite(avg_gain) or not np.isfinite(avg_loss):
        return None
    if avg_loss == 0:
        return 100.0 if avg_gain > 0 else 50.0
    rs = avg_gain / avg_loss
    return round(100.0 - (100.0 / (1.0 + rs)), 2)


def build_technical_context(
    ticker: str,
    as_of: str | pd.Timestamp,
    bars: pd.DataFrame,
    sessions: pd.DataFrame,
    scaler_stats: dict[str, Any] | None = None,
    vnindex: pd.DataFrame | None = None,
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

    ordered_bars = sub_bars.sort_values("trade_date").reset_index(drop=True)
    closes = ordered_bars["close"].astype(float)
    latest_bar = ordered_bars.iloc[-1]
    latest_date = pd.Timestamp(latest_bar["trade_date"]).date().isoformat()
    ev_id = f"TECH:{ticker}:{latest_date}"

    # Additional strictly causal technical metrics
    rsi_14 = _compute_rsi_14(closes)
    ma5 = float(closes.tail(5).mean()) if len(closes) >= 5 else None
    ma20 = float(closes.tail(20).mean()) if len(closes) >= 20 else None
    ma5_vs_ma20_pct = round(((ma5 / ma20) - 1.0) * 100.0, 2) if (ma5 and ma20 and ma20 > 0) else None

    tail20 = closes.tail(20)
    if len(tail20) >= 5 and float(tail20.max()) > float(tail20.min()):
        pos_in_20d_range = round((float(closes.iloc[-1]) - float(tail20.min())) / (float(tail20.max()) - float(tail20.min())), 3)
    else:
        pos_in_20d_range = None

    # Causal relative strength vs VNINDEX (strictly available_at <= cutoff)
    rs_vni_5_pct = None
    rs_vni_20_pct = None
    if vnindex is not None and not vnindex.empty:
        vni_sub = eligible(vnindex, "available_at", as_of=cutoff).sort_values("trade_date")
        assert_no_future(vni_sub, as_of=cutoff, date_col="available_at")
        if len(vni_sub) >= 6 and len(closes) >= 6:
            stk_r5 = float(closes.iloc[-1] / closes.iloc[-6] - 1.0)
            vni_r5 = float(vni_sub["close"].iloc[-1] / vni_sub["close"].iloc[-6] - 1.0)
            rs_vni_5_pct = round((stk_r5 - vni_r5) * 100.0, 2)
        if len(vni_sub) >= 21 and len(closes) >= 21:
            stk_r20 = float(closes.iloc[-1] / closes.iloc[-21] - 1.0)
            vni_r20 = float(vni_sub["close"].iloc[-1] / vni_sub["close"].iloc[-21] - 1.0)
            rs_vni_20_pct = round((stk_r20 - vni_r20) * 100.0, 2)

    recent_bars = ordered_bars.tail(5)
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
        "latest_close_kVND": _round_or_none(latest_bar["close"], 2),
        "latest_volume": int(latest_bar["volume"]) if pd.notna(latest_bar["volume"]) else 0,
        "indicators": {
            "trend_20_pct": _round_or_none(latest_feat["trend_20"] * 100 if pd.notna(latest_feat["trend_20"]) else None, 2),
            "momentum_5_pct": _round_or_none(latest_feat["momentum_5"] * 100 if pd.notna(latest_feat["momentum_5"]) else None, 2),
            "volatility_20_pct": _round_or_none(latest_feat["volatility_20"] * 100 if pd.notna(latest_feat["volatility_20"]) else None, 2),
            "volume_relative_20": _round_or_none(latest_feat["volume_relative_20"], 3),
            "rsi_14": rsi_14,
            "ma5_vs_ma20_pct": ma5_vs_ma20_pct,
            "pos_in_20d_range_0_to_1": pos_in_20d_range,
            "rel_strength_vs_vnindex_5d_pct": rs_vni_5_pct,
            "rel_strength_vs_vnindex_20d_pct": rs_vni_20_pct,
            **z_scores,
        },
        "indicator_glossary_vi": {
            "trend_20_pct": "% chênh lệch giá đóng cửa so với trung bình 20 phiên (dương = trên MA20)",
            "momentum_5_pct": "% thay đổi giá trong 5 phiên gần nhất",
            "rsi_14": "Chỉ báo sức mạnh tương đối 14 phiên (>70 quá mua, <30 quá bán, 45-55 trung tính)",
            "ma5_vs_ma20_pct": "% chênh lệch MA5 so với MA20 (dương = xu hướng ngắn hạn tích cực)",
            "rel_strength_vs_vnindex_5d_pct": "% lợi suất 5 phiên của cổ phiếu trừ VNINDEX (dương = mạnh hơn thị trường)",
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
    """Build enriched point-in-time fundamental evidence packet strictly filtered by available_date <= as_of."""
    _, cutoff = window(as_of)
    sub = eligible(fundamentals[fundamentals["ticker"] == ticker], "available_date", as_of=cutoff)
    if sub.empty:
        ev_id = f"FUND:NONE:{ticker}:{cutoff.date().isoformat()}"
        return {
            "ticker": ticker,
            "as_of": cutoff.isoformat(),
            "status": "no_available_filings",
            "period_snapshots": [],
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
            "period_snapshots": [],
            "allowed_evidence_ids": [ev_id],
        }, [ev_id]

    # Build period-level snapshots combining balance-sheet & income-statement items (strictly quarterly where available)
    q_sub = sub[sub["frequency"] == "quarter"].copy() if (sub["frequency"] == "quarter").any() else sub.copy()
    q_sub["period_str"] = pd.to_datetime(q_sub["period_end"]).dt.strftime("%Y-%m-%d")
    recent_periods = sorted(q_sub["period_str"].unique())[-2:]

    snapshots: list[dict[str, Any]] = []
    allowed_ids: list[str] = []
    prev_vals: dict[str, float] = {}

    for p_str in recent_periods:
        grp = q_sub[q_sub["period_str"] == p_str].sort_values("available_date")
        latest_items = grp.drop_duplicates("item_code", keep="last").set_index("item_code")["value"].to_dict()
        src_id = str(grp["source_id"].iloc[-1])
        avail_dt = pd.Timestamp(grp["available_date"].max()).isoformat()
        ev_id = f"FUND:{src_id}:{p_str}"
        if ev_id not in allowed_ids:
            allowed_ids.append(ev_id)

        assets = latest_items.get("assets")
        equity = latest_items.get("equity")
        loans = latest_items.get("loans")
        deposits = latest_items.get("customer_deposits")
        net_profit = latest_items.get("isa20")
        ppop = latest_items.get("isb40")
        provision = latest_items.get("isb41")

        snap: dict[str, Any] = {
            "evidence_id": ev_id,
            "period_end": p_str,
            "available_date": avail_dt,
            "equity_to_assets_pct": round((equity / assets) * 100.0, 2) if (equity and assets and assets > 0) else None,
            "loan_to_deposit_pct": round((loans / deposits) * 100.0, 2) if (loans and deposits and deposits > 0) else None,
            "roe_annualized_pct": round((net_profit * 4.0 / equity) * 100.0, 2) if (net_profit is not None and equity and equity > 0) else None,
            "roa_annualized_pct": round((net_profit * 4.0 / assets) * 100.0, 2) if (net_profit is not None and assets and assets > 0) else None,
            "provision_to_ppop_pct": round((abs(provision) / ppop) * 100.0, 2) if (provision is not None and ppop and ppop > 0) else None,
        }
        if prev_vals:
            if loans and prev_vals.get("loans"):
                snap["loan_growth_qoq_pct"] = round(((loans / prev_vals["loans"]) - 1.0) * 100.0, 2)
            if deposits and prev_vals.get("deposits"):
                snap["deposit_growth_qoq_pct"] = round(((deposits / prev_vals["deposits"]) - 1.0) * 100.0, 2)
            if net_profit is not None and prev_vals.get("net_profit") and abs(prev_vals["net_profit"]) > 0:
                snap["net_profit_qoq_pct"] = round(((net_profit / prev_vals["net_profit"]) - 1.0) * 100.0, 2)
        prev_vals = {"loans": loans, "deposits": deposits, "net_profit": net_profit}
        snapshots.append(snap)

    payload = {
        "ticker": ticker,
        "as_of": cutoff.isoformat(),
        "period_snapshots": snapshots,
        "metric_glossary_vi": {
            "equity_to_assets_pct": "Tỷ lệ Vốn CSH / Tổng tài sản (%): đệm vốn ngân hàng (cao hơn = an toàn vốn tốt hơn)",
            "loan_to_deposit_pct": "Tỷ lệ Cho vay / Tiền gửi khách hàng LDR (%): 75-95% cân đối; >100% áp lực thanh khoản cao",
            "roe_annualized_pct": "ROE năm hóa (%): hiệu quả sinh lời trên vốn chủ sở hữu (>15% tốt)",
            "roa_annualized_pct": "ROA năm hóa (%): hiệu quả sinh lời trên tổng tài sản",
            "provision_to_ppop_pct": "Tỷ lệ Chi phí dự phòng / Lợi nhuận trước dự phòng (%): cao = áp lực chất lượng tài sản",
            "loan_growth_qoq_pct": "Tăng trưởng dư nợ cho vay so với quý liền trước (%)",
            "net_profit_qoq_pct": "Tăng trưởng lợi nhuận sau thuế so với quý liền trước (%)",
        },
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
