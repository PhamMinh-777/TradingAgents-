"""Historical market-model study. Only mature training windows enter priors."""
import numpy as np
import pandas as pd

from src.data.phase02 import eligible, window
from src.regime.causal import prices, train_stop
from src.utils.assert_no_future import assert_no_future
from src.utils.config import load_research_config


def study(index, bars, disclosures, *, as_of):
    cfg = load_research_config()
    spec = cfg["event_study"]
    a, b = spec["estimation_window_trading_days"]
    left, right = spec["event_window_trading_days"]
    if not a < b < left <= 0 <= right:
        raise ValueError("Overlapping or invalid windows")
    stop = min(window(as_of)[1], train_stop(cfg) - pd.Timedelta(microseconds=1))
    market = prices(index, spec["benchmark_ticker"], as_of=stop)
    if market.empty or market.session_close.isna().any() or not market.session_close.is_monotonic_increasing:
        raise ValueError("Verified session closes required")
    if (market.session_close.dt.date != market.index.date).any() or (market.session_close > market.available_at).any():
        raise ValueError("Premature index release")
    notices = eligible(disclosures, "published_at", as_of=stop)
    if notices.duplicated(["ticker", "disclosure_id"]).any():
        raise ValueError("Resolve duplicated releases before estimation")
    x = market.close.pct_change(fill_method=None)
    records, excluded = [], []
    for ticker, group in notices.groupby("ticker"):
        equity = prices(bars, ticker, as_of=stop).reindex(market.index)
        y = equity.close.pct_change(fill_method=None)
        for row in group.itertuples():
            i = int(market.session_close.searchsorted(row.published_at, side="left"))
            key = dict(ticker=ticker, event_type=row.event_type, disclosure_id=str(row.disclosure_id))
            if i+a < 1 or i+right >= len(market):
                excluded.append(dict(**key, reason="incomplete_window"))
                continue
            fit = slice(i+a, i+b+1)
            event = slice(i+left, i+right+1)
            if (y.iloc[fit].isna().any() or y.iloc[event].isna().any()
                    or x.iloc[fit].isna().any() or x.iloc[event].isna().any()):
                excluded.append(dict(**key, reason="missing_returns"))
                continue
            if max(market.available_at.iloc[i+b], equity.available_at.iloc[i+b]) >= market.session_close.iloc[i+left]:
                excluded.append(dict(**key, reason="late_estimation_data"))
                continue
            design = np.column_stack((np.ones(b-a+1), x.iloc[fit]))
            coef, _, rank, _ = np.linalg.lstsq(design, y.iloc[fit], rcond=None)
            if rank != 2:
                excluded.append(dict(**key, reason="singular_market_model"))
                continue
            ar = y.iloc[event] - (coef[0] + coef[1]*x.iloc[event])
            known = max(row.published_at, equity.available_at.iloc[i+right], market.available_at.iloc[i+right])
            for offset, value, cumulative in zip(range(left, right+1), ar, ar.cumsum()):
                records.append(dict(**key, anchor=market.index[i], estimation_end=market.index[i+b],
                                    event_start=market.index[i+left], offset=offset,
                                    ar=float(value), car=float(cumulative), available_at=known))
    table = pd.DataFrame(records)
    assert_no_future(table, as_of=stop, date_col="available_at")
    return table, pd.DataFrame(excluded)


def priors(table, *, as_of):
    if table.empty:
        return {}
    cfg = load_research_config()
    stop = min(window(as_of)[1], train_stop(cfg) - pd.Timedelta(microseconds=1))
    df = eligible(table, "available_at", as_of=stop)
    final = df[df.offset == cfg["event_study"]["event_window_trading_days"][1]]
    return {kind: dict(n=len(rows), mean_car=float(rows.car.mean()),
                       latest=rows.available_at.max().isoformat(),
                       evidence=sorted(rows.disclosure_id.tolist()))
            for kind, rows in final.groupby("event_type")}
