"""Phase 03. Inputs must be verified Phase 02 tables, including a session calendar."""
from decimal import Decimal
import json

import numpy as np
import pandas as pd

from src.data.phase02 import eligible, window, ZONE
from src.utils.config import load_research_config
from src.utils.assert_no_future import assert_no_future

FEATURES = ("trend_20", "momentum_5", "volatility_20", "volume_relative_20")


def _panel(bars, sessions, as_of):
    _, end = window(as_of)
    cal = eligible(sessions, "announced_at", as_of=end)
    if "session_close" in cal:
        cal = cal[cal.session_close.notna()]
    dates = pd.DatetimeIndex(pd.to_datetime(cal["trade_date"]).unique()).sort_values()
    dates = dates[dates.date <= end.date()]
    if dates.empty or dates.hasnans:
        raise ValueError("Missing exchange sessions")
    data = eligible(bars, "available_at", as_of=end)
    data["trade_date"] = pd.to_datetime(data.trade_date)
    if not data.trade_date.isin(dates).all() or data.duplicated(["ticker", "trade_date"]).any():
        raise ValueError("Reconcile calendar or historical versions first")
    if (data.trade_date.dt.date > data.available_at.dt.date).any():
        raise ValueError("Price available before its session")
    for ticker, group in data.groupby("ticker"):
        panel = group.set_index("trade_date").reindex(dates)
        panel.index.name = "trade_date"
        panel["ticker"] = ticker
        panel["close"] = panel.close.astype(float)
        if (panel.close <= 0).any() or np.isinf(panel.close).any():
            raise ValueError("Invalid closing price")
        if not panel.available_at.dropna().is_monotonic_increasing:
            raise ValueError("Noncausal availability order")
        yield panel


def technical(bars, sessions, *, as_of):
    """Missing sessions break trailing windows. No filling or centered windows."""
    groups = []
    for panel in _panel(bars, sessions, as_of):
        close, volume = panel.close, panel.volume.astype(float)
        if (volume < 0).any() or np.isinf(volume).any():
            raise ValueError("Invalid volume")
        avg = volume.rolling(20).mean()
        groups.append(panel[["ticker", "available_at"]].assign(
            trend_20=close / close.rolling(20).mean() - 1,
            momentum_5=close.pct_change(5, fill_method=None).where(close.rolling(6).count() == 6),
            volatility_20=close.pct_change(fill_method=None).rolling(20).std(),
            volume_relative_20=volume / avg.where(avg > 0)
        ).dropna(subset=["available_at"]).reset_index())
    return pd.concat(groups, ignore_index=True) if groups else pd.DataFrame()


def targets(bars, sessions, *, as_of):
    """Offline outcomes only. No unresolved or cross-partition labels."""
    cfg = load_research_config()
    h = cfg["task"]["horizon_h_trading_days"]
    tau = Decimal(str(cfg["task"]["sideways_threshold_tau"]))
    rows = []
    for panel in _panel(bars, sessions, as_of):
        for i in range(len(panel) - h):
            a, b = panel.iloc[i], panel.iloc[i+h]
            if pd.isna(a.close) or pd.isna(b.close) or pd.isna(a.available_at) or pd.isna(b.available_at):
                continue
            for split, bounds in cfg["dates"]["splits"].items():
                lo = pd.Timestamp(bounds["start"], tz=ZONE)
                hi = pd.Timestamp(bounds["end"], tz=ZONE) + pd.Timedelta(days=1)
                if not lo.date() <= a.name.date() <= b.name.date() < hi.date():
                    continue
                if not lo <= a.available_at < b.available_at < hi:
                    continue
                ret = Decimal(str(b.close)) / Decimal(str(a.close)) - 1
                label = "UP" if ret > tau else "DOWN" if ret < -tau else "SIDEWAYS"
                rows.append(dict(ticker=a.ticker, trade_date=a.name, observed_at=b.available_at,
                                 split=split, label=label))
    result = pd.DataFrame(rows, columns=["ticker", "trade_date", "observed_at", "split", "label"])
    assert_no_future(result, as_of=window(as_of)[1], date_col="observed_at")
    return result


def _train(df, col, as_of):
    cfg = load_research_config()["dates"]["splits"]["train"]
    stop = pd.Timestamp(cfg["end"], tz=ZONE) + pd.Timedelta(days=1)
    selected = eligible(df, col, as_of=as_of)
    return selected.loc[selected[col] < stop]


def verify_tau(bars, sessions, *, as_of):
    train = _train(bars, "available_at", as_of)
    labels = targets(train, sessions, as_of=as_of)
    if labels.empty:
        raise ValueError("No completed training outcomes")
    return labels.label.value_counts().reindex(load_research_config()["task"]["classes"], fill_value=0)


def fit_scaler(features, path, *, as_of):
    train = _train(features, "available_at", as_of)
    train = train.reset_index(drop=True)
    values = train[list(FEATURES)].dropna()
    if len(values) < 2 or not np.isfinite(values.to_numpy()).all():
        raise ValueError("Insufficient finite train rows")
    stats = dict(split="train", n=len(values), latest=train.loc[values.index, "available_at"].max().isoformat(),
                 mean=values.mean().to_dict(), scale=values.std(ddof=0).replace(0, 1).to_dict())
    path.write_text(json.dumps(stats, allow_nan=False, indent=2), encoding="utf8")
    return stats


def transform(features, stats, *, as_of):
    df = eligible(features, "available_at", as_of=as_of)
    train_end = load_research_config()["dates"]["splits"]["train"]["end"]
    latest = pd.Timestamp(stats["latest"])
    if (stats["split"] != "train" or latest > window(as_of)[1]
            or latest.tz_convert(ZONE).date() > pd.Timestamp(train_end).date()):
        raise ValueError("Scaler unavailable at decision time")
    df[list(FEATURES)] = (df[list(FEATURES)] - pd.Series(stats["mean"])) / pd.Series(stats["scale"])
    return df


def banking(statements, *, as_of):
    """Normalized balance-sheet codes only. Keep accounting bases separate."""
    df = eligible(statements, "available_date", as_of=as_of)
    keys = ["ticker", "period_end", "frequency", "scope", "basis", "unit"]
    out = []
    for key, group in df[df.statement_type == "balance"].groupby(keys):
        if group.duplicated(["item_code", "available_date"]).any():
            raise ValueError("Ambiguous filing versions")
        recent = group.drop_duplicates("item_code", keep="last").set_index("item_code")
        for name, num, den in [("loan_deposit_proxy", "loans", "customer_deposits"),
                               ("equity_assets", "equity", "assets")]:
            if num not in recent.index or den not in recent.index:
                continue
            pair = recent.loc[[num, den]]
            if pair.version.nunique() != 1 or pair.source_id.nunique() != 1:
                continue
            x, y = pair.value.astype(float)
            if np.isfinite([x, y]).all() and y > 0:
                out.append(dict(zip(keys, key), ratio=name, value=x/y, source_id=pair.source_id.iloc[0],
                                version=pair.version.iloc[0], available_date=pair.available_date.max()))
    result = pd.DataFrame(out)
    assert_no_future(result, as_of=window(as_of)[1], date_col="available_date")
    return result
