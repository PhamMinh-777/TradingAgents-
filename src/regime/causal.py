"""Forward-only regime features for historical validation."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.data.phase02 import eligible, window, ZONE
from src.utils.config import load_research_config


def train_stop(cfg):
    return pd.Timestamp(cfg["dates"]["splits"]["validation"]["start"], tz=ZONE)


def prices(frame, ticker, *, as_of):
    df = eligible(frame, "available_at", as_of=as_of)
    df = df.loc[df.ticker == ticker].copy()
    df["trade_date"] = pd.to_datetime(df.trade_date)
    df = df.set_index("trade_date").sort_index()
    df["close"] = df.close.astype(float)
    if (df.index.hasnans or df.index.has_duplicates or not df.available_at.is_monotonic_increasing
            or (df.index.date > df.available_at.dt.date).any()
            or not np.isfinite(df.close).all() or (df.close <= 0).any()):
        raise ValueError("Require unique, chronological, positive, point-in-time bars")
    return df


def _features(bars, params):
    ret = bars.close.pct_change(fill_method=None)
    trailing = ret.rolling(params["window_sessions"])
    features = pd.DataFrame({"trend": trailing.mean(), "vol": trailing.std()})
    return features.dropna().ewm(alpha=params["filter_alpha"], adjust=False).mean()


@dataclass(frozen=True)
class Detector:
    fitted_at: pd.Timestamp
    trend_band: float
    vol_band: float

    @classmethod
    def fit(cls, index, *, as_of):
        cfg = load_research_config()
        p = cfg["phase05"]
        stop = min(window(as_of)[1], train_stop(cfg) - pd.Timedelta(microseconds=1))
        bars = prices(index, cfg["regime_detection"]["benchmark_ticker"], as_of=stop)
        f = _features(bars, p)
        if len(f) < p["window_sessions"]:
            raise ValueError("Insufficient VNINDEX training history")
        return cls(stop, float(f.trend.abs().quantile(p["trend_band_quantile"])),
                   float(f.vol.quantile(p["high_volatility_quantile"])))

    def observe(self, index, *, as_of):
        cfg = load_research_config()
        p = cfg["phase05"]
        if window(as_of)[1] < self.fitted_at or self.fitted_at >= train_stop(cfg):
            raise ValueError("Model unavailable at this cutoff")
        bars = prices(index, cfg["regime_detection"]["benchmark_ticker"], as_of=as_of)
        f = _features(bars, p)
        if f.empty:
            raise ValueError("Missing regime history")
        last = f.iloc[-1]
        state = "bull" if last.trend > self.trend_band else "bear" if last.trend < -self.trend_band else "sideways"
        volatile = bool(last.vol > self.vol_band)
        weights = np.array(p["credit"][state], dtype=float)
        if volatile:
            weights *= p["credit"]["volatile"]
        names = cfg["architecture"]["specialist_agents"]
        if len(weights) != len(names) or not np.isfinite(weights).all() or min(weights) <= 0:
            raise ValueError("Invalid credit configuration")
        return dict(state=state, volatile=volatile, trend=float(last.trend), volatility=float(last.vol),
                    fitted_at=self.fitted_at.isoformat(), observed_at=bars.available_at.iloc[-1].isoformat(),
                    weights=dict(zip(names, (weights/weights.sum()).tolist())))
