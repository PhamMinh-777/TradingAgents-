"""Synthetic offline fixtures only."""
import json

import pandas as pd
import pytest

from scripts.extract_phase03 import estimate, validate
from src.data.phase02 import ZONE
from src.features.pipeline import technical, banking, targets, fit_scaler, transform, verify_tau


def fixture(n=50, start="2024-10-01"):
    dates = pd.bdate_range(start, periods=n)
    t = dates.tz_localize(ZONE)
    bars = pd.DataFrame(dict(ticker="TEST", trade_date=dates, close=range(100,100+n),
                             volume=range(10,10+n), available_at=t + pd.Timedelta(hours=16)))
    cal = pd.DataFrame(dict(trade_date=dates, announced_at=t))
    return bars, cal, bars.available_at.iloc[-1]


def test_causal_windows():
    bars, cal, end = fixture()
    at = bars.available_at.iloc[28]
    before = technical(bars, cal, as_of=at)
    bars.loc[29:, "close"] = 10000
    pd.testing.assert_frame_equal(before, technical(bars, cal, as_of=at))
    assert before.volatility_20.isna().sum() == 20
    assert before.momentum_5.iloc[5] == pytest.approx(.05)
    assert before.trend_20.iloc[19] == pytest.approx(119/109.5-1)
    assert before.volume_relative_20.iloc[19] == pytest.approx(29/19.5)
    assert pd.isna(technical(bars.drop(25), cal, as_of=end).trend_20.iloc[25])
    with pytest.raises(ValueError):
        technical(pd.concat([bars, bars]), cal, as_of=end)


@pytest.mark.parametrize("price,label", [(101.5,"SIDEWAYS"),(98.5,"SIDEWAYS"),(101.51,"UP"),(98.49,"DOWN")])
def test_labels(price, label):
    bars, cal, end = fixture(6)
    bars["close"] = [100., 101., 102., 103., 104., price]
    assert targets(bars, cal, as_of=end).label.tolist() == [label]
    assert targets(bars, cal, as_of=end - pd.Timedelta(seconds=1)).empty
    assert verify_tau(bars, cal, as_of=end)[label] == 1


def test_missing_session_and_boundary():
    bars, cal, end = fixture(7)
    assert targets(bars.drop(5), cal, as_of=end).trade_date.tolist() == [bars.trade_date.iloc[1]]
    bars, cal, end = fixture(6, "2024-12-30")
    assert targets(bars, cal, as_of=end).empty
    with pytest.raises(ValueError):
        verify_tau(bars, cal, as_of=end)


def test_train_only(tmp_path):
    bars, cal, end = fixture(90)
    df = technical(bars, cal, as_of=end)
    path = tmp_path / "scaler.json"
    stats = fit_scaler(df, path, as_of=end)
    assert stats == json.loads(path.read_text())
    df.loc[df.trade_date.dt.year == 2025, "trend_20"] = 1e8
    assert stats == fit_scaler(df, path, as_of=end)
    assert len(transform(df, stats, as_of=end)) == 90
    with pytest.raises(ValueError):
        transform(df, stats, as_of=bars.available_at.iloc[25])


def test_fundamental_versions():
    t = pd.Timestamp("2024-05-15 15:30", tz=ZONE)
    df = pd.DataFrame([dict(ticker="TEST", period_end="2024-03-31", frequency="quarter",
        scope="group", basis="instant", unit="VND", statement_type="balance", source_id="fixture",
        version=v, available_date=dt, item_code=code, value=value)
        for code,value,v,dt in [("loans",3,1,t),("customer_deposits",4,1,t),
                                  ("equity",2,1,t),("assets",10,1,t),
                                  ("loans",8,2,t+pd.Timedelta(minutes=1))]])
    assert banking(df, as_of=t-pd.Timedelta(seconds=1)).empty
    assert banking(df, as_of=t).value.tolist() == [.75,.2]
    assert banking(df, as_of=t+pd.Timedelta(hours=1)).value.tolist() == [.2]


def test_structured_validation():
    obj = dict(sentiment_polarity="neutral", sentiment_score=0, event_type="report",
               salience=.3, evidence_span="fixture", confidence=.5, impact_direction="unknown",
               expected_horizon="unknown")
    assert validate(json.dumps(obj), "fixture")[0] == "valid"
    assert validate(json.dumps(obj), "absent")[0] == "unsupported_span"
    assert validate("{", "")[0] == "malformed_json"
    for change in [dict(salience=2),dict(confidence=float("nan")),dict(extra=True),
                   dict(sentiment_score=-.5),dict(evidence_span=" ")]:
        assert validate(json.dumps(dict(obj, **change)), "fixture")[0] == "invalid_schema"


def test_cost_pause():
    batch = [dict(system="fixture", prompt="data", format={})]
    assert estimate(batch, 100)["api_vnd"] == 0
    assert estimate(batch, 100, (0, 501_000_000))["pause"]
    assert not estimate(batch, 100, (0, 500_000_000))["pause"]
