"""Phase 05 synthetic fixtures. Never export these as research evidence."""
import json

import numpy as np
import pandas as pd
import pytest

from src.agents.phase05 import coordinate, gates, RiskSnapshot
from src.data.phase02 import ZONE
from src.eventstudy.market import study, priors
from src.regime.causal import Detector
from src.utils.config import load_research_config


@pytest.fixture
def panel():
    dates = pd.bdate_range("2024-01-01", "2025-02-28")
    times = dates.tz_localize(ZONE) + pd.Timedelta(hours=15)
    r = np.sin(np.arange(len(dates))) * .01
    market = pd.DataFrame(dict(ticker="VNINDEX", trade_date=dates, session_close=times,
                               available_at=times, close=100*np.cumprod(1+r)))
    stock = market.copy()
    stock["ticker"] = "VCB"
    ret = .001 + 1.2*r
    ret[150] += .03
    stock["close"] = 100*np.cumprod(1+ret)
    release = pd.DataFrame([dict(ticker="VCB", disclosure_id="fixture", event_type="report",
                                 published_at=times[149]+pd.Timedelta(minutes=1))])
    return market, stock, release, times


def test_forward_invariance(panel):
    market, _, _, times = panel
    at = times[-13]
    model = Detector.fit(market, as_of=at)
    changed = market.copy()
    changed.loc[changed.trade_date.dt.year == 2025, "close"] *= 4
    assert Detector.fit(changed, as_of=times[-1]) == model
    changed = market.copy()
    changed.loc[changed.available_at > at, "close"] = -1
    assert model.observe(changed, as_of=at) == model.observe(market[market.available_at <= at], as_of=at)
    with pytest.raises(ValueError):
        model.observe(market, as_of=times[110])
    with pytest.raises(ValueError):
        Detector.fit(market.iloc[:3], as_of=at)


def test_after_close_and_maturity(panel):
    market, stock, release, times = panel
    before = times[155] - pd.Timedelta(microseconds=1)
    assert study(market, stock, release, as_of=before)[0].empty
    table, rejected = study(market, stock, release, as_of=times[155])
    assert rejected.empty and len(table) == 11
    assert (table.estimation_end < table.event_start).all()
    assert table.anchor.iloc[0].date() == times[150].date()
    assert table.loc[table.offset == 0, "ar"].item() == pytest.approx(.03)
    assert table.car.iloc[-1] == pytest.approx(.03)
    assert priors(table, as_of=before) == {}
    assert priors(table, as_of=times[-1])["report"]["n"] == 1
    stock.loc[156:, "close"] *= 17
    pd.testing.assert_frame_equal(table, study(market, stock, release, as_of=times[-1])[0])
    assert study(market, stock.drop(148), release, as_of=times[-1])[0].empty
    assert study(market, stock, release.assign(published_at=times[-10]), as_of=times[-1])[0].empty


RISK = dict(shares=100, close=100., reference=100., exposure=.1, drawdown=0., concentration=.1)


@pytest.mark.parametrize("change,flag", [
    ({"shares":-100}, "short"), ({"shares":50}, "odd_lot"),
    ({"close":107}, "price_limit"), ({"close":93}, "price_limit"),
    ({"drawdown":.3}, "drawdown"), ({"concentration":.8}, "concentration"),
    ({"exposure":.5}, "exposure")])
def test_gates(change, flag):
    regime = dict(state="bull", volatile=True)
    flags = gates(RiskSnapshot(**{**RISK, **change}), regime, .9, load_research_config())
    assert flag in flags


@pytest.mark.parametrize("label", ["UP", "DOWN", "SIDEWAYS"])
def test_trace(panel, label):
    market, stock, release, times = panel
    at = times[-10]
    model = Detector.fit(market, as_of=at)
    table, _ = study(market, stock, release, as_of=at)
    base = dict(ticker="VCB", available_at=at, decision_at=at)
    snapshots = pd.DataFrame([{**base, **RISK}])
    votes = pd.DataFrame([dict(**base, agent=name, confidence=.85, evidence_id="fixture",
                               label=label, event_type="report")
                          for name in load_research_config()["architecture"]["specialist_agents"]])

    def decide(index, reports):
        return coordinate(model, index, table, reports, snapshots, ticker="VCB", as_of=at)
    def agent_adapter(**context):
        assert context["as_of"] == at
        assert context["event_priors"]["report"]["evidence"] == ["fixture"]
        return votes

    trace = decide(market, agent_adapter)
    assert trace["label"] == label
    assert trace["event_context"]["report"]["n"] == 1
    assert sum(trace["regime"]["weights"].values()) == pytest.approx(1)
    future = votes.assign(available_at=times[-1], confidence=0)
    assert decide(market[market.available_at <= at], votes) == decide(market, pd.concat([votes, future]))
    weak = decide(market, votes.assign(confidence=.2))
    assert weak["label"] == "SIDEWAYS" and "low_confidence" in weak["risk_flags"]
    with pytest.raises(ValueError):
        decide(market, future)
    print("SYNTHETIC ONLY", json.dumps(trace))
