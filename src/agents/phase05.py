"""Historical reference classifications only. No order or allocation instructions."""
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from src.data.phase02 import eligible, window
from src.eventstudy.market import priors
from src.regime.causal import train_stop
from src.utils.config import load_research_config


class Vote(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    label: Literal["UP", "DOWN", "SIDEWAYS"]
    confidence: float = Field(ge=0, le=1)
    evidence_id: str = Field(min_length=1)


class RiskSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    shares: int = Field(strict=True)
    reference: float = Field(gt=0)
    close: float = Field(gt=0)
    drawdown: float = Field(ge=0, le=1)
    concentration: float = Field(ge=0, le=1)
    exposure: float = Field(ge=0, le=1)


def gates(snapshot, regime, confidence, cfg):
    rules, p = cfg["trading"], cfg["phase05"]
    cap = p["regime_caps"][regime["state"]]
    if regime["volatile"]:
        cap = min(cap, p["volatility_cap"])
    checks = {
        "short": snapshot.shares < 0,
        "odd_lot": snapshot.shares % rules["lot_size"] != 0,
        "price_limit": abs(snapshot.close - snapshot.reference) >=
                       snapshot.reference * rules["price_limit_ratio"] - 1e-10,
        "low_confidence": confidence < p["minimum_confidence"],
        "drawdown": snapshot.drawdown >= p["maximum_drawdown"],
        "concentration": snapshot.concentration > p["maximum_concentration"],
        "exposure": snapshot.exposure > cap,
    }
    return [key for key, blocked in checks.items() if blocked]


def coordinate(detector, index, study_table, votes, snapshots, *, ticker, as_of):
    cfg = load_research_config()
    cutoff = window(as_of)[1]
    if cutoff < train_stop(cfg):
        raise ValueError("Validation decisions only")
    if ticker not in cfg["tickers"]["state_owned"] + cfg["tickers"]["private"]:
        raise ValueError("Outside approved universe")
    regime = detector.observe(index, as_of=cutoff)
    if pd.Timestamp(regime["observed_at"]).date() != cutoff.date():
        raise ValueError("Missing same-session benchmark")
    past = priors(study_table, as_of=cutoff)
    # A Phase 04 adapter may consume the filtered context before producing its reports.
    if callable(votes):
        from copy import deepcopy
        votes = votes(ticker=ticker, as_of=cutoff, regime=deepcopy(regime),
                      event_priors=deepcopy(past))
    reports = eligible(votes, "available_at", as_of=cutoff)
    states = eligible(snapshots, "available_at", as_of=cutoff)
    reports = reports[(reports.ticker == ticker) & (reports.decision_at == cutoff)]
    states = states[(states.ticker == ticker) & (states.decision_at == cutoff)]
    if len(states) != 1 or reports.agent.duplicated().any() or set(reports.agent) != set(regime["weights"]):
        raise ValueError("Require one current risk snapshot and one report per specialist")
    risk = RiskSnapshot.model_validate(states.iloc[0][list(RiskSnapshot.model_fields)].to_dict())
    scores = dict.fromkeys(cfg["task"]["classes"], 0.0)
    evidence, context = {}, {}
    for row in reports.sort_values("agent").itertuples():
        vote = Vote.model_validate({k:getattr(row,k) for k in Vote.model_fields})
        evidence[row.agent] = vote.evidence_id
        scores[vote.label] += regime["weights"][row.agent] * vote.confidence
        if row.agent == "news_disclosure_analyst" and row.event_type in past:
            context[row.event_type] = past[row.event_type]
    # A prior is descriptive evidence only. It is not an independent fourth vote.
    winner = max(scores, key=scores.get)
    reasons = gates(risk, regime, scores[winner], cfg)
    if sum(abs(v-scores[winner]) < 1e-12 for v in scores.values()) > 1:
        reasons.append("tie")
    return dict(ticker=ticker, as_of=cutoff.isoformat(), event_context=context, regime=regime,
                evidence=evidence, scores=scores, raw=winner, risk_flags=reasons,
                label="SIDEWAYS" if reasons else winner)
