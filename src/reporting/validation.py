"""Offline validation audit for Phase 04, independent of model inference.

Adapted from the metrics and trace checks in vn-banking-llm-agents 546e462.
Only observed DEC-003 outcomes enter the confusion matrix. All calls, including
fallbacks on unresolved rows, enter the reliability denominators.
"""
from collections import Counter
from typing import get_args

import pandas as pd

from src.agents.schemas import AuditStatus, SPECIALIST_AGENTS
from src.data.phase02 import ZONE, window
from src.reporting.classification import score_three_class
from src.utils.assert_no_future import assert_no_future
from src.utils.config import load_research_config

ROLES = (*SPECIALIST_AGENTS, "coordinator_judge")
STATUSES = get_args(AuditStatus)


def align_outcomes(decisions, outcomes, *, as_of):
    """Match only mature validation outcomes, by ticker and local session."""
    cfg = load_research_config()
    _, cutoff = window(as_of)
    start = pd.Timestamp(cfg["dates"]["splits"]["validation"]["start"], tz=ZONE)
    universe = cfg["tickers"]["state_owned"] + cfg["tickers"]["private"]
    if cutoff < start or not decisions:
        raise ValueError("Expected validation decisions and a validation cutoff")
    if not outcomes.empty:
        if not outcomes["split"].eq("validation").all():
            raise ValueError("Only validation outcomes are allowed")
        assert_no_future(outcomes, as_of=cutoff, date_col="observed_at")

    labels = {}
    for r in outcomes.itertuples():
        key = (r.ticker, pd.Timestamp(r.trade_date).date())
        if key in labels or not start.date() <= key[1] < r.observed_at.tz_convert(ZONE).date():
            raise ValueError("Duplicate or inconsistent validation outcome")
        labels[key] = (r.label, r.observed_at)

    seen = set()
    aligned = []
    for rec in decisions:
        ts = pd.Timestamp(rec["as_of"])
        if ts.tz is None or not start <= ts <= cutoff or rec["ticker"] not in universe:
            raise ValueError("Invalid validation decision timestamp or ticker")
        key = (rec["ticker"], ts.tz_convert(ZONE).date())
        if key in seen:
            raise ValueError("Duplicate ticker/session decision")
        seen.add(key)
        truth, observed = labels.get(key, (None, None))
        aligned.append(dict(rec, realized_label=truth,
                            realized_at=observed.isoformat() if observed is not None else None))
    return aligned


def audit_calls(decisions):
    """Count schema and citation failures directly from the validated role statuses."""
    by_role = {role: Counter(dict.fromkeys(STATUSES, 0)) for role in ROLES}
    fresh = Counter()
    missing_usage = 0
    for rec in decisions:
        statuses = rec["specialist_audit_statuses"]
        if set(statuses) != set(SPECIALIST_AGENTS) or rec["total_calls"] != len(ROLES):
            raise ValueError("Unexpected agent roster or call count")
        coord = rec["coordinator_audit_status"]
        if rec["coordinator_fallback_used"] != (coord != "valid"):
            raise ValueError("Inconsistent coordinator fallback flag")
        if not 0 <= rec["cache_hits"] <= len(ROLES):
            raise ValueError("Invalid cache hit count")
        for role, status in {**statuses, "coordinator_judge": coord}.items():
            if status not in STATUSES:
                raise ValueError(f"Unknown audit status: {status}")
            by_role[role][status] += 1

        # Old traces give aggregate usage including hits. Never prorate a mixed row.
        usage = rec.get("uncached_usage")
        if usage is None:
            if rec["cache_hits"] == len(ROLES):
                continue
            if rec["cache_hits"]:
                missing_usage += 1
                continue
            usage = {k: rec["total_" + k] for k in ("input_tokens", "output_tokens", "latency_s")}
        fresh.update(usage)

    totals = {s: sum(counts[s] for counts in by_role.values()) for s in STATUSES}
    calls = sum(totals.values())
    if not calls:
        raise ValueError("No calls to audit")
    hits = sum(r["cache_hits"] for r in decisions)
    return {
        "total_llm_calls": calls,
        "cache_hits": hits,
        "uncached_calls": calls - hits,
        "uncached_usage": None if missing_usage else {
            "input_tokens": fresh["input_tokens"],
            "output_tokens": fresh["output_tokens"],
            "latency_s": round(fresh["latency_s"], 4),
        },
        "rows_missing_uncached_usage": missing_usage,
        "audit_status_counts": totals,
        "audit_by_role": by_role,
        "fallback_count": calls - totals["valid"],
        "valid_grounded_rate": round(totals["valid"] / calls, 4),
        **{s + "_rate": round(totals[s] / calls, 4) for s in STATUSES if s != "valid"},
    }


def summarize_validation(decisions, outcomes, *, as_of):
    aligned = align_outcomes(decisions, outcomes, as_of=as_of)
    scores = score_three_class(
        (r["realized_label"] for r in aligned), (r["trend_class"] for r in aligned)
    )
    summary = {
        "split": "validation",
        "evaluation_as_of": pd.Timestamp(as_of).isoformat(),
        "total_decisions": len(aligned),
        "evaluated_decisions_with_realized_label": scores["n_samples"],
        "diagnostic_validation_accuracy": (
            round(scores["accuracy"], 4) if scores["n_samples"] else None
        ),
        "classification": scores,
        **audit_calls(aligned),
    }
    return aligned, summary


def compare_validation(reference, variant, outcomes, *, as_of):
    """Compare saved runs on an identical panel. No variant selection or fitting."""
    left, baseline = summarize_validation(reference, outcomes, as_of=as_of)
    right, alternative = summarize_validation(variant, outcomes, as_of=as_of)

    def index(records):
        return {(r["ticker"], pd.Timestamp(r["as_of"])): r for r in records}

    original, changed = index(left), index(right)
    if original.keys() != changed.keys():
        raise ValueError("Both runs must cover exactly the same tickers and decision times")
    scored = [key for key, rec in original.items() if rec["realized_label"] is not None]
    delta = {}
    for metric in ("accuracy", "f1_macro", "f1_weighted"):
        delta[metric] = (alternative["classification"][metric] - baseline["classification"][metric]
                         if scored else None)
    return {
        "reference": baseline,
        "variant": alternative,
        "variant_minus_reference": delta,
        "changed_predictions_scored": sum(
            original[key]["trend_class"] != changed[key]["trend_class"] for key in scored
        ),
    }
