"""Synthetic offline fixtures for the selective integration from 546e462."""
from hashlib import sha256
import json

import pandas as pd
import pytest

from scripts.audit_phase04 import replay
from src.agents.schemas import SPECIALIST_AGENTS
from src.data.phase02 import ZONE
from src.reporting.classification import score_three_class
from src.reporting.validation import audit_calls, compare_validation, summarize_validation

CUTOFF = pd.Timestamp("2025-02-20 16:00", tz=ZONE)


def decision(**changes):
    record = dict(ticker="VCB", as_of="2025-02-03T15:00:00+07:00", trend_class="SIDEWAYS",
                  realized_label="DOWN", coordinator_audit_status="valid",
                  coordinator_fallback_used=False, total_calls=4, cache_hits=4,
                  specialist_audit_statuses=dict.fromkeys(SPECIALIST_AGENTS, "valid"),
                  total_input_tokens=100, total_output_tokens=25, total_latency_s=2.5)
    return {**record, **changes}


def test_class_metrics_fixed_denominator_and_unresolved():
    report = score_three_class(["UP", "UP", "DOWN", None], ["UP", "DOWN", "DOWN", "UP"])
    assert report["accuracy"] == pytest.approx(2/3)
    assert report["f1_macro"] == pytest.approx(4/9)
    assert report["f1_weighted"] == pytest.approx(2/3)
    assert report["unresolved"] == 1
    assert report["confusion_actual_by_predicted"]["UP"]["DOWN"] == 1
    assert report["per_class"]["SIDEWAYS"] == {"support": 0, "f1": 0}
    assert score_three_class([None], ["DOWN"])["f1_macro"] is None
    for actual, pred in [(["UP"], []), (["OTHER"], ["UP"]), ([None], ["OTHER"])]:
        with pytest.raises(ValueError):
            score_three_class(actual, pred)


def test_audit_handles_mixed_cache_and_all_fallbacks():
    rec = decision(cache_hits=2, coordinator_audit_status="malformed_json", coordinator_fallback_used=True)
    rec["specialist_audit_statuses"][SPECIALIST_AGENTS[0]] = "ungrounded_citation"
    totals = audit_calls([rec, decision()])
    assert totals["uncached_usage"] is None and totals["rows_missing_uncached_usage"] == 1
    assert totals["uncached_calls"] == 2
    assert totals["fallback_count"] == 2 and totals["valid_grounded_rate"] == .75
    assert totals["audit_by_role"]["coordinator_judge"]["malformed_json"] == 1
    rec["uncached_usage"] = dict(input_tokens=12, output_tokens=5, latency_s=1.2)
    assert audit_calls([rec, decision(cache_hits=0)])["uncached_usage"]["input_tokens"] == 112
    rec["specialist_audit_statuses"][SPECIALIST_AGENTS[0]] = "unexpected"
    with pytest.raises(ValueError, match="Unknown"):
        audit_calls([rec])


def test_validation_rejects_duplicate_naive_unknown_or_future_decisions():
    for records in ([decision(), decision()], [decision(as_of="2025-02-03")],
                    [decision(ticker="UNKNOWN")], [decision(as_of=CUTOFF + pd.Timedelta(days=1))]):
        with pytest.raises(ValueError):
            summarize_validation(records, pd.DataFrame(), as_of=CUTOFF)
    with pytest.raises(ValueError, match="locked"):
        summarize_validation([decision()], pd.DataFrame(), as_of="2026-01-01T00:00:00+07:00")
    aligned, report = summarize_validation([decision()], pd.DataFrame(), as_of=CUTOFF)
    assert aligned[0]["realized_label"] is None
    assert report["classification"]["unresolved"] == 1
    assert report["total_llm_calls"] == 4


def test_paired_comparison_rejects_changed_sample_and_reports_negative_results():
    outcomes = pd.DataFrame([dict(ticker="VCB", trade_date=pd.Timestamp("2025-02-03"),
                                  label="SIDEWAYS", observed_at=CUTOFF, split="validation")])
    a = [decision(), decision(ticker="BID")]
    b = [decision(ticker="BID"), decision(trend_class="DOWN")]
    result = compare_validation(a, b, outcomes, as_of=CUTOFF)
    assert result["variant_minus_reference"]["accuracy"] == -1
    assert result["changed_predictions_scored"] == 1
    assert result["reference"]["classification"]["unresolved"] == 1
    with pytest.raises(ValueError, match="same tickers"):
        compare_validation(a, b[1:], outcomes, as_of=CUTOFF)
    with pytest.raises(ValueError):
        compare_validation(a, b, outcomes, as_of=CUTOFF - pd.Timedelta(seconds=1))
    with pytest.raises(ValueError, match="validation outcomes"):
        compare_validation(a, b, outcomes.assign(split="train"), as_of=CUTOFF)


def test_offline_replay_uses_frozen_sessions_and_ignores_archived_future_truth(tmp_path):
    base = tmp_path / "data/processed"
    folder = base / "validation"
    folder.mkdir(parents=True)
    out = tmp_path / "outputs/tables/phase04"
    out.mkdir(parents=True)
    dates = pd.bdate_range("2025-02-03", periods=6)
    times = dates.tz_localize(ZONE) + pd.Timedelta(hours=15)
    tables = {
        "sessions": pd.DataFrame(dict(trade_date=dates, announced_at=times)),
        "ohlcv_long": pd.DataFrame(dict(ticker="VCB", trade_date=dates, close=100, available_at=times)),
    }
    specs = {}
    for name, df in tables.items():
        file = folder / f"{name}.parquet"
        df.to_parquet(file)
        specs[name] = {"validation": {"sha256": sha256(file.read_bytes()).hexdigest(), "rows": 6}}
    manifest = dict(tables=specs, release_version="fixture", test_locked=True, dec003_preserved=True)
    (base / "dataset_release_v2.json").write_text(json.dumps(manifest))
    log = out / "decisions.jsonl"
    log.write_text(json.dumps(decision()))
    assert replay(root=tmp_path, as_of=times[-2])["classification"]["n_samples"] == 0
    with pytest.raises(ValueError, match="Archived"):
        replay(root=tmp_path, as_of=CUTOFF)
    log.write_text(json.dumps(decision(realized_label="SIDEWAYS")))
    assert replay(root=tmp_path, as_of=times[-1])["classification"]["accuracy"] == 1
    (folder / "sessions.parquet").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Checksum"):
        replay(root=tmp_path, as_of=CUTOFF)
