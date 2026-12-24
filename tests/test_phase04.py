"""Offline unit & integration tests for Phase 04 Multi-Agent Architecture (synthetic fixtures only)."""
from __future__ import annotations

import json
import pandas as pd
import pytest

from src.agents.context import (
    build_fundamental_context,
    build_news_disclosure_context,
    build_technical_context,
)
from src.agents.orchestrator import MultiAgentPipeline
from src.agents.phase05 import coordinate
from src.agents.runtime import LocalAgentLLM
from src.agents.schemas import (
    CoordinatorDecision,
    SpecialistReport,
    validate_grounded_output,
)
from src.data.phase02 import ZONE
from src.eventstudy.market import study
from src.regime.causal import Detector


def _synthetic_market_fixtures():
    dates = pd.bdate_range("2024-06-03", periods=170)
    t_close = dates.tz_localize(ZONE) + pd.Timedelta(hours=15)
    tickers = ["VCB", "BID", "CTG", "MBB", "ACB", "TCB", "VPB"]

    import math
    bar_rows = []
    for idx, tk in enumerate(tickers):
        base = 50.0 + idx * 5.0
        for i, (d, ts) in enumerate(zip(dates, t_close)):
            bar_rows.append({
                "ticker": tk,
                "trade_date": d,
                "close": base + 0.1 * i + 0.8 * math.sin(i / 4.0 + idx),
                "volume": 100000 + i * 500,
                "available_at": ts,
            })
    bars = pd.DataFrame(bar_rows)
    sessions = pd.DataFrame({"trade_date": dates, "session_close": t_close, "announced_at": t_close})
    vnindex = pd.DataFrame({
        "ticker": "VNINDEX",
        "trade_date": dates,
        "close": [1200.0 + 0.5 * i + 12.0 * math.sin(i / 5.0) for i in range(len(dates))],
        "available_at": t_close,
        "session_close": t_close,
    })

    t_fund = pd.Timestamp("2024-11-15 15:30:00", tz=ZONE)
    fund_rows = []
    for tk in tickers:
        for code, val in [("loans", 75.0), ("customer_deposits", 100.0), ("equity", 15.0), ("assets", 120.0)]:
            fund_rows.append({
                "ticker": tk,
                "period_end": "2024-09-30",
                "frequency": "quarter",
                "scope": "consolidated",
                "basis": "instant",
                "unit": "VND",
                "statement_type": "balance",
                "source_id": f"VCI_{tk}_2024Q3",
                "version": 1,
                "available_date": t_fund,
                "item_code": code,
                "value": val,
            })
    fundamentals = pd.DataFrame(fund_rows)

    disc_rows = []
    for tk in tickers:
        disc_rows.append({
            "ticker": tk,
            "disclosure_id": f"DISC_{tk}_1",
            "source_id": f"HOSE_{tk}_001",
            "title": f"{tk} công bố BCTC quý 3/2024",
            "body": "Nội dung công bố",
            "event_type": "report",
            "published_at": pd.Timestamp("2024-12-20 16:00:00", tz=ZONE),
        })
    disclosures = pd.DataFrame(disc_rows)

    news = pd.DataFrame([{
        "article_id": "NEWS_VCB_1",
        "source_id": "CAFEF_VCB_001",
        "tickers": ["VCB"],
        "title": "VCB tăng trưởng tín dụng ổn định",
        "body": "Nội dung bài báo",
        "published_at": pd.Timestamp("2025-01-03 10:00:00", tz=ZONE),
    }])

    as_of = t_close[dates >= pd.Timestamp("2025-01-06")][0]
    return bars, sessions, vnindex, fundamentals, disclosures, news, as_of


def test_citation_grounding_and_schema_validation():
    allowed = ["TECH:VCB:2025-01-06", "HOSE_VCB_001"]
    valid_json = json.dumps({
        "label": "UP",
        "confidence": 0.8,
        "rationale": "Xu hướng tăng ngắn hạn.",
        "cited_evidence_ids": ["TECH:VCB:2025-01-06"],
        "primary_event_type": "none",
    })
    status, data, ungrounded = validate_grounded_output(valid_json, SpecialistReport, allowed)
    assert status == "valid"
    assert data["label"] == "UP"
    assert ungrounded == []

    hallucinated_json = json.dumps({
        "label": "UP",
        "confidence": 0.9,
        "rationale": "Tự bịa mã bằng chứng.",
        "cited_evidence_ids": ["FAKE_ID_999"],
        "primary_event_type": "none",
    })
    status, _, ungrounded = validate_grounded_output(hallucinated_json, SpecialistReport, allowed)
    assert status == "ungrounded_citation"
    assert ungrounded == ["FAKE_ID_999"]

    assert validate_grounded_output("{bad json", SpecialistReport, allowed)[0] == "malformed_json"
    bad_schema = json.dumps({
        "label": "STRONG_BUY",
        "confidence": 1.5,
        "rationale": "Sai schema",
        "cited_evidence_ids": ["TECH:VCB:2025-01-06"],
    })
    assert validate_grounded_output(bad_schema, SpecialistReport, allowed)[0] == "invalid_schema"


def test_context_builders_no_future_leakage():
    bars, sessions, _, fundamentals, disclosures, news, as_of = _synthetic_market_fixtures()

    tech_before, tech_ids = build_technical_context("VCB", as_of, bars, sessions)
    fund_before, fund_ids = build_fundamental_context("VCB", as_of, fundamentals)
    news_before, news_ids = build_news_disclosure_context("VCB", as_of, disclosures, news)

    assert tech_ids == [f"TECH:VCB:{as_of.date().isoformat()}"]
    assert "FUND:VCI_VCB_2024Q3:2024-09-30" in fund_ids
    assert "HOSE_VCB_001" in news_ids
    assert "CAFEF_VCB_001" in news_ids

    # Mutate all tables strictly AFTER as_of and verify byte-identical contexts
    future_ts = as_of + pd.Timedelta(seconds=1)
    bars_mut = bars.copy()
    bars_mut.loc[bars_mut["available_at"] > as_of, "close"] = 999999.0
    fund_mut = pd.concat([
        fundamentals,
        pd.DataFrame([{
            "ticker": "VCB", "period_end": "2024-12-31", "frequency": "annual",
            "scope": "consolidated", "basis": "instant", "unit": "VND",
            "statement_type": "balance", "source_id": "FUTURE_FILING",
            "version": 1, "available_date": future_ts, "item_code": "loans", "value": 999.0,
        }]),
    ], ignore_index=True)
    disc_mut = pd.concat([
        disclosures,
        pd.DataFrame([{
            "ticker": "VCB", "disclosure_id": "FUTURE_DISC", "source_id": "HOSE_FUTURE",
            "title": "Future event", "body": "Future", "event_type": "dividend",
            "published_at": future_ts,
        }]),
    ], ignore_index=True)
    news_mut = pd.concat([
        news,
        pd.DataFrame([{
            "article_id": "FUTURE_NEWS", "source_id": "CAFEF_FUTURE", "tickers": ["VCB"],
            "title": "Future news", "body": "Future", "published_at": future_ts,
        }]),
    ], ignore_index=True)

    assert build_technical_context("VCB", as_of, bars_mut, sessions)[0] == tech_before
    assert build_fundamental_context("VCB", as_of, fund_mut)[0] == fund_before
    assert build_news_disclosure_context("VCB", as_of, disc_mut, news_mut)[0] == news_before


def test_orchestrator_caching_grounding_fallback_and_test_lock(tmp_path):
    bars, sessions, _, fundamentals, disclosures, news, as_of = _synthetic_market_fixtures()
    calls = []

    def mock_llm(identity):
        calls.append(identity["role"])
        payload = json.loads(identity["request"]["prompt"])
        allowed = payload["allowed_evidence_ids"]
        if identity["role"] == "coordinator_judge":
            resp = {
                "trend_class": "UP",
                "confidence": 0.78,
                "rationale": "Cả 3 tác tử đồng thuận tích cực.",
                "cited_evidence_ids": [allowed[0]],
                "dissent_summary": "",
            }
        elif identity["role"] == "news_disclosure_analyst":
            # Deliberately hallucinate an ungrounded citation to verify safe fallback
            resp = {
                "label": "DOWN",
                "confidence": 0.95,
                "rationale": "Trích dẫn sai mã.",
                "cited_evidence_ids": ["HALLUCINATED_ID"],
                "primary_event_type": "governance",
            }
        else:
            resp = {
                "label": "UP",
                "confidence": 0.80,
                "rationale": "Tín hiệu tích cực từ dữ liệu khả dụng.",
                "cited_evidence_ids": [allowed[0]],
                "primary_event_type": "report" if identity["role"] == "fundamental_analyst" else "none",
            }
        return {"response": json.dumps(resp, ensure_ascii=False), "prompt_eval_count": 100, "eval_count": 40}

    llm = LocalAgentLLM(cache_dir=tmp_path / "cache", llm_callable=mock_llm)
    pipe = MultiAgentPipeline(llm=llm)

    # 1. Held-out test split (2026) must remain strictly locked
    with pytest.raises(ValueError, match="locked"):
        pipe.decide(
            ticker="VCB",
            as_of=pd.Timestamp("2026-01-05 15:00:00", tz=ZONE),
            bars=bars, sessions=sessions, fundamentals=fundamentals, disclosures=disclosures, news=news,
        )

    # 2. First call invokes 4 roles (3 specialists + coordinator)
    rec1, votes1 = pipe.decide(
        ticker="VCB", as_of=as_of,
        bars=bars, sessions=sessions, fundamentals=fundamentals, disclosures=disclosures, news=news,
    )
    assert len(calls) == 4
    assert rec1["cache_hits"] == 0
    assert rec1["uncached_usage"]["input_tokens"] == 400
    assert rec1["trend_class"] == "UP"
    assert rec1["coordinator_audit_status"] == "valid"
    assert rec1["specialist_audit_statuses"]["news_disclosure_analyst"] == "ungrounded_citation"
    assert rec1["specialist_labels"]["news_disclosure_analyst"] == "SIDEWAYS"
    assert rec1["specialist_confidences"]["news_disclosure_analyst"] == 0.0
    assert len(votes1) == 3

    # 3. Second identical call hits SHA-256 disk cache (0 new LLM invocations)
    rec2, _ = pipe.decide(
        ticker="VCB", as_of=as_of,
        bars=bars, sessions=sessions, fundamentals=fundamentals, disclosures=disclosures, news=news,
    )
    assert len(calls) == 4
    assert rec2["cache_hits"] == 4
    assert rec2["uncached_usage"] == {"input_tokens": 0, "output_tokens": 0, "latency_s": 0}
    assert rec2["trend_class"] == rec1["trend_class"]


def test_phase04_votes_integrate_directly_with_phase05(tmp_path):
    bars, sessions, vnindex, fundamentals, disclosures, news, as_of = _synthetic_market_fixtures()

    def unanimous_up_llm(identity):
        payload = json.loads(identity["request"]["prompt"])
        allowed = payload["allowed_evidence_ids"]
        if identity["role"] == "coordinator_judge":
            resp = {
                "trend_class": "UP",
                "confidence": 0.85,
                "rationale": "Đồng thuận tăng.",
                "cited_evidence_ids": [allowed[0]],
                "dissent_summary": "",
            }
        else:
            resp = {
                "label": "UP",
                "confidence": 0.85,
                "rationale": "Tích cực.",
                "cited_evidence_ids": [allowed[0]],
                "primary_event_type": "report" if identity["role"] == "news_disclosure_analyst" else "none",
            }
        return {"response": json.dumps(resp, ensure_ascii=False), "prompt_eval_count": 80, "eval_count": 30}

    llm = LocalAgentLLM(cache_dir=tmp_path / "cache", llm_callable=unanimous_up_llm)
    pipe = MultiAgentPipeline(llm=llm)
    _, votes = pipe.decide(
        ticker="VCB", as_of=as_of,
        bars=bars, sessions=sessions, fundamentals=fundamentals, disclosures=disclosures, news=news,
    )
    votes_df = pd.DataFrame(votes)
    risk_df = pd.DataFrame([{
        "ticker": "VCB",
        "decision_at": as_of,
        "available_at": as_of,
        "shares": 0,
        "reference": 60.0,
        "close": 60.5,
        "drawdown": 0.0,
        "concentration": 0.0,
        "exposure": 0.0,
    }])

    train_cutoff = pd.Timestamp("2024-12-31 23:59:59", tz=ZONE)
    detector = Detector.fit(vnindex, as_of=train_cutoff)
    study_table, _ = study(vnindex, bars, disclosures, as_of=train_cutoff)
    trace = coordinate(detector, vnindex, study_table, votes_df, risk_df, ticker="VCB", as_of=as_of)
    assert trace["label"] == "UP"
    assert trace["risk_flags"] == []
    assert set(trace["evidence"].keys()) == {"technical_analyst", "fundamental_analyst", "news_disclosure_analyst"}


def test_validation_cli_exports_diagnostics_for_all_fallbacks(tmp_path, monkeypatch):
    from scripts import run_phase04 as runner

    bars, sessions, index, fundamentals, disclosures, news, _ = _synthetic_market_fixtures()
    for split, year in (("train", 2024), ("validation", 2025)):
        folder = tmp_path / "data/processed" / split
        folder.mkdir(parents=True)
        for name, frame, column in [
            ("ohlcv_long", bars, "available_at"), ("sessions", sessions, "session_close"),
            ("vnindex", index, "available_at"), ("fundamentals", fundamentals, "available_date"),
            ("disclosures", disclosures, "published_at"), ("news", news, "published_at"),
        ]:
            frame[frame[column].dt.year == year].to_parquet(folder / f"{name}.parquet", index=False)

    llm = LocalAgentLLM(cache_dir=tmp_path / "cache", llm_callable=lambda _: {
        "response": "{", "prompt_eval_count": 11, "eval_count": 1,
    })
    monkeypatch.setattr(runner, "MultiAgentPipeline", lambda **kwargs: MultiAgentPipeline(llm=llm))
    result = runner.run_phase04(root=tmp_path, limit_dates=1, tickers=["VCB"], export_phase05=False)
    assert result["classification"]["n_samples"] == 1
    assert result["audit_status_counts"]["malformed_json"] == result["fallback_count"] == 4
    assert result["uncached_usage"]["input_tokens"] == 44
    folder = tmp_path / "outputs/tables/phase04"
    assert json.loads((folder / "audit_summary.json").read_text(encoding="utf8")) == result
    rec = json.loads((folder / "decisions.jsonl").read_text(encoding="utf8"))
    assert rec["trend_class"] == "SIDEWAYS" and rec["realized_at"] > rec["as_of"]
