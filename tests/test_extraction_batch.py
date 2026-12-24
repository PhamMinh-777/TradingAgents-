"""Synthetic offline extraction fixtures. No actual model, API or research data."""
import json
import shutil
from unittest.mock import Mock

import pandas as pd
import pytest
import requests

from scripts import extract_phase03 as extraction
from scripts.run_phase04 import _load_extracted_signals
from src.data.phase02 import ZONE
from src.utils.config import load_research_config

AT = pd.Timestamp("2025-01-09 15:00", tz=ZONE)


@pytest.fixture
def local_input(tmp_path, monkeypatch):
    cfg = load_research_config()["llm"]
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    shutil.copy(extraction.ROOT_DIR / "prompts/extraction_v1.yaml", prompts)
    monkeypatch.setattr(extraction, "ROOT_DIR", tmp_path)
    data = pd.DataFrame({
        "title": ["first", "second", "first", "future"],
        "published_at": [AT, AT, AT, AT + pd.Timedelta(minutes=1)],
        "source_id": ["a", "b", "c", "d"], "body": "fixture", "raw_sha256": "fixture",
    })
    path = tmp_path / "input.parquet"
    data.to_parquet(path)

    def get(session, url, timeout):
        result = Mock()
        result.json.return_value = {
            "models": [{"name": cfg["roles"]["extractor"], "digest": cfg["model_digest"]}],
            "version": cfg["runtime_version"],
        }
        return result

    monkeypatch.setattr(requests.Session, "get", get)
    return path


def response(text):
    signal = dict(sentiment_polarity="neutral", sentiment_score=0, event_type="report",
                  salience=.3, evidence_span=text, confidence=.5, impact_direction="unknown",
                  expected_horizon="unknown")
    result = Mock()
    result.json.return_value = dict(response=json.dumps(signal), eval_count=12, prompt_eval_count=25)
    return result


def test_parallel_extraction_is_independent_deduplicated_and_resumable(local_input, monkeypatch):
    calls = []

    def send(session, url, **kwargs):
        text = json.loads(kwargs["json"]["prompt"])["text"]
        calls.append(text)
        if text.startswith("second") and calls.count(text) == 1:
            raise requests.Timeout()
        return response(text)

    monkeypatch.setattr(requests.Session, "post", send)
    extraction.run(local_input, as_of=AT, workers=2)
    assert not calls
    data, summary = extraction.run(local_input, as_of=AT, workers=2, execute=True)
    assert sorted(calls) == ["first\nfixture", "second\nfixture", "second\nfixture"]
    assert data.source_id.tolist() == ["a", "b", "c"]
    assert data.cache_hit.tolist() == [False, False, True]
    assert data.status.tolist() == ["valid"] * 3 and summary["transport_retries"] == 1
    assert summary["cache_hits"] == 1
    monkeypatch.setattr(requests.Session, "get", lambda *a, **k: pytest.fail("Unexpected model access"))
    replay, summary = extraction.run(local_input, as_of=AT, execute=True)
    assert replay.key.tolist() == data.key.tolist()
    assert summary["cache_hits"] == 3 and summary["local_seconds"] == 0
    assert len(calls) == 3


def test_interruption_keeps_completed_responses_and_counts_invalid_output(local_input, monkeypatch):
    def fail(session, url, **kwargs):
        if "second" in kwargs["json"]["prompt"]:
            raise requests.Timeout()
        result = response("first")
        result.json.return_value["response"] = "{"
        return result

    monkeypatch.setattr(requests.Session, "post", fail)
    with pytest.raises(requests.Timeout):
        extraction.run(local_input, as_of=AT, execute=True, workers=2)
    assert not (local_input.parent / "outputs/tables/phase03").exists()
    monkeypatch.setattr(requests.Session, "post", lambda *a, **k: response("first"))
    data, summary = extraction.run(local_input, as_of=AT, execute=True)
    assert data.status.tolist() == ["malformed_json", "unsupported_span", "malformed_json"]
    assert summary["malformed_json_rate"] == pytest.approx(2/3)
    assert data.cache_hit.tolist() == [True, False, True]


def test_candidate_files_and_late_revisions_stay_isolated(tmp_path):
    folder = tmp_path / "outputs/tables/phase03"
    folder.mkdir(parents=True)
    rows = pd.DataFrame(dict(source_id="id", status="valid", evidence_time=[AT, AT + pd.Timedelta(days=1)]))
    rows.to_parquet(folder / "signals_example.parquet")
    rows.assign(source_id="candidate", candidate_only=True).to_parquet(folder / "custom.parquet")
    df = _load_extracted_signals(tmp_path, as_of=AT)
    assert df.source_id.tolist() == ["id"]
    assert df.evidence_time.tolist() == [AT]
    assert len(_load_extracted_signals(tmp_path, as_of=AT + pd.Timedelta(days=2))) == 2


def test_invalid_request_rejected_before_read(tmp_path):
    with pytest.raises(ValueError, match="locked"):
        extraction.run(tmp_path / "test" / "news.parquet", as_of=AT)
    with pytest.raises(ValueError, match="workers"):
        extraction.run(tmp_path / "absent", as_of=AT, workers=0)
