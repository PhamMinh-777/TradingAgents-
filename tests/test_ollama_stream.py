"""Offline synthetic Ollama transport fixtures."""
import json
from unittest.mock import MagicMock

import pytest
import requests

from src.agents.runtime import LocalAgentLLM


def stream_fixture(tmp_path, monkeypatch, lines):
    client = LocalAgentLLM(cache_dir=tmp_path, progress=True)
    session = MagicMock()
    session.__enter__.return_value = session
    monkeypatch.setattr(requests, "Session", lambda: session)
    monkeypatch.setattr(client, "_verify_server", lambda *args: None)
    response = session.post.return_value.__enter__.return_value
    response.iter_lines.return_value = lines
    args = dict(role="technical_analyst", prompt_version=3, system_prompt="fixture",
                user_payload={}, json_schema={})
    return client, session, args


def test_complete_stream_and_cached_replay(tmp_path, monkeypatch):
    lines = [b'', b'{"response":"{","done":false}',
             b'{"response":"}","done":true,"eval_count":2,"prompt_eval_count":4}']
    client, session, args = stream_fixture(tmp_path, monkeypatch, lines)
    result = client.generate(**args)
    assert result["raw_text"] == "{}" and result["output_tokens"] == 2
    assert result["input_tokens"] == 4 and client.generate(**args)["cache_hit"]
    session.post.assert_called_once()
    sent = session.post.call_args.kwargs
    assert sent["stream"] and sent["json"]["stream"] and sent["timeout"] == (10, 600)
    cached = json.loads(next(tmp_path.glob("*.json")).read_text(encoding="utf8"))
    assert cached["transport"] == "ollama_ndjson"


@pytest.mark.parametrize("error", [None, requests.ReadTimeout(), requests.ConnectionError(),
                                  requests.exceptions.ChunkedEncodingError(), "server"])
def test_partial_response_never_cached(tmp_path, monkeypatch, error):
    def lines():
        yield b'{"response":"partial","done":false}'
        if error == "server":
            yield b'{"error":"model stopped"}'
        elif error:
            raise error
    client, _, args = stream_fixture(tmp_path, monkeypatch, lines())
    with pytest.raises(RuntimeError, match="technical_analyst"):
        client.generate(**args)
    assert not list(tmp_path.iterdir())
