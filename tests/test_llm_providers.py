"""
Unit tests cho module src/llm/client.py.
Kiểm tra cơ chế Caching đĩa, nhiệt độ 0 và kết nối Ollama/Gemini giả lập.
"""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest

from src.llm.client import (
    LLMClient,
    LLMQuotaExhaustedError,
    _GEMINI_EXHAUSTED_MODELS,
    _GEMINI_LAST_CALL_TS,
    get_llm_client_from_config,
)


@patch("requests.post")
def test_gemini_daily_quota_fail_fast(mock_post, tmp_path, monkeypatch):
    """Kiểm tra dừng ngay khi gặp 429 hết quota ngày (PerDay) và không gọi lại ở lần sau."""
    model = "gemini-test-daily-quota"
    sleep_calls = []
    monkeypatch.setattr("src.llm.client.time.sleep", lambda s: sleep_calls.append(s))

    mock_response = MagicMock()
    mock_response.status_code = 429
    mock_response.headers = {}
    mock_response.text = (
        '{"error":{"details":[{"quotaId":"GenerateRequestsPerDayPerProjectPerModel-FreeTier",'
        '"retryDelay":"6093s"}]}}'
    )
    mock_post.return_value = mock_response

    client = LLMClient(provider="gemini", model_name=model, api_key="test-key", cache_dir=tmp_path)
    try:
        with pytest.raises(LLMQuotaExhaustedError):
            client.generate("Prompt 1", json_mode=True, use_cache=False)
        assert mock_post.call_count == 1
        assert sleep_calls == []

        with pytest.raises(LLMQuotaExhaustedError):
            client.generate("Prompt 2", json_mode=True, use_cache=False)
        assert mock_post.call_count == 1
        assert sleep_calls == []
    finally:
        _GEMINI_EXHAUSTED_MODELS.pop(model, None)
        _GEMINI_LAST_CALL_TS.pop(model, None)


@patch("requests.post")
def test_gemini_long_retry_delay_fail_fast(mock_post, tmp_path, monkeypatch):
    """Kiểm tra dừng ngay khi retryDelay vượt ngưỡng GEMINI_MAX_RETRY_WAIT_SEC."""
    model = "gemini-test-long-wait"
    sleep_calls = []
    monkeypatch.setenv("GEMINI_MAX_RETRY_WAIT_SEC", "120")
    monkeypatch.setattr("src.llm.client.time.sleep", lambda s: sleep_calls.append(s))

    mock_response = MagicMock()
    mock_response.status_code = 429
    mock_response.headers = {}
    mock_response.text = '{"retryDelay": "500s"}'
    mock_post.return_value = mock_response

    client = LLMClient(provider="gemini", model_name=model, api_key="test-key", cache_dir=tmp_path)
    try:
        with pytest.raises(LLMQuotaExhaustedError):
            client.generate("Prompt 1", json_mode=True, use_cache=False)
        assert mock_post.call_count == 1
        assert sleep_calls == []
    finally:
        _GEMINI_EXHAUSTED_MODELS.pop(model, None)
        _GEMINI_LAST_CALL_TS.pop(model, None)
