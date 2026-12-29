"""Offline tests for shared Ollama model selector, per-model runs, and Web LLM API."""
from __future__ import annotations

import json
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from scripts.audit_phase04 import available_runs
from src.llm.model_selector import (
    apply_model_override,
    build_model_inventory,
    model_slug,
    normalize_ollama_url,
    phase04_run_name_for_model,
    prompt_select_model,
    recommend_model,
    validate_model_name,
)
from src.utils.config import load_research_config
from src.web.server import create_web_server


def test_model_name_slug_and_run_isolation():
    assert validate_model_name("qwen2.5:14b") == "qwen2.5:14b"
    assert model_slug("qwen2.5:14b") == "qwen2.5_14b"
    assert phase04_run_name_for_model("qwen2.5:3b", "qwen2.5:3b") == "phase04"
    assert phase04_run_name_for_model("qwen2.5:14b", "qwen2.5:3b") == "phase04_model_qwen2.5_14b"
    with pytest.raises(ValueError):
        validate_model_name("bad model; rm -rf /")
    with pytest.raises(ValueError):
        normalize_ollama_url("ftp://example.com")
    with pytest.raises(ValueError):
        normalize_ollama_url("http://user:pass@127.0.0.1:11434")
    assert normalize_ollama_url("https://demo.trycloudflare.com/") == "https://demo.trycloudflare.com"


def test_vram_recommendation_and_config_override():
    assert recommend_model(40.0) == "qwen2.5:32b"
    assert recommend_model(24.0) == "qwen2.5:32b"
    assert recommend_model(15.0) == "qwen2.5:14b"
    assert recommend_model(8.0) == "qwen3:8b"
    assert recommend_model(4.0) == "qwen3:4b"
    assert recommend_model(None, installed=["qwen2.5:3b"]) == "qwen2.5:3b"

    base_cfg = load_research_config()
    overridden = apply_model_override(base_cfg, "qwen2.5:14b", digest="abc123", runtime_version="0.31.0")
    assert base_cfg["llm"]["roles"]["agent"] == "qwen2.5:3b"
    assert overridden["llm"]["roles"]["agent"] == "qwen2.5:14b"
    assert overridden["llm"]["roles"]["judge"] == "qwen2.5:14b"
    assert overridden["llm"]["roles"]["extractor"] == "qwen2.5:14b"
    assert overridden["llm"]["model_digest"] == "abc123"
    assert overridden["llm"]["runtime_version"] == "0.31.0"


def test_interactive_picker_and_custom_model(monkeypatch):
    fake_server = {
        "host": "http://127.0.0.1:11434",
        "reachable": True,
        "version": "0.30.11",
        "installed": ["qwen2.5:3b", "qwen3:4b"],
        "digests": {"qwen2.5:3b": "d3b", "qwen3:4b": "d4b"},
        "error": None,
    }
    monkeypatch.setattr("src.llm.model_selector.inspect_ollama_server", lambda host=None, timeout_s=4.0: fake_server)
    monkeypatch.setattr(
        "src.llm.model_selector.detect_gpu_info",
        lambda: {"available": True, "name": "RTX 3050", "vram_gb": 4.0},
    )

    lines: list[str] = []
    picked = prompt_select_model(
        default_model="qwen2.5:3b",
        input_fn=lambda _: "5",  # qwen3:4b in MODEL_CATALOG
        output_fn=lines.append,
        allow_pull=False,
    )
    assert picked["model"] == "qwen3:4b"
    assert picked["digest"] == "d4b"
    assert picked["installed"] is True
    assert any("RTX 3050" in line for line in lines)

    inv = build_model_inventory(active_model="qwen3:4b")
    assert inv["recommended_model"] == "qwen3:4b"
    by_name = {m["name"]: m for m in inv["models"]}
    assert by_name["qwen2.5:14b"]["fits_gpu"] is False
    assert by_name["qwen3:4b"]["fits_gpu"] is True


def test_available_runs_allows_per_model_folders(tmp_path):
    for name in (
        "phase04",
        "phase04_backup_20261229_160239",
        "phase04_model_qwen2.5_14b",
        "phase04_model_qwen3_4b",
        "phase04_model_../escape",
        "phase04_other",
    ):
        if ".." in name:
            continue
        folder = tmp_path / "outputs/tables" / name
        folder.mkdir(parents=True)
        (folder / "decisions.jsonl").touch()

    runs = available_runs(tmp_path)
    assert runs[0] == "phase04"
    assert "phase04_backup_20261229_160239" in runs
    assert "phase04_model_qwen2.5_14b" in runs
    assert "phase04_model_qwen3_4b" in runs
    assert "phase04_other" not in runs


def test_web_llm_models_and_config_routes(monkeypatch):
    fake_inv = {
        "active_model": "qwen2.5:3b",
        "recommended_model": "qwen3:4b",
        "ollama_url": "http://127.0.0.1:11434",
        "ollama_reachable": False,
        "ollama_version": None,
        "ollama_error": "offline",
        "gpu": {"available": False, "name": None, "vram_gb": None},
        "models": [],
    }
    monkeypatch.setattr(
        "src.web.server.build_model_inventory",
        lambda host=None, active_model="qwen2.5:3b", include_gpu=True: {
            **fake_inv,
            "active_model": active_model,
            "ollama_url": host or "http://127.0.0.1:11434",
        },
    )

    class _DummyService:
        as_of = "2025-12-31"
        manifest = {"synced_at": "2025-12-31"}
        data_source_mode = "validation"
        is_syncing = False
        use_release = True

        def get_auto_sync_status(self):
            return {"enabled": False}

    httpd = create_web_server(host="127.0.0.1", port=0, service=_DummyService())  # type: ignore[arg-type]
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        with urlopen(f"http://127.0.0.1:{port}/api/llm/models", timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        assert data["active_model"] == "qwen2.5:3b"

        req = Request(
            f"http://127.0.0.1:{port}/api/llm/config",
            data=json.dumps({
                "model": "qwen2.5:14b",
                "ollama_url": "https://colab-demo.trycloudflare.com",
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=5) as resp:
            updated = json.loads(resp.read().decode("utf-8"))
        assert updated["ok"] is True
        assert updated["active_model"] == "qwen2.5:14b"
        assert updated["configured_ollama_url"] == "https://colab-demo.trycloudflare.com"

        bad_origin_req = Request(
            f"http://127.0.0.1:{port}/api/llm/config",
            data=json.dumps({"model": "qwen3:4b"}).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Origin": "chrome-extension://abcdefghijklmnop",
            },
            method="POST",
        )
        with pytest.raises(HTTPError) as exc:
            urlopen(bad_origin_req, timeout=5)
        assert exc.value.code == 403
    finally:
        httpd.shutdown()
        httpd.server_close()
