"""Deterministic local LLM runtime with SHA-256 disk caching for Phase 04 agents."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Callable

import requests

from src.utils.config import load_research_config
from src.utils.paths import ROOT_DIR

OLLAMA_HOST = "http://127.0.0.1:11434"


class LocalAgentLLM:
    """
    Deterministic (temperature=0.0, seed=42) disk-cached Ollama caller for Multi-Agent roles.
    Enforces DEC-004 (local-only, zero paid calls, digest & runtime verification).
    """

    def __init__(
        self,
        *,
        cfg: dict[str, Any] | None = None,
        cache_dir: Path | None = None,
        host: str = OLLAMA_HOST,
        llm_callable: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        strict_runtime_version: bool = True,
    ) -> None:
        self.cfg = cfg or load_research_config()
        llm = self.cfg["llm"]
        if llm["provider"] != "ollama" or llm["temperature"] != 0 or llm["paid_enabled"]:
            raise ValueError("DEC-004 requires deterministic local Ollama mode (paid_enabled=false)")
        self.llm_cfg = llm
        self.seed = int(self.cfg["project"]["seed"])
        self.cache_dir = Path(cache_dir) if cache_dir is not None else (ROOT_DIR / llm["cache_dir"] / "agents")
        self.host = host
        self._llm_callable = llm_callable
        self.strict_runtime_version = strict_runtime_version
        self._verified_server = False
        self._actual_runtime_version = llm["runtime_version"]

    def _verify_server(self, session: requests.Session, model: str) -> None:
        if self._verified_server or self._llm_callable is not None:
            return
        tags = session.get(self.host + "/api/tags", timeout=10).json()["models"]
        if self.strict_runtime_version:
            if not any(m["name"] == model and m["digest"] == self.llm_cfg["model_digest"] for m in tags):
                raise ValueError(f"Model version mismatch for {model} (expected digest {self.llm_cfg['model_digest']})")
        else:
            if not any(m["name"] == model for m in tags):
                raise ValueError(f"Model {model} not found on Ollama server; run `ollama pull {model}`")
        ver = session.get(self.host + "/api/version", timeout=10).json()["version"]
        self._actual_runtime_version = ver
        if self.strict_runtime_version and ver != self.llm_cfg["runtime_version"]:
            raise ValueError(f"Runtime version mismatch: got {ver}, expected {self.llm_cfg['runtime_version']}")
        self._verified_server = True

    def generate(
        self,
        *,
        role: str,
        prompt_version: int,
        system_prompt: str,
        user_payload: dict[str, Any],
        json_schema: dict[str, Any],
        num_predict: int = 256,
        num_ctx: int = 4096,
    ) -> dict[str, Any]:
        model = self.llm_cfg["roles"]["judge" if role == "coordinator_judge" else "agent"]
        request_payload = {
            "model": model,
            "system": system_prompt,
            "prompt": json.dumps(user_payload, ensure_ascii=False, sort_keys=True),
            "format": json_schema,
            "stream": False,
            "options": {
                "temperature": 0.0,
                "seed": self.seed,
                "num_predict": num_predict,
                "num_ctx": num_ctx,
            },
        }
        identity = {
            "provider": "ollama",
            "role": role,
            "prompt_version": prompt_version,
            "digest": self.llm_cfg["model_digest"],
            "runtime": self.llm_cfg["runtime_version"],
            "request": request_payload,
        }
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()
        cache_file = self.cache_dir / f"{key}.json"

        if cache_file.exists():
            record = json.loads(cache_file.read_text(encoding="utf-8"))
            if record.get("identity") != identity:
                raise ValueError(f"Cache metadata mismatch for key {key}")
            reply = record["response"]
            return {
                "raw_text": reply.get("response", ""),
                "cache_hit": True,
                "cache_key": key,
                "latency_s": float(record.get("latency_s", 0.0)),
                "input_tokens": int(reply.get("prompt_eval_count") or 0),
                "output_tokens": int(reply.get("eval_count") or 0),
                "model": model,
            }

        start = time.monotonic()
        if self._llm_callable is not None:
            reply = self._llm_callable(identity)
        else:
            session = requests.Session()
            session.trust_env = False
            self._verify_server(session, model)
            resp = session.post(self.host + "/api/generate", json=request_payload, timeout=240)
            resp.raise_for_status()
            reply = resp.json()
        latency_s = time.monotonic() - start

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        record = {"identity": identity, "latency_s": latency_s, "response": reply}
        tmp = cache_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        tmp.replace(cache_file)

        return {
            "raw_text": reply.get("response", ""),
            "cache_hit": False,
            "cache_key": key,
            "latency_s": latency_s,
            "input_tokens": int(reply.get("prompt_eval_count") or 0),
            "output_tokens": int(reply.get("eval_count") or 0),
            "model": model,
        }
