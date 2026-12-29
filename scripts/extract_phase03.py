"""Local-only extraction. Candidate mode is an isolated title audit."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import pandas as pd
import requests
import yaml
from pydantic import ValidationError

from src.data.phase02 import eligible, window
from src.llm.extraction_batch import checkpoint_requests
from src.llm.model_selector import (
    apply_model_override,
    inspect_ollama_server,
    is_interactive_terminal,
    normalize_ollama_url,
    prompt_select_model,
    validate_model_name,
)
from src.llm.schemas import Signal
from src.utils.config import load_research_config
from src.utils.paths import ROOT_DIR

HOST = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")


def validate(raw, text):
    try:
        value = json.loads(raw)
    except (ValueError, TypeError):
        return "malformed_json", {}
    try:
        signal = Signal.model_validate(value)
    except ValidationError:
        return "invalid_schema", {}
    if signal.evidence_span not in text:
        return "unsupported_span", {}
    return "valid", signal.model_dump()


def estimate(requests_list, out_tokens, rates=None):
    size = sum(len((r["system"] + r["prompt"] + json.dumps(r["format"])).encode())
               for r in requests_list)
    inputs, outputs = (size + 2) // 3, len(requests_list) * out_tokens
    cost = 0 if rates is None else (inputs * rates[0] + outputs * rates[1]) / 1e6
    return dict(estimated_input=inputs, output_cap=outputs, api_vnd=cost,
                pause=cost > load_research_config()["budget"]["single_batch_human_approval_threshold_vnd"])


def run(
    path,
    *,
    as_of,
    candidates=False,
    limit=3,
    execute=False,
    output=None,
    quiet=False,
    workers=1,
    model=None,
    ollama_url=None,
):
    cfg = load_research_config()
    default_model = str(cfg["llm"]["roles"]["extractor"])
    active_host = normalize_ollama_url(ollama_url or HOST)
    selected_model = validate_model_name(model) if model else default_model
    is_default_model = selected_model == default_model
    if not is_default_model:
        server_info = inspect_ollama_server(active_host)
        cfg = apply_model_override(
            cfg,
            selected_model,
            digest=server_info["digests"].get(selected_model),
            runtime_version=server_info["version"] or cfg["llm"]["runtime_version"],
        )
    llm = cfg["llm"]
    _, cutoff = window(as_of)
    if not 1 <= workers <= 4:
        raise ValueError("Use 1 to 4 local extraction workers")
    if any(part.casefold() == "test" for p in (path, output) if p for part in Path(p).resolve().parts):
        raise ValueError("Test remains locked")
    if (limit is not None and limit < 0) or llm["provider"] != "ollama" or llm["temperature"] != 0 or llm["paid_enabled"]:
        raise ValueError("Non-negative limit and deterministic local mode required")
    col = "posted_at_candidate" if candidates else "published_at"
    df = eligible(pd.read_parquet(path), col, as_of=cutoff)
    if limit is not None and limit > 0:
        df = df.head(limit)
    if df.empty:
        raise ValueError("No eligible evidence")
    prompt = yaml.safe_load((ROOT_DIR / "prompts/extraction_v1.yaml").read_text(encoding="utf-8-sig"))
    model = llm["roles"]["extractor"]
    cache = ROOT_DIR / llm["cache_dir"] / "extraction"
    jobs = []
    for row in df.to_dict("records"):
        if not candidates and (row.get("status") == "pending_verification"
                               or any(pd.isna(row.get(k)) or not str(row[k]).strip()
                                      for k in ("raw_sha256", "source_id"))):
            raise ValueError("Verified provenance required")
        text = row["title"] if candidates else row["title"] + "\n" + row["body"]
        if not text.strip() or len(text.encode()) > 15000:
            raise ValueError("Missing or oversize text, review before extraction")
        payload = dict(model=model, system=prompt["system"], prompt=json.dumps({"text": text}, ensure_ascii=False),
                       format=Signal.model_json_schema(), stream=False,
                       options=dict(temperature=0.0, seed=cfg["project"]["seed"], num_predict=320, num_ctx=8192))
        identity = dict(provider="ollama", digest=llm["model_digest"], version=prompt["version"],
                        runtime=llm["runtime_version"], request=payload)
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        jobs.append((row, text, identity, cache / (key + ".json")))
    misses = {file: meta for _, _, meta, file in jobs if not file.exists()}
    budget = estimate([meta["request"] for meta in misses.values()], 320)
    print(dict(rows=len(jobs), uncached=len(misses), workers=workers, **budget), flush=True)
    if not execute or budget["pause"]:
        return
    cache.mkdir(parents=True, exist_ok=True)
    if misses:
        with requests.Session() as session:
            session.trust_env = False
            tags = session.get(active_host + "/api/tags", timeout=10).json()["models"]
            if is_default_model:
                if not any(m["name"] == model and m["digest"] == llm["model_digest"] for m in tags):
                    raise ValueError("Model version mismatch")
                if session.get(active_host + "/api/version", timeout=10).json()["version"] != llm["runtime_version"]:
                    raise ValueError("Runtime version mismatch")
            else:
                if not any(m["name"] == model for m in tags):
                    raise ValueError(f"Model {model} not found on Ollama server; run `ollama pull {model}`")
    results = []
    retries = set()
    batch_size = 4 * workers
    for index, (row, text, identity, file) in enumerate(jobs):
        if index % batch_size == 0:
            batch = {f: misses[f] for _, _, _, f in jobs[index:index + batch_size] if f in misses}
            retries.update(checkpoint_requests(batch, host=active_host, workers=workers))
        hit = misses.pop(file, None) is None
        record = json.loads(file.read_text(encoding="utf8"))
        if record["identity"] != identity:
            raise ValueError("Cache metadata mismatch")
        reply = record["response"]
        status, fields = validate(reply.get("response"), text)
        ticker_val = row.get("ticker")
        if ticker_val is None and "tickers" in row:
            tval = row.get("tickers")
            ticker_val = ",".join(tval) if isinstance(tval, (list, tuple)) else (
                ",".join(tval.tolist()) if hasattr(tval, "tolist") else str(tval or "")
            )
        results.append(dict(source_id=str(row["news_id" if candidates else "source_id"]),
                            ticker=str(ticker_val) if ticker_val is not None else "",
                            title=str(row.get("title", "")),
                            evidence_time=row[col], status=status, cache_hit=hit, key=file.stem,
                            candidate_only=candidates, transport_retry=file in retries and not hit,
                            input_tokens=reply.get("prompt_eval_count"), output_tokens=reply.get("eval_count"),
                            latency_s=record["latency_s"], **fields))
        if not quiet:
            print(results[-1], flush=True)
        elif len(results) % 10 == 0 or len(results) == len(jobs):
            print(f"[extract_phase03] {len(results)}/{len(jobs)} (cache_hit={hit}, status={status})", flush=True)
    table = pd.DataFrame(results)
    folder = ROOT_DIR / "outputs" / "tables" / "phase03"
    folder.mkdir(parents=True, exist_ok=True)
    name = ("candidate_titles" if candidates else "signals") + "_" + hashlib.sha256(
        (str(cutoff) + str([(r["source_id"], r["key"]) for r in results])).encode()).hexdigest()[:16]
    table.to_parquet(folder / (name + ".parquet"), index=False)
    if output is not None:
        out_path = Path(output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(out_path, index=False)
    counts = table.status.value_counts().reindex(
        ["valid", "invalid_schema", "malformed_json", "unsupported_span"], fill_value=0)
    pd.DataFrame({"count": counts, "fraction": counts / len(table)}).to_csv(folder / (name + ".csv"))
    metrics = dict(schema_pass_rate=float((counts.valid + counts.unsupported_span) / len(table)),
                   unsupported_evidence_rate=float(counts.unsupported_span / len(table)),
                   malformed_json_rate=float(counts.malformed_json / len(table)),
                   cache_hits=int(table.cache_hit.sum()), transport_retries=len(retries), estimated=budget,
                   local_seconds=sum(r["latency_s"] for r in results if not r["cache_hit"]))
    with (folder / (name + ".jsonl")).open("a", encoding="utf8") as log:
        log.write(json.dumps(metrics) + "\n")
    print(name, counts.to_dict(), "cache_hits", int(table.cache_hit.sum()))
    return table, metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--as-of", required=True)
    parser.add_argument("--limit", type=int, default=3, help="Max rows to process (0 = all eligible)")
    parser.add_argument("--candidates", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1,
                        help="Independent local Ollama requests in parallel (default 1)")
    parser.add_argument("--model", default=None, help="Ollama model name (e.g. qwen2.5:14b, qwen3:4b, qwen2.5:3b)")
    parser.add_argument("--pick-model", action="store_true", help="Open interactive model selector before running")
    parser.add_argument("--ollama-url", default=None, help="Ollama server URL (local or Colab tunnel URL)")
    parser.add_argument("--output", type=Path, default=None, help="Optional stable parquet output path")
    parser.add_argument("--quiet", action="store_true", help="Print progress every 10 rows")
    args = parser.parse_args()
    params = vars(args)
    pick = params.pop("pick_model")
    if pick or (params["model"] is None and params["execute"] and is_interactive_terminal()):
        default_m = load_research_config()["llm"]["roles"]["extractor"]
        picked = prompt_select_model(default_model=default_m, host=params["ollama_url"])
        params["model"] = picked["model"]
        params["ollama_url"] = picked["ollama_url"]
    run(**params)
