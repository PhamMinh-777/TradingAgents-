"""Bounded local extraction with independent prompts and per-request checkpoints."""
from concurrent.futures import ThreadPoolExecutor
import json
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

import requests

logger = logging.getLogger(__name__)


def _generate(host: str, file: Path, identity: dict):
    # Sessions are confined to one request. No cookies or proxy settings are shared.
    start = time.monotonic()
    with requests.Session() as session:
        session.trust_env = False
        response = session.post(host + "/api/generate", json=identity["request"], timeout=240)
        response.raise_for_status()
        reply = response.json()
    if not isinstance(reply, dict) or "error" in reply:
        raise ValueError("Invalid Ollama response envelope")
    record = dict(identity=identity, latency_s=time.monotonic() - start, response=reply)
    # Same directory ensures atomic replacement. Interrupted runs leave no partial .json.
    with NamedTemporaryFile(mode="w", encoding="utf8", dir=file.parent,
                            suffix=".tmp", delete=False) as stream:
        json.dump(record, stream, ensure_ascii=False, allow_nan=False)
    Path(stream.name).replace(file)


def checkpoint_requests(misses: dict[Path, dict], *, host: str, workers: int):
    """Persist each unique response once. Retry transient transport errors serially.

    Invalid generated text is kept verbatim for schema/grounding evaluation.
    A failed batch never publishes an incomplete signal table.
    """
    retries = set()
    if not misses:
        return retries
    items = list(misses.items())
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for offset in range(0, len(items), workers):
            futures = {
                file: pool.submit(_generate, host, file, identity)
                for file, identity in items[offset:offset + workers]
            }
            failed = []
            for file, future in futures.items():
                try:
                    future.result()
                except (requests.Timeout, requests.ConnectionError) as exc:
                    logger.warning("Transport failure for %s (%s), retrying once",
                                   file.stem, type(exc).__name__)
                    failed.append(file)
            for file in failed:
                retries.add(file)
                _generate(host, file, misses[file])
    return retries
