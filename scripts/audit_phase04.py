"""Replay validation diagnostics from saved decisions and verified release v2 data."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import pandas as pd

from src.data.phase02 import ZONE, window
from src.features.pipeline import targets
from src.reporting.validation import summarize_validation
from src.utils.config import load_research_config
from src.utils.paths import ROOT_DIR


def replay(*, as_of, root: Path = ROOT_DIR):
    """Verify validation evidence before scoring. No model or external services."""
    _, cutoff = window(as_of)
    cfg = load_research_config()
    if cutoff < pd.Timestamp(cfg["dates"]["splits"]["validation"]["start"], tz=ZONE):
        raise ValueError("Validation cutoff required")
    base = root / cfg["data"]["processed_dir"]
    manifest = json.loads((base / "dataset_release_v2.json").read_text(encoding="utf8"))
    if manifest["test_locked"] is not True or manifest["dec003_preserved"] is not True:
        raise ValueError("Expected a locked DEC-003 release")
    frames = {}
    hashes = {}
    for name in ("ohlcv_long", "sessions"):
        spec = manifest["tables"][name]["validation"]
        data = (base / "validation" / f"{name}.parquet").read_bytes()
        hashes[name] = sha256(data).hexdigest()
        if hashes[name] != spec["sha256"]:
            raise ValueError(f"Checksum mismatch: {name}")
        frame = pd.read_parquet(BytesIO(data))
        if frame.empty or len(frame) != spec["rows"]:
            raise ValueError(f"Invalid row count: {name}")
        frames[name] = frame

    raw = (root / "outputs/tables/phase04/decisions.jsonl").read_bytes()
    hashes["decisions"] = sha256(raw).hexdigest()
    decisions = [json.loads(line) for line in raw.splitlines()]
    outcomes = targets(frames["ohlcv_long"], frames["sessions"], as_of=cutoff)
    aligned, summary = summarize_validation(decisions, outcomes, as_of=cutoff)
    # An earlier audit cutoff may legitimately withhold an archived outcome.
    for old, current in zip(decisions, aligned, strict=True):
        if (current["realized_label"] is not None and old.get("realized_label") is not None
                and old["realized_label"] != current["realized_label"]):
            raise ValueError("Archived outcome differs from the verified release")
    return dict(summary, release=manifest["release_version"], sha256=hashes,
                horizon=cfg["task"]["horizon_h_trading_days"],
                tau=cfg["task"]["sideways_threshold_tau"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of", required=True, help="Timezone-aware validation audit cutoff")
    args = parser.parse_args()
    print(json.dumps(replay(as_of=args.as_of), indent=2, ensure_ascii=False, allow_nan=False))
