"""Replay validation diagnostics from saved decisions and verified release v2 data."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
import re
from pathlib import Path

import pandas as pd

from src.data.phase02 import ZONE, window
from src.features.pipeline import targets
from src.reporting.validation import summarize_validation
from src.utils.config import load_research_config
from src.utils.paths import ROOT_DIR


def available_runs(root=ROOT_DIR):
    """Expose only recognized validation logs, never arbitrary paths."""
    tables = root / "outputs/tables"
    pattern = r"phase04(?:_backup_[0-9]{8}_[0-9]{6}|_model_[a-z0-9][a-z0-9._-]{0,63})?"
    runs = sorted((p.name for p in tables.glob("phase04*")
                   if re.fullmatch(pattern, p.name)
                   and not p.is_symlink() and (p / "decisions.jsonl").is_file()
                   and not (p / "decisions.jsonl").is_symlink()), reverse=True)
    if "phase04" in runs:
        runs.remove("phase04")
        runs.insert(0, "phase04")
    return runs


def replay(*, as_of, root: Path = ROOT_DIR, include_records=False, run="phase04"):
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

    runs = available_runs(root)
    if run not in runs:
        raise FileNotFoundError("Validation run not found")
    run_dir = root / "outputs/tables" / run
    raw = (run_dir / "decisions.jsonl").read_bytes()
    hashes["decisions"] = sha256(raw).hexdigest()
    decisions = [json.loads(line) for line in raw.splitlines()]
    outcomes = targets(frames["ohlcv_long"], frames["sessions"], as_of=cutoff)
    aligned, summary = summarize_validation(decisions, outcomes, as_of=cutoff)
    meta_file = run_dir / "audit_summary.json"
    run_model = None
    if meta_file.is_file() and not meta_file.is_symlink():
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            run_model = meta.get("model_name")
        except Exception:
            run_model = None
    if not run_model and decisions:
        run_model = decisions[0].get("model_name")
    # An earlier audit cutoff may legitimately withhold an archived outcome.
    for old, current in zip(decisions, aligned, strict=True):
        if (current["realized_label"] is not None and old.get("realized_label") is not None
                and old["realized_label"] != current["realized_label"]):
            raise ValueError("Archived outcome differs from the verified release")
    if include_records:
        summary["runs"] = runs
        summary["run"] = run
        summary["model_name"] = run_model
        keys = ("ticker", "as_of", "trend_class", "realized_label", "realized_at", "confidence",
                "specialist_labels", "specialist_audit_statuses", "coordinator_audit_status",
                "coordinator_fallback_used", "rationale", "model_name")
        summary["records"] = [{k: row.get(k) for k in keys} for row in aligned]
    return dict(summary, release=manifest["release_version"], sha256=hashes,
                horizon=cfg["task"]["horizon_h_trading_days"],
                tau=cfg["task"]["sideways_threshold_tau"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of", required=True, help="Timezone-aware validation audit cutoff")
    parser.add_argument("--run", default="phase04", help="Validation run folder under outputs/tables/")
    args = parser.parse_args()
    print(json.dumps(replay(as_of=args.as_of, run=args.run), indent=2, ensure_ascii=False, allow_nan=False))
