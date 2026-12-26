"""Offline Phase 05 dry run on isolated train and validation partitions."""
import json
from pathlib import Path

import pandas as pd

from src.agents.phase05 import coordinate
from src.data.phase02 import ZONE
from src.eventstudy.market import study
from src.regime.causal import Detector
from src.utils.config import load_research_config
from src.utils.paths import ROOT_DIR


def run(root=ROOT_DIR):
    cfg = load_research_config()
    base = root / cfg["data"]["processed_dir"]
    paths = {name: base / part / (name + ".parquet")
             for part, names in [("train", ["vnindex", "ohlcv_long", "disclosures"]),
                                 ("validation", ["votes", "risk", "calendar"])] for name in names}
    paths["validation_index"] = base / "validation" / "vnindex.parquet"
    missing = [str(p.relative_to(base)) for p in paths.values() if not p.is_file()]
    if missing:
        raise SystemExit("BLOCKED: missing isolated inputs " + ", ".join(missing))
    data = {name: pd.read_parquet(path) for name,path in paths.items()}
    start = pd.Timestamp(cfg["dates"]["splits"]["validation"]["start"], tz=ZONE)
    stop = pd.Timestamp(cfg["dates"]["splits"]["test"]["start"], tz=ZONE)
    cutoff = start - pd.Timedelta(microseconds=1)
    detector = Detector.fit(data["vnindex"], as_of=cutoff)
    table, rejected = study(data["vnindex"], data["ohlcv_long"], data["disclosures"], as_of=cutoff)
    if table.empty:
        raise ValueError("No mature training disclosures")
    index = pd.concat([data["vnindex"], data["validation_index"]], ignore_index=True)
    dates = data["calendar"].decision_at.sort_values()
    if dates.empty or dates.duplicated().any() or not dates.between(start, stop, inclusive="left").all():
        raise ValueError("Invalid validation calendar")
    traces = []
    for dt in dates:
        for ticker in cfg["tickers"]["state_owned"] + cfg["tickers"]["private"]:
            traces.append(coordinate(detector, index, table, data["votes"], data["risk"],
                                     ticker=ticker, as_of=dt))
    folder = root / "outputs" / "tables" / "phase05"
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(folder / "train_ar_car.csv", index=False)
    rejected.to_csv(folder / "excluded.csv", index=False)
    summary = table.groupby(["event_type", "offset"])[["ar", "car"]].mean()
    summary.to_csv(folder / "train_summary.csv")
    fig = root / "outputs" / "figures"
    fig.mkdir(parents=True, exist_ok=True)
    ax = summary.car.unstack(0).plot(title="Training disclosures | Mean cumulative abnormal return",
                                     xlabel="Session offset", ylabel="CAR (fraction)")
    ax.figure.savefig(fig / "train_event_car.png", bbox_inches="tight")
    with (folder / "validation.jsonl").open("w", encoding="utf8") as file:
        for trace in traces:
            file.write(json.dumps(trace, ensure_ascii=False, allow_nan=False) + "\n")
    print("Validation traces", len(traces))


if __name__ == "__main__":
    run()
