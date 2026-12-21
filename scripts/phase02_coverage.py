"""Report on a prior HOSE snapshot, never count candidates as verified releases."""
import argparse
import json
from uuid import UUID

import pandas as pd

from src.data.phase02 import eligible, window
from src.utils.config import load_research_config
from src.utils.paths import ROOT_DIR


def report(run, *, as_of, root=ROOT_DIR):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    run = UUID(run).hex
    folder = root / "data" / "interim" / "hose" / run
    metadata = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
    start, end = window(as_of)
    if pd.Timestamp(metadata["as_of"]) != end:
        raise ValueError("Use snapshot cutoff")
    col = "posted_at_candidate"
    df = eligible(pd.read_parquet(folder / "candidates.parquet"), col, as_of=end)
    rejects = pd.read_parquet(folder / "rejected_hose.parquet")
    if len(df) != metadata["rows"] or len(rejects) != metadata["rejected"]:
        raise ValueError("Snapshot counts disagree")
    tables = root / "outputs" / "tables"
    figures = root / "outputs" / "figures"
    for directory in [tables, figures]:
        directory.mkdir(parents=True, exist_ok=True)
    cfg = load_research_config()["tickers"]
    idx = cfg["state_owned"] + cfg["private"]
    summary = df.groupby("ticker").agg(
        candidates=("news_id", "size"), unique_ids=("news_id", "nunique"),
        first=(col, "min"), last=(col, "max")).reindex(idx)
    summary["snapshot"] = run
    summary.to_csv(tables / "hose_candidate_quality.csv")
    rejects.groupby(["ticker", "reason"]).size().rename("rows").to_csv(tables / "hose_quarantine.csv")
    months = pd.period_range(start.date(), end.date(), freq="M").astype(str)
    matrix = pd.crosstab(df.ticker, df[col].dt.strftime("%Y-%m")).reindex(
        index=idx, columns=months, fill_value=0)
    matrix.to_csv(tables / "hose_candidate_coverage.csv")
    fig, ax = plt.subplots(figsize=(13, 3.8), layout="constrained")
    image = ax.imshow(matrix.values, aspect="auto", cmap="YlGnBu", vmin=0)
    ax.set_yticks(range(len(idx)), idx)
    ax.set_xticks(range(0, len(months), 6), months[::6])
    ax.set_title("HOSE monthly notice candidates | Publication evidence pending", loc="left")
    ax.set_xlabel("Candidate posting month (Vietnam time)    |    Zero means no observed record")
    fig.colorbar(image, ax=ax, label="Notices")
    fig.savefig(figures / "hose_candidate_coverage.png", dpi=160)
    plt.close(fig)
    print(summary.to_string(), len(df), df[col].min(), df[col].max(), len(rejects))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--as-of", required=True)
    args = parser.parse_args()
    report(args.run, as_of=args.as_of)
