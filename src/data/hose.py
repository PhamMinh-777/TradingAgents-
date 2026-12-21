"""HOSE disclosure inventory. Staging only, never a PIT feature table."""
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.utils.assert_no_future import assert_no_future
from src.utils.config import load_research_config
from src.utils.paths import ROOT_DIR

BASE = "https://api.hsx.vn"
ZONE = "Asia/Ho_Chi_Minh"


def bounds(as_of):
    dates = load_research_config()["dates"]["splits"]
    start = pd.Timestamp(dates["train"]["start"], tz=ZONE)
    stop = pd.Timestamp(dates["test"]["start"], tz=ZONE)
    end = pd.Timestamp(as_of)
    if end.tzinfo is None or not start <= end < stop:
        raise ValueError("Expected an explicit timezone and a train/validation cutoff")
    return start, end.tz_convert(ZONE)


def normalize(items, *, as_of):
    start, end = bounds(as_of)
    accepted, rejected, seen = [], [], set()
    for ticker, sid, row, source in items:
        key = (ticker, row.get("id"))
        title = (row.get("title") or "").strip()
        stamp = row.get("postedDate")
        dt = pd.to_datetime(stamp, unit="s", utc=True, errors="coerce")
        reason = None
        if row.get("relatedId") != sid or not isinstance(key[1], int):
            reason = "identity"
        elif not isinstance(stamp, int) or pd.isna(dt):
            reason = "missing_timestamp"
        elif not start <= dt <= end:
            reason = "outside_window"
        elif row.get("updatedDate") or row.get("deleted"):
            reason = "modified_or_deleted"
        elif not title:
            reason = "missing_title"
        elif key in seen:
            reason = "duplicate"
        if reason:
            rejected.append(dict(ticker=ticker, news_id=key[1], source=source, reason=reason))
            continue
        seen.add(key)
        accepted.append(dict(ticker=ticker, news_id=key[1], title=title,
                             posted_epoch=stamp, posted_at_candidate=dt.tz_convert(ZONE),
                             category=row.get("catId"), source=source,
                             detail_url=f"{BASE}/n/api/v1/1/news/{key[1]}",
                             status="pending_verification"))
    df = pd.DataFrame(accepted)
    assert_no_future(df, as_of=end, date_col="posted_at_candidate")
    return df, pd.DataFrame(rejected, columns=["ticker", "news_id", "source", "reason"])


def collect(*, as_of, root=ROOT_DIR / "data"):
    start, end = bounds(as_of)
    cfg = load_research_config()["tickers"]
    run = uuid4().hex
    raw = Path(root) / "raw" / "hose" / run
    out = Path(root) / "interim" / "hose" / run
    raw.mkdir(parents=True)
    out.mkdir(parents=True)
    manifest = dict(as_of=end.isoformat(), pages=[], errors={}, status="incomplete")
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=Retry(
        total=2, backoff_factor=1, status_forcelist=[429, 502, 503, 504])))

    def fetch(path, **params):
        time.sleep(0.5)
        r = session.get(BASE + path, params=params, timeout=(8, 30), allow_redirects=False)
        r.raise_for_status()
        if r.status_code != 200:
            raise ValueError("Unexpected HTTP response")
        payload = r.json()
        if not payload.get("success"):
            raise ValueError("HOSE response failed")
        digest = hashlib.sha256(r.content).hexdigest()
        (raw / (digest + ".json")).write_bytes(r.content)
        manifest["pages"].append(dict(url=r.url, sha256=digest,
                                      fetched=datetime.now(timezone.utc).isoformat()))
        return payload["data"], digest

    items = []
    for ticker in cfg["state_owned"] + cfg["private"]:
        try:
            stocks, _ = fetch("/l/api/v1/1/securities/stock", code=ticker)
            sid, = [s["id"] for s in stocks["list"] if s["code"] == ticker]
            page, batch = 1, []
            while True:
                data, digest = fetch(f"/n/api/v1/1/news/securities/{int(sid)}/0",
                                     pageIndex=page, pageSize=100,
                                     startDate=start.date(), endDate=end.date())
                meta = data["paging"]
                if meta["pageIndex"] != page or page > 100 or not data["list"]:
                    raise ValueError("Invalid or empty page")
                batch.extend((ticker, sid, row, digest) for row in data["list"])
                if page >= meta["totalPages"]:
                    if len(batch) != meta["totalCount"]:
                        raise ValueError("Incomplete pagination")
                    break
                page += 1
            items.extend(batch)
            print(ticker, len(batch), flush=True)
        except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
            manifest["errors"][ticker] = str(exc)
            print(ticker, exc, flush=True)
    session.close()
    df, rejected = normalize(items, as_of=end)
    df.to_parquet(out / "candidates.parquet", index=False)
    rejected.to_parquet(out / "rejected_hose.parquet", index=False)
    manifest.update(rows=len(df), rejected=len(rejected),
                    status="partial" if manifest["errors"] or df.empty else "pending_review")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print(out, manifest["status"], len(df), len(rejected))
    if manifest["status"] == "partial":
        raise RuntimeError("Incomplete collection. Inspect manifest.json")
    return out


def audit(run, *, as_of, root=ROOT_DIR / "data"):
    """Verify page hashes and summarize candidate counts by posting year."""
    run = UUID(run).hex
    out = Path(root) / "interim" / "hose" / run
    meta = json.loads((out / "manifest.json").read_text(encoding="utf8"))
    start, end = bounds(as_of)
    if end != pd.Timestamp(meta["as_of"]):
        raise ValueError("Cutoff mismatch")
    hashes = set()
    for page in meta["pages"]:
        digest = page["sha256"]
        path = Path(root) / "raw" / "hose" / run / (digest + ".json")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Raw page checksum mismatch")
        hashes.add(digest)
    df = pd.read_parquet(out / "candidates.parquet")
    if df.empty or len(df) != meta["rows"] or not set(df.source) <= hashes:
        raise ValueError("Missing records or provenance")
    assert_no_future(df, as_of=end, date_col="posted_at_candidate")
    if not df.posted_at_candidate.between(start, end).all() or df.duplicated(["ticker", "news_id"]).any():
        raise ValueError("Invalid timestamp or duplicate identity")
    summary = df.assign(year=df.posted_at_candidate.dt.year,
                        category_203=df.category.eq(203)).groupby(["ticker", "year"]).agg(
                            candidates=("news_id", "size"), category_203=("category_203", "sum"))
    summary.to_csv(out / "coverage.csv")
    return summary

