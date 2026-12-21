"""Stage 3 Audit & Recovery: Investigate 2024-09 and 2025-11 missing news, midnight timestamps,
covered-warrant noise, duplicates, and recover verified intraday CafeF articles (strictly <= 2025-12-31).
Never stores, logs, or processes any 2026 data.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import time
from typing import Any

from bs4 import BeautifulSoup
import pandas as pd
import requests

from src.data.news import assign_ticker_candidates, canonical_url, clean_text, generate_article_id
from src.data.phase02 import ZONE
from src.utils.config import load_research_config
from src.utils.paths import ROOT_DIR

HEADERS = {"User-Agent": "Mozilla/5.0"}
CAFEF_AJAX = "https://cafef.vn/du-lieu/Ajax/Events_RelatedNews_New.aspx"


def _parse_cafef_time(text: str) -> tuple[pd.Timestamp | None, bool]:
    """Return (tz-aware Timestamp, is_midnight_only) for dd/mm/yyyy HH:MM."""
    m = re.search(r"(\d{2})/(\d{2})/(\d{4})\s+(\d{2}):(\d{2})", text or "")
    if not m:
        return None, True
    dd, mm, yyyy, hh, mi = map(int, m.groups())
    dt = pd.Timestamp(year=yyyy, month=mm, day=dd, hour=hh, minute=mi, tz=ZONE)
    is_midnight = (hh == 0 and mi == 0)
    return dt, is_midnight


def recover_cafef_2024_2025(
    tickers: list[str],
    cache_path: Path,
    *,
    force: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Scan CafeF Ajax pages for all 7 banks covering 2024-08-01 .. 2025-12-31.
    Strictly discards any >= 2026-01-01 item immediately (never stored).
    Separates exact-intraday articles (recoverable) from 00:00 date-only notices (unverifiable).
    """
    stats_path = cache_path.with_suffix(".stats.json")
    if cache_path.exists() and stats_path.exists() and not force:
        return pd.read_parquet(cache_path), json.loads(stats_path.read_text(encoding="utf-8"))

    lo = pd.Timestamp("2024-08-01 00:00:00", tz=ZONE)
    hi = pd.Timestamp("2025-12-31 23:59:59", tz=ZONE)
    ingested_at = pd.Timestamp("2025-12-31 23:59:59", tz=ZONE)

    recovered: list[dict[str, Any]] = []
    gap_audit = {
        "2024-09": {"exact_intraday": 0, "midnight_only": 0},
        "2025-11": {"exact_intraday": 0, "midnight_only": 0},
        "total_2024_08_to_2025_12_exact_intraday": 0,
        "total_2024_08_to_2025_12_midnight_only": 0,
    }
    seen_urls: set[str] = set()

    for tk in tickers:
        for page in range(1, 14):
            r = requests.get(
                CAFEF_AJAX,
                params={"symbol": tk, "floorID": 0, "configID": 0, "PageIndex": page, "PageSize": 50, "Type": 2},
                headers=HEADERS,
                timeout=15,
            )
            r.raise_for_status()
            soup = BeautifulSoup(r.text, "html.parser")
            lis = soup.select("ul.News_Title_Link li")
            if not lis:
                break
            oldest_on_page = None
            for li in lis:
                t_el = li.select_one("span.timeTitle")
                a_el = li.select_one("a")
                if not t_el or not a_el:
                    continue
                dt, is_midnight = _parse_cafef_time(t_el.get_text(strip=True))
                if dt is None:
                    continue
                oldest_on_page = dt if oldest_on_page is None else min(oldest_on_page, dt)
                # Strict test lock: immediately ignore anything >= 2026-01-01
                if dt > hi or dt < lo:
                    continue
                ym = dt.strftime("%Y-%m")
                if is_midnight:
                    gap_audit["total_2024_08_to_2025_12_midnight_only"] += 1
                    if ym in gap_audit:
                        gap_audit[ym]["midnight_only"] += 1
                    continue

                gap_audit["total_2024_08_to_2025_12_exact_intraday"] += 1
                if ym in gap_audit:
                    gap_audit[ym]["exact_intraday"] += 1

                href = (a_el.get("href") or "").strip().split("?")[0]
                full_url = canonical_url(href if href.startswith("http") else f"https://cafef.vn{href}")
                title = clean_text(a_el.get_text(" ", strip=True))
                if not title or full_url in seen_urls:
                    continue
                seen_urls.add(full_url)

                aliases = load_research_config().get("issuer_aliases", {})
                linked = assign_ticker_candidates({"title": title, "lead": "", "body": title}, aliases)
                if tk not in linked:
                    linked = [tk] + [x for x in linked if x != tk]
                aid = generate_article_id(full_url)
                raw_sha = hashlib.sha256(f"{full_url}|{dt.isoformat()}|{title}".encode("utf-8")).hexdigest()
                recovered.append({
                    "article_id": aid,
                    "url": full_url,
                    "source": "cafef",
                    "title": title,
                    "lead": "",
                    "body": title,
                    "published_at": dt,
                    "crawled_at": ingested_at,
                    "ticker_candidates": linked,
                    "tickers": linked,
                    "canonical_url": full_url,
                    "cluster_id": aid,
                    "source_url": full_url,
                    "source_id": aid,
                    "raw_sha256": raw_sha,
                    "version": raw_sha[:16],
                    "ingested_at": ingested_at,
                    "run_id": "stage3_cafef_recovery",
                })
            if oldest_on_page is not None and oldest_on_page < lo:
                break
            time.sleep(0.25)

    df_rec = pd.DataFrame(recovered).drop_duplicates("canonical_url").sort_values("published_at") if recovered else pd.DataFrame()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df_rec.to_parquet(cache_path, index=False)
    stats_path.write_text(json.dumps(gap_audit, indent=2), encoding="utf-8")
    return df_rec, gap_audit


def run_stage3_audit(*, root: Path = ROOT_DIR, fetch: bool = False) -> dict[str, Any]:
    cfg = load_research_config()
    tickers = cfg["tickers"]["state_owned"] + cfg["tickers"]["private"]
    out_dir = root / "outputs" / "tables" / "audit"
    out_dir.mkdir(parents=True, exist_ok=True)

    tr = pd.read_parquet(root / "data/processed/train/news.parquet").assign(split="train")
    va = pd.read_parquet(root / "data/processed/validation/news.parquet").assign(split="validation")
    cur = pd.concat([tr, va], ignore_index=True)

    cw_pat = re.compile(r"^\s*C[A-Z]{3}\d{4}\s*:", re.IGNORECASE)
    cw_train = int(tr["title"].astype(str).str.match(cw_pat).sum())
    cw_val = int(va["title"].astype(str).str.match(cw_pat).sum())

    rec_cache = root / "data/interim/audit/recovered_cafef_news_2024_2025.parquet"
    rec_df, gap_audit = recover_cafef_2024_2025(tickers, rec_cache, force=fetch)

    existing_urls = set(cur["canonical_url"].astype(str))
    new_rec = rec_df[~rec_df["canonical_url"].astype(str).isin(existing_urls)].copy() if not rec_df.empty else pd.DataFrame()
    new_rec_ym = pd.to_datetime(new_rec["published_at"]).dt.strftime("%Y-%m").value_counts().sort_index().to_dict() if not new_rec.empty else {}

    # Check monthly coverage AFTER merging new_rec (strictly train <= 2024-12-31, val 2025)
    combined = pd.concat([cur, new_rec], ignore_index=True) if not new_rec.empty else cur.copy()
    comb_ym = pd.to_datetime(combined["published_at"]).dt.strftime("%Y-%m").value_counts()
    missing_train_after = [m for m in pd.period_range("2020-01", "2024-12", freq="M").strftime("%Y-%m") if comb_ym.get(m, 0) == 0]
    missing_val_after = [m for m in pd.period_range("2025-01", "2025-12", freq="M").strftime("%Y-%m") if comb_ym.get(m, 0) == 0]

    summary = {
        "before_train_rows": int(len(tr)),
        "before_validation_rows": int(len(va)),
        "covered_warrant_noise_train": cw_train,
        "covered_warrant_noise_val": cw_val,
        "duplicate_article_id": int(cur.duplicated("article_id").sum()),
        "duplicate_canonical_url": int(cur.duplicated("canonical_url").sum()),
        "duplicate_normalized_titles_distinct_events": int(cur["title"].str.lower().str.strip().duplicated().sum()),
        "cafef_2024_08_to_2025_12_scan": gap_audit,
        "recovered_unique_exact_intraday_articles": int(len(rec_df)),
        "net_new_articles_not_in_existing": int(len(new_rec)),
        "net_new_by_month": new_rec_ym,
        "missing_train_months_before": ["2024-09"],
        "missing_train_months_after_recovery": missing_train_after,
        "missing_val_months_before": ["2025-11"],
        "missing_val_months_after_recovery": missing_val_after,
    }
    (out_dir / "stage3_news_integrity_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    run_stage3_audit(fetch=True)
