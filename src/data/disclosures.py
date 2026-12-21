"""
Module thu thập, chuẩn hóa công bố thông tin (Corporate Disclosures / CBTT).
Nguồn: Cổng công bố thông tin HOSE và chuyên mục Quan hệ cổ đông (IR) của 7 ngân hàng.
"""

from datetime import date
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional
from uuid import UUID

from bs4 import BeautifulSoup
import pandas as pd

from src.data.events import classify_event_type
from src.data.news import (
    BaseNewsSource,
    clean_text,
    generate_article_id,
    parse_vn_datetime,
)
from src.data.phase02 import HOSE_LISTING_DATES, ZONE, stage, window
from src.utils.logger import setup_logger
from src.utils.paths import PROCESSED_DATA_DIR, ROOT_DIR

logger = setup_logger("disclosures")


def classify_disclosure_event_type(category: Any, title: str) -> str:
    """Map HOSE category ID and Vietnamese title causally to canonical event_type."""
    if str(category) == "203":
        return "earnings"
    return classify_event_type(str(category or ""), title or "")


def _extract_attachment_urls(summary_soup: BeautifulSoup, item: Dict[str, Any]) -> List[str]:
    urls: List[str] = []
    for a in summary_soup.select("a[href]"):
        href = (a.get("href") or "").strip()
        if href and href not in urls:
            urls.append(href)
    link = (item.get("link") or "").strip() if isinstance(item.get("link"), str) else ""
    if link and link not in urls:
        urls.append(link)
    for key in ("files", "listFile", "attachments", "newsFiles", "fileAttach"):
        entries = item.get(key)
        if isinstance(entries, list):
            for entry in entries:
                if isinstance(entry, dict):
                    u = (
                        entry.get("url")
                        or entry.get("fileUrl")
                        or entry.get("filePath")
                        or entry.get("path")
                        or ""
                    ).strip()
                    if u and u not in urls:
                        urls.append(u)
                elif isinstance(entry, str) and entry.strip() and entry.strip() not in urls:
                    urls.append(entry.strip())
    return urls


def _validate_hose_item(
    item: Dict[str, Any],
    *,
    expected_id: int,
    expected_ticker: str,
    expected_dt: pd.Timestamp,
    start: pd.Timestamp,
    end: pd.Timestamp,
    expected_related_id: Optional[int] = None,
) -> tuple[pd.Timestamp, str, List[str]]:
    """Validate a HOSE notice JSON object against candidate metadata and PIT rules.

    Handles actual api.hsx.vn quirks verified on 3,501 raw records:
    - `code` is null on list/detail items (`relatedId` links the issuer; `code` is checked if populated).
    - `approvedDate` on pre-April-2024 records reflects HOSE's April 2024 CMS migration timestamp,
      whereas `createdDate == postedDate` holds the original exchange posting timestamp.
    """
    if item.get("id") != expected_id:
        raise ValueError("issuer or ID mismatch")
    item_code = item.get("code")
    if item_code not in (None, "") and str(item_code).strip().upper() != expected_ticker:
        raise ValueError("issuer or ID mismatch")
    if expected_related_id is not None and item.get("relatedId") not in (None, expected_related_id):
        raise ValueError("issuer relatedId mismatch")

    if bool(item.get("deleted")) or item.get("updatedDate"):
        raise ValueError("deleted or revised")

    posted_epoch = item.get("postedDate")
    if not isinstance(posted_epoch, (int, float)) or posted_epoch <= 0:
        raise ValueError("unconfirmed release")
    created_epoch = item.get("createdDate")
    if created_epoch is not None and created_epoch != posted_epoch:
        raise ValueError("createdDate differs from postedDate")
    approved_epoch = item.get("approvedDate")
    if approved_epoch is not None and approved_epoch < posted_epoch:
        raise ValueError("approvedDate precedes postedDate")

    dt = pd.to_datetime(int(posted_epoch), unit="s", utc=True).tz_convert(ZONE)
    if dt != expected_dt or not (start <= dt <= end):
        raise ValueError("timestamp mismatch")
    if dt.hour == 0 and dt.minute == 0 and dt.second == 0:
        raise ValueError("date_only_midnight_timestamp")

    min_hose_date: Optional[date] = HOSE_LISTING_DATES.get(expected_ticker)
    if min_hose_date is not None and dt.date() < min_hose_date:
        raise ValueError("pre_hose_listing")

    summary_soup = BeautifulSoup(item.get("summary") or "", "html.parser")
    body = clean_text(summary_soup.get_text(" ", strip=True))
    attachments = _extract_attachment_urls(summary_soup, item)
    is_cat203_filing = int(item.get("catId") or 0) == 203 and bool(item.get("rawId")) and bool(item.get("title"))
    if not body and not attachments and not is_cat203_filing:
        raise ValueError("missing body, attachment verification required")

    return dt, body, attachments


class HOSEDisclosureSource(BaseNewsSource):
    """Bộ bóc tách công bố thông tin từ Cổng thông tin Sở GDCK TP.HCM (HOSE)."""

    def __init__(self):
        super().__init__("hose_cbtt", rate_limit_delay=2.0)

    def parse_html(self, html_content: str, url: str) -> Dict[str, Any]:
        soup = BeautifulSoup(html_content, "html.parser")

        title_tag = soup.find(class_=re.compile(r"(title|headline|subject)", re.I))
        title = clean_text(title_tag.get_text()) if title_tag else ""

        date_tag = soup.find(class_=re.compile(r"(date|publish|time)", re.I))
        date_raw = date_tag.get_text().strip() if date_tag else ""
        pub_dt = parse_vn_datetime(date_raw)

        body_div = soup.find(class_=re.compile(r"(content|detail|article)", re.I))
        body = clean_text(body_div.get_text()) if body_div else ""

        return {
            "article_id": generate_article_id(url),
            "url": url,
            "source": self.name,
            "title": title,
            "lead": "",
            "body": body,
            "published_at": pub_dt,
            "crawled_at": pd.Timestamp.now(tz="Asia/Ho_Chi_Minh"),
        }


def save_disclosures(df_disclosures: pd.DataFrame) -> Path:
    """Lưu trữ bảng công bố thông tin đã chuẩn hóa vào data/processed/disclosures.parquet."""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DATA_DIR / "disclosures.parquet"

    if df_disclosures is None or df_disclosures.empty:
        cols = [
            "article_id",
            "ticker_candidates",
            "title",
            "lead",
            "body",
            "source",
            "url",
            "published_at",
            "crawled_at",
        ]
        df_empty = pd.DataFrame(columns=cols)
        df_empty.to_parquet(out_path, index=False)
        return out_path

    df_disclosures.to_parquet(out_path, index=False)
    logger.info(f"Đã lưu bảng CBTT: {out_path} ({len(df_disclosures)} bản ghi)")
    return out_path


def crawl_disclosures(directory, *, as_of, snapshot: Optional[str] = None):
    """Paginate HOSE (or reuse an audited snapshot) and reconcile notice details."""
    import time
    import requests
    from src.data import hose

    start, end = window(as_of)
    if snapshot:
        run_hex = UUID(snapshot).hex
        inventory = ROOT_DIR / "data" / "interim" / "hose" / run_hex
    else:
        inventory = hose.collect(as_of=end)
    hose.audit(inventory.name, as_of=end)

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    raw = directory / "raw"
    raw.mkdir(exist_ok=True)
    ingested_at = min(pd.Timestamp.now(tz=ZONE), end)
    accepted, rejected = [], []

    for row in pd.read_parquet(inventory / "candidates.parquet").itertuples():
        try:
            time.sleep(1.5)
            res = requests.get(row.detail_url, timeout=25, allow_redirects=False)
            if res.status_code != 200:
                raise ValueError(f"HTTP {res.status_code}")
            digest = hashlib.sha256(res.content).hexdigest()
            (raw / digest).write_bytes(res.content)
            item = res.json()["data"]
            dt, body, attachments = _validate_hose_item(
                item,
                expected_id=int(row.news_id),
                expected_ticker=str(row.ticker),
                expected_dt=pd.Timestamp(row.posted_at_candidate).tz_convert(ZONE),
                start=start,
                end=end,
            )
            cat = getattr(row, "category", item.get("catId"))
            accepted.append(
                dict(
                    ticker=row.ticker,
                    disclosure_id=str(row.news_id),
                    source_id=str(row.news_id),
                    source="HOSE",
                    source_url=row.detail_url,
                    title=clean_text(row.title),
                    body=body,
                    category=cat,
                    event_type=classify_disclosure_event_type(cat, row.title),
                    published_at=dt,
                    version=digest,
                    attachment_urls=attachments,
                    attachment_hashes=[],
                    raw_sha256=digest,
                    run_id=directory.name,
                    inventory_id=inventory.name,
                    ingested_at=ingested_at,
                )
            )
        except (ValueError, KeyError, TypeError, requests.RequestException) as exc:
            rejected.append(dict(ticker=row.ticker, source_id=str(row.news_id), reason=str(exc)))

    pd.DataFrame(rejected, columns=["ticker", "source_id", "reason"]).to_parquet(
        directory / "rejected_disclosures.parquet", index=False
    )
    if not accepted:
        raise ValueError("No eligible notices. Review rejected_disclosures.parquet")
    return stage(pd.DataFrame(accepted), directory, "disclosures", "published_at", as_of=end)


def stage_from_hose_raw(
    snapshot: str,
    directory: Path,
    *,
    as_of,
    data_root: Path = ROOT_DIR / "data",
) -> Dict[str, Any]:
    """Offline reconciliation of an audited HOSE raw page snapshot without extra network requests."""
    from src.data import hose

    start, end = window(as_of)
    run_hex = UUID(snapshot).hex
    hose.audit(run_hex, as_of=end, root=data_root)

    interim_dir = Path(data_root) / "interim" / "hose" / run_hex
    raw_dir = Path(data_root) / "raw" / "hose" / run_hex
    candidates = pd.read_parquet(interim_dir / "candidates.parquet")

    # Index raw items by (raw_page_sha256, id)
    raw_lookup: Dict[tuple[str, int], Dict[str, Any]] = {}
    for page_sha in candidates["source"].unique():
        page_path = raw_dir / f"{page_sha}.json"
        payload = json.loads(page_path.read_text(encoding="utf8"))
        for item in payload.get("data", {}).get("list", []):
            if isinstance(item, dict) and isinstance(item.get("id"), int):
                raw_lookup[(page_sha, item["id"])] = item

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    ingested_at = min(pd.Timestamp.now(tz=ZONE), end)
    accepted, rejected = [], []

    for row in candidates.itertuples():
        item = raw_lookup.get((row.source, int(row.news_id)))
        if item is None:
            rejected.append(dict(ticker=row.ticker, source_id=str(row.news_id), reason="missing_in_raw_page"))
            continue
        try:
            dt, body, attachments = _validate_hose_item(
                item,
                expected_id=int(row.news_id),
                expected_ticker=str(row.ticker),
                expected_dt=pd.Timestamp(row.posted_at_candidate).tz_convert(ZONE),
                start=start,
                end=end,
            )
            cat = getattr(row, "category", item.get("catId"))
            item_digest = hashlib.sha256(
                json.dumps(item, sort_keys=True, ensure_ascii=False).encode("utf8")
            ).hexdigest()
            accepted.append(
                dict(
                    ticker=row.ticker,
                    disclosure_id=str(row.news_id),
                    source_id=str(row.news_id),
                    source="HOSE",
                    source_url=row.detail_url,
                    title=clean_text(row.title),
                    body=body,
                    category=cat,
                    event_type=classify_disclosure_event_type(cat, row.title),
                    published_at=dt,
                    version=item_digest,
                    attachment_urls=attachments,
                    attachment_hashes=[],
                    raw_sha256=row.source,
                    run_id=directory.name,
                    inventory_id=run_hex,
                    ingested_at=ingested_at,
                )
            )
        except (ValueError, KeyError, TypeError) as exc:
            rejected.append(dict(ticker=row.ticker, source_id=str(row.news_id), reason=str(exc)))

    pd.DataFrame(rejected, columns=["ticker", "source_id", "reason"]).to_parquet(
        directory / "rejected_disclosures.parquet", index=False
    )
    if not accepted:
        raise ValueError("No eligible notices in offline HOSE snapshot.")
    return stage(pd.DataFrame(accepted), directory, "disclosures", "published_at", as_of=end)
