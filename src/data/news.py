"""
Module thu thập, làm sạch và chuẩn hóa tin tức tài chính tiếng Việt (News Processing).
Nguồn: CafeF, Vietstock, VnEconomy, Tin nhanh chứng khoán.
Hỗ trợ MinHash gần trùng, lọc Look-ahead qua published_at múi giờ Việt Nam (+07:00).
"""

import hashlib
import os
import re
import sys
import unicodedata
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv

from src.utils.assert_no_future import assert_no_future
from src.utils.config import load_config, load_research_config
from src.utils.logger import setup_logger
from src.utils.paths import FIGURES_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR, TABLES_DIR, RESEARCH_DATA_DIR, QUALITY_DIR

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

logger = setup_logger("news")


def clean_text(text: str) -> str:
    """Làm sạch văn bản: chuẩn hóa Unicode NFC, loại bỏ ký tự rác và khoảng trắng thừa."""
    if not text:
        return ""
    # Chuẩn hóa Unicode sang dạng dựng sẵn NFC
    text = unicodedata.normalize("NFC", text)
    # Loại bỏ thẻ HTML còn sót
    text = re.sub(r"<[^>]+>", " ", text)
    # Loại bỏ khoảng trắng thừa
    text = re.sub(r"\s+", " ", text).strip()
    return text


def generate_article_id(url: str) -> str:
    """Tạo ID duy nhất cho bài viết dựa trên băm SHA-256 của URL."""
    return hashlib.sha256(canonical_url(url).encode()).hexdigest()


def canonical_url(url):
    from urllib.parse import urlsplit, urlunsplit, parse_qsl, urlencode
    u = urlsplit(url.strip())
    params = [(k, v) for k, v in parse_qsl(u.query, keep_blank_values=True)
              if not k.lower().startswith("utm_") and k.lower() not in {"fbclid", "gclid"}]
    return urlunsplit((u.scheme.lower(), u.netloc.lower(), u.path, urlencode(params), ""))


def parse_vn_datetime(date_str):
    """Only explicit publication instants. The two publisher templates use ICT."""
    if not isinstance(date_str, str):
        return None
    value = " ".join(date_str.split())
    zone = "Asia/Ho_Chi_Minh"
    for fmt in ("%d-%m-%Y - %I:%M %p", "%d/%m/%Y %H:%M", "%d/%m/%Y %H:%M:%S",
                "%d-%m-%Y %H:%M", "%d-%m-%Y - %H:%M"):
        try:
            return pd.Timestamp(datetime.strptime(value, fmt), tz=zone)
        except ValueError:
            pass
    if re.fullmatch(r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d(?::\d\d(?:\.\d+)?)?(?:Z|[+-]\d\d:\d\d)?", value):
        try:
            stamp = pd.Timestamp(value)
            return stamp.tz_convert(zone) if stamp.tzinfo else stamp.tz_localize(zone)
        except ValueError:
            pass
    return None


def get_shingles(text: str, k: int = 3) -> Set[str]:
    """Tạo tập word k-grams (shingles) cho thuật toán MinHash / Jaccard."""
    words = re.findall(r"\w+", text.lower())
    if len(words) < k:
        return {" ".join(words)}
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def jaccard_similarity(set_a: Set[str], set_b: Set[str]) -> float:
    """Tính độ tương đồng Jaccard giữa 2 tập shingle."""
    if not set_a or not set_b:
        return 0.0
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return intersection / union if union > 0 else 0.0


class BaseNewsSource(ABC):
    """Lớp cơ sở trừu tượng cho tất cả các nguồn thu thập tin tức và công bố thông tin."""

    def __init__(self, name: str, rate_limit_delay: float = 1.5):
        self.name = name
        self.rate_limit_delay = rate_limit_delay
        self.headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                          "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36 (Student Research Project)"
        }

    @abstractmethod
    def parse_html(self, html_content: str, url: str) -> Dict[str, Any]:
        """Trích xuất tiêu đề, sa-pô (lead), thân bài và ngày đăng từ HTML bài viết."""
        pass


class CafeFSource(BaseNewsSource):
    """Bộ bóc tách tin tức từ CafeF."""

    def __init__(self):
        super().__init__("cafef", rate_limit_delay=1.5)

    def parse_html(self, html_content: str, url: str) -> Dict[str, Any]:
        soup = BeautifulSoup(html_content, "html.parser")

        # Tiêu đề
        title_tag = soup.find("h1", class_=re.compile(r"title", re.I))
        title = clean_text(title_tag.get_text()) if title_tag else ""

        # Ngày đăng
        date_tag = soup.find(class_=re.compile(r"(pdate|date|time)", re.I))
        date_raw = date_tag.get_text().strip() if date_tag else ""
        pub_dt = parse_vn_datetime(date_raw)

        # Lead / Sapo
        sapo_tag = soup.find(class_=re.compile(r"(sapo|summary)", re.I))
        lead = clean_text(sapo_tag.get_text()) if sapo_tag else ""

        # Nội dung
        body_div = soup.find(class_=re.compile(r"(contentdetail|detail-content|body)", re.I))
        body = ""
        if body_div:
            # Xóa quảng cáo bên trong
            for ad in body_div.find_all(class_=re.compile(r"(banner|ad|relate)", re.I)):
                ad.decompose()
            body = clean_text(body_div.get_text())

        return {
            "article_id": generate_article_id(url),
            "url": url,
            "source": self.name,
            "title": title,
            "lead": lead,
            "body": body,
            "published_at": pub_dt,
            "crawled_at": pd.Timestamp.now(tz="Asia/Ho_Chi_Minh"),
        }


class VietstockSource(BaseNewsSource):
    """Bộ bóc tách tin tức từ Vietstock."""

    def __init__(self):
        super().__init__("vietstock", rate_limit_delay=1.5)

    def parse_html(self, html_content: str, url: str) -> Dict[str, Any]:
        soup = BeautifulSoup(html_content, "html.parser")

        title_tag = soup.find("h1", class_=re.compile(r"(article-title|title)", re.I))
        title = clean_text(title_tag.get_text()) if title_tag else ""

        date_tag = soup.find(class_=re.compile(r"(date|time)", re.I))
        date_raw = date_tag.get_text().strip() if date_tag else ""
        pub_dt = parse_vn_datetime(date_raw)

        sapo_tag = soup.find(class_=re.compile(r"(article-summary|summary|lead)", re.I))
        lead = clean_text(sapo_tag.get_text()) if sapo_tag else ""

        body_div = soup.find(class_=re.compile(r"(article-content|content)", re.I))
        body = ""
        if body_div:
            for ad in body_div.find_all(class_=re.compile(r"(ad|banner|recommend)", re.I)):
                ad.decompose()
            body = clean_text(body_div.get_text())

        return {
            "article_id": generate_article_id(url),
            "url": url,
            "source": self.name,
            "title": title,
            "lead": lead,
            "body": body,
            "published_at": pub_dt,
            "crawled_at": pd.Timestamp.now(tz="Asia/Ho_Chi_Minh"),
        }


def assign_ticker_candidates(article: Dict[str, Any], tickers_map: Dict[str, List[str]]) -> List[str]:
    """Xác định danh sách mã chứng khoán liên quan đến bài viết.

    Args:
        article: Dict bài viết (title, lead, body).
        tickers_map: Dict mã -> danh sách từ khóa (ví dụ: 'VCB': ['VCB', 'Vietcombank', 'Ngoại thương']).

    Returns:
        Danh sách các mã chứng khoán được nhắc đến.
    """
    text_to_search = f"{article.get('title', '')} {article.get('lead', '')} {article.get('body', '')[:500]}".lower()
    matched = []
    for ticker, kws in tickers_map.items():
        for kw in kws:
            pattern = r"\b" + re.escape(kw.lower()) + r"\b"
            if re.search(pattern, text_to_search):
                matched.append(ticker)
                break
    return matched


def clean_and_deduplicate_news(
    raw_articles: List[Dict[str, Any]],
    tickers_map: Optional[Dict[str, List[str]]] = None,
    similarity_threshold: float = 0.85
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Làm sạch, lọc bài viết không hợp lệ và khử trùng lặp (Exact + MinHash).

    Args:
        raw_articles: Danh sách bài viết thô trích xuất.
        tickers_map: Bản đồ mã và từ khóa để lọc liên quan.
        similarity_threshold: Ngưỡng Jaccard xem là trùng gần.

    Returns:
        Tuple (df_valid, df_rejected)
    """
    if not raw_articles:
        empty_cols = ["article_id", "ticker_candidates", "title", "lead", "body", "source", "url", "published_at", "crawled_at"]
        return pd.DataFrame(columns=empty_cols), pd.DataFrame(columns=empty_cols + ["rejection_reason"])

    if tickers_map is None:
        tickers_map = load_research_config()["issuer_aliases"]

    valid_list = []
    rejected_list = []

    seen_ids = set()
    buckets = {}
    signatures = {}

    for item in raw_articles:
        art_id = item.get("article_id") or generate_article_id(item.get("url", ""))
        title = clean_text(item.get("title", ""))
        body = clean_text(item.get("body", ""))
        lead = clean_text(item.get("lead", ""))
        pub_at = item.get("published_at")

        # 1. Kiểm tra ngày đăng hợp lệ (Bắt buộc)
        if pub_at is None or pd.isna(pub_at):
            rej = dict(item)
            rej["rejection_reason"] = "MISSING_OR_INVALID_PUBLISHED_AT"
            rejected_list.append(rej)
            continue

        # 2. Kiểm tra độ dài nội dung tối thiểu
        if len(title) < 5 or (len(body) < 20 and len(lead) < 20):
            rej = dict(item)
            rej["rejection_reason"] = "BODY_TOO_SHORT"
            rejected_list.append(rej)
            continue

        # 3. Trùng lặp tuyệt đối (URL / article_id)
        if art_id in seen_ids:
            rej = dict(item)
            rej["rejection_reason"] = "EXACT_DUPLICATE_ID"
            rejected_list.append(rej)
            continue

        # 4. Kiểm tra liên quan đến danh mục ngân hàng
        item_copy = dict(item)
        item_copy["title"] = title
        item_copy["lead"] = lead
        item_copy["body"] = body
        item_copy["article_id"] = art_id
        matched_tickers = assign_ticker_candidates(item_copy, tickers_map)

        if not matched_tickers:
            rej = dict(item)
            rej["rejection_reason"] = "NOT_RELEVANT_TO_BANK_PORTFOLIO"
            rejected_list.append(rej)
            continue

        item_copy["ticker_candidates"] = matched_tickers

        # 5. Khử trùng lặp gần (MinHash / Jaccard similarity trên tiêu đề + lead)
        text_signature = get_shingles(f"{title} {lead}", k=3)
        is_near_dup = False
        bands = minhash_bands(text_signature)
        candidates = set().union(*(buckets.get(key, set()) for key in bands))
        for prev_id in sorted(candidates):
            prev_shingles = signatures[prev_id]
            sim = jaccard_similarity(text_signature, prev_shingles)
            if sim >= similarity_threshold:
                is_near_dup = True
                rej = dict(item_copy)
                rej["rejection_reason"] = f"NEAR_DUPLICATE_OF_{prev_id}_SIM_{sim:.2f}"
                rejected_list.append(rej)
                break

        if is_near_dup:
            continue

        # Hợp lệ
        seen_ids.add(art_id)
        signatures[art_id] = text_signature
        for key in bands:
            buckets.setdefault(key, set()).add(art_id)
        item_copy["article_id"] = art_id
        valid_list.append(item_copy)

    df_valid = pd.DataFrame(valid_list)
    df_rejected = pd.DataFrame(rejected_list)

    total_in = len(raw_articles)
    total_valid = len(df_valid)
    rej_rate = ((total_in - total_valid) / total_in * 100) if total_in > 0 else 0.0

    logger.info(
        f"Làm sạch tin tức hoàn tất: {total_valid}/{total_in} bài hợp lệ. "
        f"Tỷ lệ bị loại: {rej_rate:.1f}% ({len(df_rejected)} bài)."
    )

    return df_valid, df_rejected


def generate_coverage_report(
    news_df: pd.DataFrame,
    tickers: List[str],
    output_csv: Path,
    output_png: Optional[Path] = None,
) -> pd.DataFrame:
    """Tạo ma trận số lượng bài viết theo mã và theo tháng (Heatmap Coverage Report).

    Args:
        news_df: DataFrame tin tức hợp lệ (chứa ticker_candidates, published_at).
        tickers: Danh sách mã cần theo dõi.
        output_csv: Đường dẫn lưu CSV.
        output_png: Đường dẫn lưu heatmap PNG.

    Returns:
        DataFrame ma trận độ phủ (Ticker x Tháng).
    """
    if news_df.empty:
        df_empty = pd.DataFrame(index=tickers)
        df_empty.to_csv(output_csv)
        return df_empty

    # Bung mã từ list ticker_candidates
    rows = []
    for _, r in news_df.iterrows():
        dt = pd.to_datetime(r["published_at"])
        month_str = dt.strftime("%Y-%m")
        cand = r["ticker_candidates"]
        if isinstance(cand, list):
            for t in cand:
                if t in tickers:
                    rows.append({"ticker": t, "month": month_str, "article_id": r["article_id"]})
        elif isinstance(cand, str) and cand in tickers:
            rows.append({"ticker": cand, "month": month_str, "article_id": r["article_id"]})

    if not rows:
        matrix = pd.DataFrame(0, index=tickers, columns=["2020-01"])
    else:
        df_flat = pd.DataFrame(rows)
        matrix = df_flat.pivot_table(
            index="ticker",
            columns="month",
            values="article_id",
            aggfunc="count",
            fill_value=0
        )
        matrix = matrix.reindex(tickers).fillna(0).astype(int)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    matrix.to_csv(output_csv, encoding="utf-8-sig")
    logger.info(f"Đã lưu báo cáo độ phủ tin tức: {output_csv}")

    # Vẽ heatmap nếu có đường dẫn ảnh
    if output_png:
        try:
            import matplotlib.pyplot as plt
            output_png.parent.mkdir(parents=True, exist_ok=True)

            plt.figure(figsize=(16, 6))
            plt.imshow(matrix.values, cmap="YlGnBu", aspect="auto")
            plt.colorbar(label="Số lượng bài viết")
            plt.yticks(range(len(matrix.index)), matrix.index)
            plt.xticks(range(len(matrix.columns)), matrix.columns, rotation=90)
            plt.title("Độ phủ Tin tức theo Mã Ngân hàng và Tháng (News Coverage Heatmap)")
            plt.tight_layout()
            plt.savefig(output_png, dpi=200)
            plt.close()
            logger.info(f"Đã vẽ biểu đồ độ phủ: {output_png}")
        except Exception as e:
            logger.warning(f"Không thể vẽ biểu đồ heatmap tin tức ({e})")

    return matrix

from functools import lru_cache


@lru_cache(maxsize=1)
def _seed():
    return load_research_config()["project"]["seed"]


def minhash_bands(shingles):
    """64 deterministic MinHash permutations grouped into 16 bands."""
    if not shingles:
        return []
    values = np.asarray([int.from_bytes(hashlib.sha256(x.encode()).digest()[:4], "big")
                         for x in shingles], dtype=np.uint64)
    rng = np.random.default_rng(_seed())
    a, b = rng.integers(1, 2**32 - 1, size=(2, 64), dtype=np.uint64)
    sig = ((values[:, None] * a + b) % 4294967291).min(axis=0)
    return [(i, tuple(group)) for i, group in enumerate(sig.reshape(16, 4))]

def crawl_cafef(tickers, directory, *, as_of, max_pages=300):
    """Fetch publisher pages and reconcile feed timestamps with article HTML."""
    from time import sleep
    from urllib.parse import urljoin, urlsplit
    from src.data.phase02 import window, stage, ZONE

    start, end = window(as_of)
    directory.mkdir(parents=True, exist_ok=True)
    raw = directory / "raw"
    raw.mkdir(exist_ok=True)
    articles, rejected = [], []
    parser = CafeFSource()
    endpoint = "https://cafef.vn/du-lieu/Ajax/PageNew/News.ashx"

    def fetch(url, **params):
        sleep(1.5)
        res = requests.get(url, params=params, timeout=25, allow_redirects=False)
        if res.status_code != 200:
            raise ValueError(f"HTTP {res.status_code}")
        digest = hashlib.sha256(res.content).hexdigest()
        (raw / digest).write_bytes(res.content)
        return res, digest

    for ticker in tickers:
        seen = set()
        for page in range(1, max_pages + 1):
            try:
                response, digest = fetch(endpoint, Symbol=ticker, NewsType=0, PageIndex=page, PageSize=30)
                items = response.json()["Data"]
                if not isinstance(items, list) or digest in seen:
                    raise ValueError("invalid or repeated page")
                if not items:
                    break
                seen.add(digest)
            except (requests.RequestException, KeyError, ValueError, TypeError) as exc:
                rejected.append(dict(ticker=ticker, page=page, reason=str(exc)))
                break
            times = []
            for item in items:
                link = item.get("LinkDetail") or ""
                url = canonical_url(urljoin("https://cafef.vn", link))
                try:
                    stamp = re.fullmatch(r"/Date\((\d+)(?:[+-]\d{4})?\)/", str(item.get("DeployDate")))
                    if not stamp:
                        raise ValueError("invalid DeployDate")
                    posted = pd.to_datetime(int(stamp[1]), unit="ms", utc=True).tz_convert(ZONE)
                    times.append(posted)
                    if not start <= posted <= end:
                        continue
                    if not link or urlsplit(url).netloc != "cafef.vn" or not url.startswith("https://"):
                        raise ValueError("invalid article URL")
                    article, content_hash = fetch(url)
                    html = article.content.decode("utf8")
                    record = parser.parse_html(html, url)
                    published = record["published_at"]
                    if published is None or published.floor("min") != posted.floor("min"):
                        raise ValueError("unconfirmed publication time")
                    soup = BeautifulSoup(html, "html.parser")
                    for tag in soup.select('meta[property="article:modified_time"],meta[itemprop="dateModified"]'):
                        if parse_vn_datetime(tag.get("content")) != posted:
                            raise ValueError("modified article")
                    record.update(published_at=posted, raw_sha256=content_hash, source_url=url,
                                  source_id=generate_article_id(url), version=content_hash,
                                  ingested_at=record["crawled_at"], run_id=directory.name,
                                  canonical_url=url, feed_hash=digest)
                    articles.append(record)
                except (requests.RequestException, ValueError, OverflowError) as exc:
                    rejected.append(dict(ticker=ticker, page=page, url=url, reason=str(exc)))
            if len(times) == len(items) and max(times) < start:
                break
        else:
            rejected.append(dict(ticker=ticker, reason="page limit reached"))

    articles.sort(key=lambda item: item["published_at"])
    df, excluded = clean_and_deduplicate_news(articles)
    rejected.extend(dict(url=item["url"], reason=item["rejection_reason"])
                    for item in excluded.to_dict("records"))
    pd.DataFrame(rejected, columns=["ticker", "page", "url", "reason"]).to_parquet(
        directory / "rejected_news.parquet", index=False)
    if df.empty:
        raise ValueError("No eligible news. Review rejected_news.parquet")
    df["tickers"] = df["ticker_candidates"]
    df["cluster_id"] = df["article_id"]
    return stage(df, directory, "news", "published_at", as_of=end)


def crawl_vietstock(tickers, directory, *, as_of, max_pages=200):
    """Fetch Vietstock ticker archive pages and reconcile timestamps with article HTML."""
    from time import sleep
    from urllib.parse import urljoin, urlsplit
    from src.data.phase02 import ZONE, stage, window

    start, end = window(as_of)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    raw = directory / "raw_vietstock"
    raw.mkdir(exist_ok=True)
    articles, rejected = [], []
    parser = VietstockSource()
    headers = dict(parser.headers)

    def fetch(url, **params):
        sleep(1.5)
        res = requests.get(url, params=params or None, headers=headers, timeout=25, allow_redirects=False)
        if res.status_code != 200:
            raise ValueError(f"HTTP {res.status_code}")
        digest = hashlib.sha256(res.content).hexdigest()
        (raw / digest).write_bytes(res.content)
        return res, digest

    for ticker in tickers:
        seen_pages = set()
        for page in range(1, max_pages + 1):
            feed_url = f"https://finance.vietstock.vn/{ticker}/tin-tuc-su-kien.htm"
            try:
                response, digest = fetch(feed_url, page=page)
                if digest in seen_pages:
                    raise ValueError("repeated archive page")
                seen_pages.add(digest)
                feed_soup = BeautifulSoup(response.content.decode("utf8", errors="replace"), "html.parser")
                anchors = [
                    a for a in feed_soup.select("a[href]")
                    if re.search(r"/\d{4}/\d{2}/[^\"']+\.htm$", a.get("href") or "")
                ]
                if not anchors:
                    break
            except (requests.RequestException, ValueError) as exc:
                rejected.append(dict(ticker=ticker, page=page, url=feed_url, reason=str(exc)))
                break

            times = []
            seen_urls = set()
            for a in anchors:
                href = a.get("href") or ""
                url = canonical_url(urljoin("https://vietstock.vn", href))
                if url in seen_urls:
                    continue
                seen_urls.add(url)
                try:
                    host = urlsplit(url).netloc.lower()
                    if not (host == "vietstock.vn" or host.endswith(".vietstock.vn")) or not url.startswith("https://"):
                        raise ValueError("invalid article URL")
                    art_res, content_hash = fetch(url)
                    html = art_res.content.decode("utf8", errors="replace")
                    record = parser.parse_html(html, url)
                    published = record["published_at"]
                    if published is None:
                        raise ValueError("unconfirmed publication time")
                    published = published.tz_convert(ZONE)
                    times.append(published)
                    if not (start <= published <= end):
                        continue
                    soup = BeautifulSoup(html, "html.parser")
                    for tag in soup.select('meta[property="article:modified_time"],meta[itemprop="dateModified"]'):
                        mod_dt = parse_vn_datetime(tag.get("content"))
                        if mod_dt is not None and mod_dt.floor("min") != published.floor("min"):
                            raise ValueError("modified article")
                    record.update(
                        published_at=published,
                        raw_sha256=content_hash,
                        source_url=url,
                        source_id=generate_article_id(url),
                        version=content_hash,
                        ingested_at=min(record["crawled_at"], end),
                        run_id=directory.name,
                        canonical_url=url,
                        feed_hash=digest,
                    )
                    articles.append(record)
                except (requests.RequestException, ValueError, OverflowError) as exc:
                    rejected.append(dict(ticker=ticker, page=page, url=url, reason=str(exc)))
            if times and max(times) < start:
                break
        else:
            rejected.append(dict(ticker=ticker, page=max_pages, url="", reason="page limit reached"))

    articles.sort(key=lambda item: item["published_at"])
    df, excluded = clean_and_deduplicate_news(articles)
    rejected.extend(
        dict(ticker="", page=None, url=item["url"], reason=item["rejection_reason"])
        for item in excluded.to_dict("records")
    )
    pd.DataFrame(rejected, columns=["ticker", "page", "url", "reason"]).to_parquet(
        directory / "rejected_vietstock_news.parquet", index=False
    )
    if df.empty:
        raise ValueError("No eligible Vietstock news. Review rejected_vietstock_news.parquet")
    df["tickers"] = df["ticker_candidates"]
    df["cluster_id"] = df["article_id"]
    return stage(df, directory, "vietstock_news", "published_at", as_of=end)


def merge_and_stage_news_frames(
    frames: List[pd.DataFrame],
    directory: Path,
    *,
    as_of,
    similarity_threshold: float = 0.85,
):
    """Chronologically deduplicate across multiple publishers (e.g. CafeF + Vietstock) and stage `news`."""
    from src.data.phase02 import ZONE, eligible, stage, window

    _, end = window(as_of)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    non_empty = [eligible(f, "published_at", as_of=end) for f in frames if f is not None and not f.empty]
    if not non_empty:
        raise ValueError("No eligible news frames to merge")
    combined = pd.concat(non_empty, ignore_index=True).sort_values("published_at", kind="stable")

    raw_records = combined.to_dict("records")
    valid_df, excluded_df = clean_and_deduplicate_news(raw_records, similarity_threshold=similarity_threshold)
    if not excluded_df.empty:
        excluded_df.to_parquet(directory / "rejected_cross_source_news.parquet", index=False)
    if valid_df.empty:
        raise ValueError("All merged news rows were rejected during cross-source deduplication")
    valid_df["tickers"] = valid_df["ticker_candidates"]
    valid_df["cluster_id"] = valid_df["article_id"]
    return stage(valid_df, directory, "news", "published_at", as_of=end)


def parse_dotnet_epoch_ms(raw_date: Any) -> Optional[pd.Timestamp]:
    """Chuyển chuỗi dạng '/Date(1796731620000)/' sang pd.Timestamp múi giờ Asia/Ho_Chi_Minh."""
    if not raw_date:
        return None
    m = re.search(r"(-?\d+)", str(raw_date))
    if not m:
        return None
    try:
        ms = int(m.group(1))
        return pd.to_datetime(ms, unit="ms", utc=True).tz_convert("Asia/Ho_Chi_Minh")
    except Exception:
        return None


class CafeFSymbolNewsClient:
    """Thu thập tin tức & thông báo doanh nghiệp theo mã cổ phiếu từ CafeF AJAX JSON."""

    ENDPOINT = "https://cafef.vn/du-lieu/Ajax/PageNew/News.ashx"

    def __init__(self, rate_limit_delay: float = 0.4, timeout: float = 15.0):
        self.rate_limit_delay = rate_limit_delay
        self.timeout = timeout
        self.headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
            )
        }

    def fetch_page(self, ticker: str, page_index: int = 1, page_size: int = 30) -> List[Dict[str, Any]]:
        """Tải một trang JSON tin tức của mã `ticker`."""
        import time

        if self.rate_limit_delay > 0:
            time.sleep(self.rate_limit_delay)

        params = {
            "Symbol": ticker,
            "NewsType": 0,
            "PageIndex": page_index,
            "PageSize": page_size,
        }
        res = requests.get(self.ENDPOINT, params=params, headers=self.headers, timeout=self.timeout)
        res.raise_for_status()
        payload = res.json()
        items = payload.get("Data") or []

        parsed: List[Dict[str, Any]] = []
        crawled_at = pd.Timestamp.now(tz="Asia/Ho_Chi_Minh")
        for item in items:
            link = str(item.get("LinkDetail") or "").strip()
            if not link:
                continue
            url = f"https://cafef.vn{link}" if link.startswith("/") else link
            title = clean_text(str(item.get("Title") or ""))
            lead = clean_text(str(item.get("SubTitle") or ""))
            pub_dt = parse_dotnet_epoch_ms(item.get("DeployDate"))
            parsed.append({
                "article_id": generate_article_id(url),
                "url": url,
                "source": "cafef_symbol_ajax",
                "source_symbol": ticker,
                "title": title,
                "lead": lead,
                # Giữ body fallback = title khi bản tin công bố ngắn không có sapo
                "body": lead if len(lead) >= 20 else title,
                "published_at": pub_dt,
                "crawled_at": crawled_at,
            })
        return parsed

    def fetch_ticker_history(
        self,
        ticker: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        max_pages: int = 120,
    ) -> List[Dict[str, Any]]:
        """Phân trang lùi thời gian để thu thập tin tức của `ticker` trong [start_date, end_date]."""
        dates = load_research_config()["dates"]["splits"]
        start_date = start_date or dates["train"]["start"]
        end_date = end_date or dates["validation"]["end"]
        if pd.Timestamp(end_date) >= pd.Timestamp(dates["test"]["start"]):
            raise ValueError("Test remains locked.")
        start_ts = pd.Timestamp(f"{start_date} 00:00:00", tz="Asia/Ho_Chi_Minh")
        end_ts = pd.Timestamp(f"{end_date} 23:59:59", tz="Asia/Ho_Chi_Minh")

        collected: List[Dict[str, Any]] = []
        for page in range(1, max_pages + 1):
            try:
                page_items = self.fetch_page(ticker, page_index=page, page_size=30)
            except Exception as exc:
                logger.warning(f"[{ticker}] Lỗi tải trang {page}: {exc}")
                break

            if not page_items:
                break

            valid_dates = [it["published_at"] for it in page_items if it["published_at"] is not None]
            for it in page_items:
                pub = it["published_at"]
                if pub is None or (start_ts <= pub <= end_ts):
                    collected.append(it)

            if valid_dates and min(valid_dates) < start_ts:
                break

        logger.info(f"[{ticker}] Đã thu thập {len(collected)} bản tin thô từ CafeF")
        return collected


def collect_historical_bank_news(
    tickers: Optional[List[str]] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    max_pages_per_ticker: int = 120,
    output_path: Optional[Path] = None,
    rejected_path: Optional[Path] = None,
    coverage_csv: Optional[Path] = None,
    coverage_png: Optional[Path] = None,
    client: Optional[CafeFSymbolNewsClient] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Thu thập, làm sạch, khử trùng lặp tin tức thực tế cho 7 ngân hàng vào data/research/."""
    cfg = load_config()
    tickers_list = tickers or (cfg["tickers"]["state_owned"] + cfg["tickers"]["private"])
    s_date = start_date or cfg["dates"]["start_date"]
    e_date = end_date or load_research_config()["dates"]["splits"]["validation"]["end"]

    fetcher = client or CafeFSymbolNewsClient()
    raw_all: List[Dict[str, Any]] = []
    for t in tickers_list:
        raw_all.extend(
            fetcher.fetch_ticker_history(
                t,
                start_date=s_date,
                end_date=e_date,
                max_pages=max_pages_per_ticker,
            )
        )

    valid_df, rej_df = clean_and_deduplicate_news(raw_all)
    if not valid_df.empty:
        valid_df = valid_df.sort_values("published_at").reset_index(drop=True)

    out_valid = Path(output_path) if output_path else RESEARCH_DATA_DIR / "news_clean.parquet"
    out_rej = Path(rejected_path) if rejected_path else RESEARCH_DATA_DIR / "news_rejected.parquet"
    out_cov_csv = Path(coverage_csv) if coverage_csv else QUALITY_DIR / "news_research_coverage.csv"
    out_cov_png = Path(coverage_png) if coverage_png else FIGURES_DIR / "news_research_coverage_heatmap.png"

    out_valid.parent.mkdir(parents=True, exist_ok=True)
    valid_df.to_parquet(out_valid, index=False)
    rej_df.to_parquet(out_rej, index=False)

    cov_matrix = generate_coverage_report(valid_df, tickers_list, out_cov_csv, out_cov_png)
    logger.info(
        f"Lưu kho tin tức nghiên cứu hoàn tất: {len(valid_df)} bài hợp lệ tại {out_valid}, "
        f"{len(rej_df)} bài bị loại tại {out_rej}"
    )
    return valid_df, rej_df, cov_matrix
