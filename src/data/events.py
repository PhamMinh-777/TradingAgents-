"""
Module thu thập, chuẩn hóa sự kiện doanh nghiệp (Corporate Events).
Phục vụ phân tích sự kiện (Event Study) và xác minh điều chỉnh giá.
"""

import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from src.utils.assert_no_future import assert_no_future
from src.utils.config import load_config
from src.utils.logger import setup_logger
from src.utils.paths import PROCESSED_DATA_DIR, RAW_DATA_DIR, TABLES_DIR

logger = setup_logger("events")


def fetch_raw_events(ticker: str, source: Optional[str] = None, *, start=None, end=None) -> pd.DataFrame:
    """Tải danh sách sự kiện doanh nghiệp từ vnstock Reference API.

    Args:
        ticker: Mã chứng khoán.
        source: Nguồn dữ liệu.

    Returns:
        DataFrame sự kiện thô.
    """
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = RAW_DATA_DIR / f"{ticker}_{source}_{start}_{end}_events_raw.parquet"

    if cache_path.exists():
        try:
            return pd.read_parquet(cache_path)
        except Exception:
            pass

    try:
        from src.data.vnstock_compat import resolve_provider, vnstock_major_version
        from vnstock import Reference
        major, _ = vnstock_major_version()
        eff_source = resolve_provider("events", source or "fhsc")[0] if major >= 6 else source
        ref = Reference()
        df = ref.company(ticker).events(start=start, end=end, source=eff_source)
        if df is not None and not df.empty:
            df.to_parquet(cache_path, index=False)
            return df
        return pd.DataFrame()
    except RuntimeError:
        raise
    except Exception as e:
        logger.warning(f"[{ticker}] Không thể tải sự kiện doanh nghiệp từ vnstock ({e})")
        return pd.DataFrame()


def classify_event_type(raw_type: str, raw_text: str) -> str:
    """Phân loại sự kiện thành các nhóm chuẩn:

    - cash_dividend (Cổ tức bằng tiền)
    - stock_dividend (Cổ tức bằng cổ phiếu / thưởng cổ phiếu)
    - issuance (Phát hành thêm cổ phiếu / chào bán / quyền mua)
    - agm_egm (Đại hội đồng cổ đông thường niên / bất thường)
    - earnings (Công bố kết quả kinh doanh / BCTC)
    - other (Sự kiện khác)
    """
    combined = (str(raw_type) + " " + str(raw_text)).lower()

    # 1. Phát hành / quyền mua / chào bán ưu tiên trước
    if (
        "phát hành" in combined
        or "chào bán" in combined
        or "quyền mua" in combined
        or ("bán ưu đãi" in combined and ("cổ phiếu" in combined or "cổ phần" in combined))
        or "issuance" in combined
    ) and "trả cổ tức" not in combined and "thưởng cổ phiếu" not in combined:
        return "issuance"

    # 2. Cổ tức tiền
    if "tiền" in combined or "cash" in combined or "trả cổ tức đợt" in combined:
        return "cash_dividend"

    # 3. Cổ tức cổ phiếu / Thưởng cổ phiếu
    if (
        "cổ tức bằng cổ phiếu" in combined
        or "trả cổ tức" in combined
        or "thưởng" in combined
        or "stock dividend" in combined
        or "bonus" in combined
        or "cổ phiếu" in combined
    ):
        return "stock_dividend"

    # 4. ĐHCĐ
    if "đại hội" in combined or "đhđcđ" in combined or "agm" in combined or "egm" in combined:
        return "agm_egm"

    # 5. Kết quả kinh doanh
    if (
        "kết quả kinh doanh" in combined
        or "lợi nhuận" in combined
        or "báo cáo tài chính" in combined
        or "earnings" in combined
    ):
        return "earnings"

    return "other"


def standardize_corporate_events(df_raw: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Chuẩn hóa dữ liệu sự kiện thô thành bảng corporate_events với các trường chuẩn:

    corporate_events(ticker, event_type, announce_date, ex_date, record_date, value, raw_text, source)
    """
    if df_raw is None or df_raw.empty:
        return pd.DataFrame(columns=[
            "ticker", "event_type", "announce_date", "ex_date", "record_date", "value", "raw_text", "source"
        ])

    df = df_raw.copy()
    cols = {str(c).lower(): c for c in df.columns}

    # Tìm các cột ngày tháng
    def find_dt_col(patterns: List[str]) -> Optional[str]:
        for c in df.columns:
            for p in patterns:
                if re.search(p, str(c), re.IGNORECASE):
                    return c
        return None

    col_ann = find_dt_col(["công bố", "announce", "public", "ngày thông báo"])
    col_ex = find_dt_col(["không hưởng quyền", "ex_date", "ex_right_date", "gdkhq", "ngày gdkhq"])
    col_rec = find_dt_col(["đăng ký cuối cùng", "record_date", "dkcc"])
    col_type = find_dt_col(["loại", "type", "event_name", "sự kiện", "event"])
    col_val = find_dt_col(["tỷ lệ", "giá trị", "value", "rate", "ratio"])
    col_desc = find_dt_col(["nội dung", "ghi chú", "desc", "content", "note", "event_title"])

    records = []
    for _, row in df.iterrows():
        raw_t = str(row[col_type]) if col_type else ""
        raw_d = str(row[col_desc]) if col_desc else ""
        e_type = classify_event_type(raw_t, raw_d)

        # Parse ngày tháng
        def parse_date(col_name: Optional[str]) -> Optional[pd.Timestamp]:
            if col_name and not pd.isna(row[col_name]):
                try:
                    dt = pd.to_datetime(row[col_name])
                    if dt.year > 2000:
                        return dt
                except Exception:
                    pass
            return None

        ex_dt = parse_date(col_ex)
        ann_dt = parse_date(col_ann)
        rec_dt = parse_date(col_rec)

        val_num = np.nan
        if col_val and not pd.isna(row[col_val]):
            try:
                val_num = float(row[col_val])
            except Exception:
                pass

        records.append({
            "ticker": ticker,
            "event_type": e_type,
            "announce_date": ann_dt,
            "ex_date": ex_dt,
            "record_date": rec_dt,
            "value": val_num,
            "raw_text": f"{raw_t}: {raw_d}".strip(": "),
            "source": "vnstock_reference"
        })

    return pd.DataFrame(records)


def get_corporate_events(
    ticker: str,
    as_of: Union[str, pd.Timestamp],
    events_df: Optional[pd.DataFrame] = None
) -> pd.DataFrame:
    """Lấy danh sách các sự kiện đã công bố trước hoặc tại mốc as_of (Point-in-time check).

    Args:
        ticker: Mã cổ phiếu.
        as_of: Mốc thời gian giới hạn.
        events_df: DataFrame sự kiện chuẩn hóa.

    Returns:
        DataFrame các sự kiện có announce_date <= as_of.
    """
    if events_df is None:
        events_path = PROCESSED_DATA_DIR / "corporate_events.parquet"
        if not events_path.exists():
            return pd.DataFrame()
        events_df = pd.read_parquet(events_path)

    as_of_ts = pd.to_datetime(as_of)
    ticker_events = events_df[events_df["ticker"] == ticker].copy()

    if ticker_events.empty:
        return pd.DataFrame()

    # Chỉ lọc các sự kiện đã có ngày công bố hợp lệ và announce_date <= as_of
    if "announced_at" in ticker_events:
        ticker_events["announce_date"] = ticker_events["announced_at"]
    valid_mask = pd.to_datetime(ticker_events["announce_date"]) <= as_of_ts
    result = ticker_events[valid_mask].copy()

    assert_no_future(result, as_of=as_of_ts, date_col="announce_date")
    return result


def build_and_save_corporate_events() -> pd.DataFrame:
    """Thu thập, chuẩn hóa và lưu trữ bảng corporate_events.parquet."""
    config = load_config()
    tickers = config["tickers"]["state_owned"] + config["tickers"]["private"]

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    event_dfs = []
    coverage_rows = []

    for t in tickers:
        logger.info(f"Đang xử lý sự kiện doanh nghiệp cho {t}...")
        df_raw = fetch_raw_events(t)
        df_std = standardize_corporate_events(df_raw, t)
        event_dfs.append(df_std)

        coverage_rows.append({
            "ticker": t,
            "total_events": len(df_std),
            "cash_dividends": int((df_std["event_type"] == "cash_dividend").sum()),
            "stock_dividends": int((df_std["event_type"] == "stock_dividend").sum()),
            "issuance": int((df_std["event_type"] == "issuance").sum()),
            "agm_egm": int((df_std["event_type"] == "agm_egm").sum()),
            "other": int((df_std["event_type"] == "other").sum()),
        })

    if event_dfs:
        corporate_events = pd.concat(event_dfs, ignore_index=True)
    else:
        corporate_events = pd.DataFrame(columns=[
            "ticker", "event_type", "announce_date", "ex_date", "record_date", "value", "raw_text", "source"
        ])

    out_file = PROCESSED_DATA_DIR / "corporate_events.parquet"
    corporate_events.to_parquet(out_file, index=False)

    cov_df = pd.DataFrame(coverage_rows)
    cov_path = TABLES_DIR / "events_coverage.csv"
    cov_df.to_csv(cov_path, index=False, encoding="utf-8-sig")

    logger.info(f"Đã lưu sự kiện doanh nghiệp: {out_file} ({len(corporate_events)} dòng)")
    logger.info(f"Đã lưu báo cáo độ phủ sự kiện: {cov_path}")
    return corporate_events


def reconcile_events_with_disclosures(
    provider_events: Optional[pd.DataFrame],
    disclosures: pd.DataFrame,
    *,
    as_of: Union[str, pd.Timestamp],
    run_id: str = "phase02",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Build PIT-verified corporate_events anchored strictly to official HOSE disclosures.

    Provider event rows (vnstock) never carry an authoritative release timestamp on their own:
    - Provider rows that match an official HOSE disclosure of the same ticker and compatible
      corporate-action type published within [0, 60] days prior to `ex_date` inherit the
      official `disclosure_id` and `announced_at = published_at`.
    - Unmatched provider rows are quarantined in `rejected_df` (`unmatched_official_disclosure`).
    - Official HOSE corporate-action disclosures (`cash_dividend`, `stock_dividend`, `issuance`,
      `agm_egm`, `earnings`) without provider attributes are emitted directly with null `ex_date`.
    """
    from hashlib import sha256
    from src.data.phase02 import ZONE, eligible, window

    _, end = window(as_of)
    ingested_at = min(pd.Timestamp.now(tz=ZONE), end)
    disc = eligible(disclosures, "published_at", as_of=end).copy()
    if "event_type" not in disc.columns:
        disc["event_type"] = disc["title"].map(lambda t: classify_event_type("", str(t)))

    accepted = []
    rejected = []
    matched_disclosure_ids = set()

    if provider_events is not None and not provider_events.empty:
        for row in provider_events.itertuples():
            ticker = str(getattr(row, "ticker", ""))
            ev_type = str(getattr(row, "event_type", "other"))
            ex_dt = pd.to_datetime(getattr(row, "ex_date", pd.NaT), errors="coerce")
            rec_dt = pd.to_datetime(getattr(row, "record_date", pd.NaT), errors="coerce")
            val = getattr(row, "value", np.nan)

            cand = disc[disc["ticker"] == ticker]
            if ev_type != "other":
                typed = cand[cand["event_type"] == ev_type]
                if not typed.empty:
                    cand = typed

            chosen = None
            if pd.notna(ex_dt) and not cand.empty:
                ex_date_only = ex_dt.date()
                prior = cand[
                    (cand["published_at"].dt.date <= ex_date_only)
                    & (cand["published_at"].dt.date >= (pd.Timestamp(ex_date_only) - pd.Timedelta(days=60)).date())
                ]
                if not prior.empty:
                    chosen = prior.sort_values("published_at").iloc[-1]

            if chosen is None:
                rejected.append(
                    dict(
                        ticker=ticker,
                        event_type=ev_type,
                        ex_date=str(ex_dt.date()) if pd.notna(ex_dt) else None,
                        reason="unmatched_official_disclosure",
                    )
                )
                continue

            disc_id = str(chosen["disclosure_id"])
            matched_disclosure_ids.add((ticker, disc_id))
            sig = f"event|{ticker}|{disc_id}|{ev_type}|{ex_dt}|{val}"
            digest = sha256(sig.encode("utf8")).hexdigest()
            accepted.append(
                dict(
                    ticker=ticker,
                    event_id=f"{ticker}_{disc_id}_{ev_type}",
                    event_type=ev_type,
                    disclosure_id=disc_id,
                    announced_at=chosen["published_at"],
                    ex_date=pd.Timestamp(ex_dt.date()) if pd.notna(ex_dt) else pd.NaT,
                    record_date=pd.Timestamp(rec_dt.date()) if pd.notna(rec_dt) else pd.NaT,
                    effective_date=pd.NaT,
                    value=float(val) if pd.notna(val) else np.nan,
                    unit="ratio_or_vnd" if pd.notna(val) else None,
                    source="HOSE+vnstock_reconciled",
                    source_url=str(chosen.get("source_url", "")),
                    source_id=disc_id,
                    raw_sha256=str(chosen.get("raw_sha256", digest)),
                    version=digest[:16],
                    ingested_at=ingested_at,
                    run_id=run_id,
                )
            )

    action_types = {"cash_dividend", "stock_dividend", "issuance", "agm_egm", "earnings"}
    for row in disc[disc["event_type"].isin(action_types)].itertuples():
        disc_id = str(row.disclosure_id)
        if (row.ticker, disc_id) in matched_disclosure_ids:
            continue
        sig = f"hose_event|{row.ticker}|{disc_id}|{row.event_type}"
        digest = sha256(sig.encode("utf8")).hexdigest()
        accepted.append(
            dict(
                ticker=row.ticker,
                event_id=f"{row.ticker}_{disc_id}_{row.event_type}",
                event_type=row.event_type,
                disclosure_id=disc_id,
                announced_at=row.published_at,
                ex_date=pd.NaT,
                record_date=pd.NaT,
                effective_date=pd.NaT,
                value=np.nan,
                unit=None,
                source="HOSE",
                source_url=str(getattr(row, "source_url", "")),
                source_id=disc_id,
                raw_sha256=str(getattr(row, "raw_sha256", digest)),
                version=digest[:16],
                ingested_at=ingested_at,
                run_id=run_id,
            )
        )

    acc_df = pd.DataFrame(accepted)
    rej_df = pd.DataFrame(rejected, columns=["ticker", "event_type", "ex_date", "reason"])
    if not acc_df.empty:
        acc_df = acc_df.sort_values("announced_at", kind="stable").reset_index(drop=True)
        assert_no_future(acc_df, as_of=end, date_col="announced_at")
    return acc_df, rej_df


if __name__ == "__main__":
    build_and_save_corporate_events()
