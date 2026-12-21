"""
Module thu thập, chuẩn hóa báo cáo tài chính và tính toán chỉ số đặc thù ngân hàng.
Đảm bảo nguyên tắc Point-in-time: Tuyệt đối không dùng ngày kết thúc kỳ kế toán làm ngày khả dụng.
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

logger = setup_logger("fundamentals")


def calc_available_date(
    fiscal_period: str,
    announce_date: Optional[Union[str, pd.Timestamp]] = None,
    delay_quarter: int = 45,
    delay_annual: int = 90
) -> pd.Timestamp:
    """Daily lag helper. Explicit Q4 is quarterly. A year alone denotes audited annual."""
    if announce_date and not pd.isna(announce_date):
        dt = pd.to_datetime(announce_date)
        if dt.year > 2000:
            return dt

    period_str = str(fiscal_period).upper().strip()
    period_str = re.sub(r"Q([1-4])[/ -](\d{4})", r"\2Q\1", period_str)
    match = re.fullmatch(r"(\d{4})(?:[-_ ]?Q([1-4]))?", period_str)
    if not match:
        raise ValueError(f"Không thể phân tích kỳ tài chính từ: {fiscal_period}")

    year = int(match.group(1))
    quarter = int(match.group(2)) if match.group(2) else 4

    quarter_ends = {
        1: pd.Timestamp(f"{year}-03-31"),
        2: pd.Timestamp(f"{year}-06-30"),
        3: pd.Timestamp(f"{year}-09-30"),
        4: pd.Timestamp(f"{year}-12-31"),
    }
    period_end = quarter_ends[quarter]
    delay = delay_annual if match.group(2) is None else delay_quarter
    return (period_end + pd.Timedelta(days=delay))


def fetch_raw_financials(ticker: str, period: str = "quarter") -> Dict[str, pd.DataFrame]:
    """Tải 3 báo cáo tài chính (KQKD, CĐKT, LCTT) từ vnstock với cơ chế cache đĩa.

    Args:
        ticker: Mã chứng khoán ngân hàng (VCB, BID, MBB...).
        period: 'quarter' hoặc 'year'.

    Returns:
        Dict chứa 3 DataFrames: 'income', 'balance', 'cash_flow'.
    """
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    # Legacy combined caches have no statement identity or version.
    results = {}
    try:
        from src.data.vnstock_compat import resolve_provider, vnstock_major_version
        from vnstock import Fundamental
        major, _ = vnstock_major_version()
        f_kwargs = {"source": resolve_provider("fundamentals", "fhsc")[0]} if major >= 6 else {}
        f = Fundamental()

        # KQKD
        try:
            results["income"] = f.equity(ticker).income_statement(period=period, format="long", **f_kwargs)
        except RuntimeError:
            raise
        except Exception as e:
            logger.warning(f"[{ticker}] Không thể tải KQKD ({e})")
            results["income"] = pd.DataFrame()

        # CĐKT
        try:
            results["balance"] = f.equity(ticker).balance_sheet(period=period, format="long", **f_kwargs)
        except RuntimeError:
            raise
        except Exception as e:
            logger.warning(f"[{ticker}] Không thể tải CĐKT ({e})")
            results["balance"] = pd.DataFrame()

        # LCTT
        try:
            results["cash_flow"] = f.equity(ticker).cash_flow(period=period, format="long", **f_kwargs)
        except RuntimeError:
            raise
        except Exception as e:
            logger.warning(f"[{ticker}] Không thể tải LCTT ({e})")
            results["cash_flow"] = pd.DataFrame()

    except RuntimeError:
        raise
    except Exception as e:
        logger.warning(f"[{ticker}] vnstock Fundamental lỗi hoặc giới hạn cấp quyền: {e}")
        results["income"] = pd.DataFrame()
        results["balance"] = pd.DataFrame()
        results["cash_flow"] = pd.DataFrame()

    return results


def standardize_statements_to_long(
    ticker: str,
    df_statement: pd.DataFrame,
    statement_type: str,
    delay_quarter: int = 45,
    delay_annual: int = 90
) -> pd.DataFrame:
    """Chuẩn hóa bảng báo cáo tài chính thành định dạng long chuẩn:

    fund_quarterly(ticker, fiscal_period, item_code, value, available_date)
    """
    if df_statement is None or df_statement.empty:
        return pd.DataFrame(columns=["ticker", "fiscal_period", "item_code", "value", "available_date"])

    df = df_statement.copy()
    if {"report_period", "item_id", "item_value"} <= set(df.columns):
        df = df.rename(columns={"report_period": "fiscal_period", "item_id": "item_code", "item_value": "value"})
        df["ticker"] = ticker
        df["statement_type"] = statement_type
        df["value"] = pd.to_numeric(df["value"], errors="raise")
        df["available_date"] = df["fiscal_period"].map(
            lambda period: calc_available_date(period, delay_quarter=delay_quarter, delay_annual=delay_annual)
        )
        return df
    if {"period", "id", "value"} <= set(df.columns):
        df = df.rename(columns={"period": "fiscal_period", "id": "item_code", "name": "item_name", "unit": "item_unit"})
        df["ticker"] = ticker
        df["statement_type"] = statement_type
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        df = df.dropna(subset=["value"]).copy()
        df["available_date"] = df["fiscal_period"].map(
            lambda period: calc_available_date(period, delay_quarter=delay_quarter, delay_annual=delay_annual)
        )
        return df
    cols = [str(c) for c in df.columns]

    # Nhận diện cột kỳ và cột chỉ tiêu
    period_cols = [c for c in cols if re.search(r"\d{4}", c)]
    item_cols = [c for c in cols if not re.search(r"\d{4}", c)]

    item_col = item_cols[0] if item_cols else cols[0]

    records = []
    for _, row in df.iterrows():
        item_code = str(row[item_col]).strip()
        for p_col in period_cols:
            val = row[p_col]
            if pd.isna(val):
                continue
            try:
                numeric_val = float(val)
            except (ValueError, TypeError):
                continue

            avail_dt = calc_available_date(
                p_col,
                delay_quarter=delay_quarter,
                delay_annual=delay_annual
            )

            records.append({
                "ticker": ticker,
                "fiscal_period": p_col,
                "item_code": item_code,
                "value": numeric_val,
                "available_date": avail_dt,
                "statement_type": statement_type
            })

    return pd.DataFrame(records)


def compute_banking_ratios(long_df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Tính toán các chỉ số tài chính đặc thù của ngành ngân hàng:

    1. Tăng trưởng tín dụng (Credit growth YoY)
    2. Tăng trưởng huy động (Deposit growth YoY)
    3. ROE (Lợi nhuận sau thuế / Vốn chủ sở hữu)
    4. ROA (Lợi nhuận sau thuế / Tổng tài sản)
    5. NIM xấp xỉ (Thu nhập lãi thuần / Tổng tài sản)
    6. CIR (Chi phí hoạt động / Tổng thu nhập hoạt động)
    7. Dự phòng / Lợi nhuận trước dự phòng (Provisions / PPOP)
    8. Tỷ trọng thu nhập ngoài lãi (Non-interest income ratio)

    Args:
        long_df: DataFrame fund_quarterly chứa item_code và value.
        ticker: Mã ngân hàng.

    Returns:
        DataFrame chứa các chỉ số đã tính toán kèm available_date.
    """
    if long_df.empty:
        return pd.DataFrame(columns=["ticker", "fiscal_period", "item_code", "value", "available_date"])

    # Pivot để tiện tính toán theo từng kỳ
    piv = long_df.pivot_table(
        index=["fiscal_period", "available_date"],
        columns="item_code",
        values="value",
        aggfunc="first"
    ).reset_index()

    piv = piv.sort_values("available_date").reset_index(drop=True)
    metric_records = []

    def find_col(patterns: List[str]) -> Optional[str]:
        for col in piv.columns:
            for pat in patterns:
                if re.search(pat, str(col), re.IGNORECASE):
                    return col
        return None

    col_loan = find_col(["cho vay khách hàng", "customer loans", "cho vay"])
    col_deposit = find_col(["tiền gửi của khách hàng", "customer deposits", "tiền gửi"])
    col_asset = find_col(["tổng tài sản", "total assets"])
    col_equity = find_col(["vốn chủ sở hữu", "equity", "vốn và các quỹ"])
    col_net_profit = find_col(["lợi nhuận sau thuế", "lợi nhuận thuần sau thuế", "net profit"])
    col_net_interest = find_col(["thu nhập lãi thuần", "net interest income"])
    col_total_income = find_col(["tổng thu nhập hoạt động", "total operating income"])
    col_opex = find_col(["chi phí hoạt động", "operating expenses"])
    col_provision = find_col(["chi phí dự phòng", "provision expense", "dự phòng rủi ro tín dụng"])

    for idx, row in piv.iterrows():
        p = row["fiscal_period"]
        dt = row["available_date"]

        # Helper thêm metric
        def add_ratio(code: str, val: float):
            if not np.isnan(val) and not np.isinf(val):
                metric_records.append({
                    "ticker": ticker,
                    "fiscal_period": p,
                    "item_code": code,
                    "value": float(val),
                    "available_date": dt,
                    "statement_type": "ratio"
                })

        # ROE & ROA
        if col_net_profit and col_equity and row[col_equity] > 0:
            add_ratio("ROE_quarterly", (row[col_net_profit] / row[col_equity]) * 4)  # Năm hóa x4
        if col_net_profit and col_asset and row[col_asset] > 0:
            add_ratio("ROA_quarterly", (row[col_net_profit] / row[col_asset]) * 4)

        # NIM xấp xỉ
        if col_net_interest and col_asset and row[col_asset] > 0:
            add_ratio("NIM_approx", (row[col_net_interest] / row[col_asset]) * 4)

        # CIR (Cost-to-Income Ratio)
        if col_opex and col_total_income and row[col_total_income] > 0:
            add_ratio("CIR", abs(row[col_opex]) / row[col_total_income])

        # Tỷ trọng thu nhập ngoài lãi
        if col_net_interest and col_total_income and row[col_total_income] > 0:
            non_interest = row[col_total_income] - row[col_net_interest]
            add_ratio("non_interest_income_ratio", non_interest / row[col_total_income])

        # Dự phòng / PPOP
        if col_provision and col_total_income and col_opex:
            ppop = row[col_total_income] - abs(row[col_opex])
            if ppop > 0:
                add_ratio("provision_to_ppop", abs(row[col_provision]) / ppop)

        # Tăng trưởng tín dụng & huy động QoQ
        if idx > 0:
            prev_row = piv.iloc[idx - 1]
            if col_loan and prev_row[col_loan] > 0 and row[col_loan] > 0:
                credit_growth_qoq = (row[col_loan] - prev_row[col_loan]) / prev_row[col_loan]
                add_ratio("credit_growth_qoq", credit_growth_qoq)

            if col_deposit and prev_row[col_deposit] > 0 and row[col_deposit] > 0:
                deposit_growth_qoq = (row[col_deposit] - prev_row[col_deposit]) / prev_row[col_deposit]
                add_ratio("deposit_growth_qoq", deposit_growth_qoq)

    return pd.DataFrame(metric_records)


def get_fundamentals(
    ticker: str,
    as_of: Union[str, pd.Timestamp],
    fund_df: Optional[pd.DataFrame] = None
) -> pd.DataFrame:
    """Truy vấn dữ liệu tài chính khả dụng tại mốc thời gian as_of (Tuân thủ nghiêm ngặt Point-in-time).

    Args:
        ticker: Mã ngân hàng.
        as_of: Mốc thời gian điểm nhìn ('YYYY-MM-DD').
        fund_df: DataFrame fund_quarterly (nếu None sẽ đọc từ processed).

    Returns:
        DataFrame các khoản mục và chỉ số tài chính có available_date <= as_of.
    """
    if fund_df is None:
        fund_path = PROCESSED_DATA_DIR / "fund_quarterly.parquet"
        if not fund_path.exists():
            logger.warning("Chưa có file fund_quarterly.parquet.")
            return pd.DataFrame()
        fund_df = pd.read_parquet(fund_path)

    as_of_ts = pd.to_datetime(as_of)
    ticker_df = fund_df[fund_df["ticker"] == ticker].copy()

    if ticker_df.empty:
        return pd.DataFrame()

    ticker_df["available_date"] = pd.to_datetime(ticker_df["available_date"])
    valid_mask = ticker_df["available_date"] <= as_of_ts
    result = ticker_df[valid_mask].copy()

    # Kiểm tra đảm bảo không có rò rỉ tương lai
    assert_no_future(result, as_of=as_of_ts, date_col="available_date")
    return result


def build_and_save_fundamentals() -> pd.DataFrame:
    """Xây dựng và lưu trữ bộ dữ liệu tài chính chuẩn hóa cho toàn bộ danh sách mã."""
    config = load_config()
    tickers = config["tickers"]["state_owned"] + config["tickers"]["private"]
    delay_q = config["data"].get("fundamentals_delay_days_quarter", 45)
    delay_y = config["data"].get("fundamentals_delay_days_annual", 90)

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    all_records = []
    coverage_rows = []

    for t in tickers:
        logger.info(f"Đang xử lý BCTC cho {t}...")
        raws = fetch_raw_financials(t, period="quarter")

        df_inc = standardize_statements_to_long(t, raws.get("income"), "income", delay_q, delay_y)
        df_bal = standardize_statements_to_long(t, raws.get("balance"), "balance", delay_q, delay_y)
        df_cf = standardize_statements_to_long(t, raws.get("cash_flow"), "cash_flow", delay_q, delay_y)

        t_base = pd.concat([df_inc, df_bal, df_cf], ignore_index=True)
        if not t_base.empty:
            t_ratios = compute_banking_ratios(t_base, t)
            t_combined = pd.concat([t_base, t_ratios], ignore_index=True)
        else:
            t_combined = pd.DataFrame()

        all_records.append(t_combined)

        # Thống kê độ phủ
        periods_found = t_combined["fiscal_period"].unique().tolist() if not t_combined.empty else []
        coverage_rows.append({
            "ticker": t,
            "total_items": len(t_combined),
            "quarters_count": len(periods_found),
            "earliest_period": min(periods_found) if periods_found else "None",
            "latest_period": max(periods_found) if periods_found else "None"
        })

    if all_records:
        fund_quarterly = pd.concat(all_records, ignore_index=True)
    else:
        fund_quarterly = pd.DataFrame(columns=["ticker", "fiscal_period", "item_code", "value", "available_date"])

    out_file = PROCESSED_DATA_DIR / "fund_quarterly.parquet"
    fund_quarterly.to_parquet(out_file, index=False)

    cov_df = pd.DataFrame(coverage_rows)
    cov_path = TABLES_DIR / "fundamentals_coverage.csv"
    cov_df.to_csv(cov_path, index=False, encoding="utf-8-sig")

    logger.info(f"Đã lưu BCTC chuẩn hóa: {out_file} ({len(fund_quarterly)} dòng)")
    logger.info(f"Đã lưu báo cáo độ phủ BCTC: {cov_path}")
    return fund_quarterly


_EXACT_CODE_MAP = {
    "bsa53": "assets",
    "bs_total_assets": "assets",
    "total_assets": "assets",
    "assets": "assets",
    "bsb103": "loans",
    "bs_loans_to_customers": "loans",
    "customer_loans": "loans",
    "loans_to_customers": "loans",
    "loans": "loans",
    "bsb113": "customer_deposits",
    "bs_customer_deposits": "customer_deposits",
    "customer_deposits": "customer_deposits",
    "deposits_from_customers": "customer_deposits",
    "bsa78": "equity",
    "bs_equity": "equity",
    "total_equity": "equity",
    "owners_equity": "equity",
    "equity": "equity",
}


def _canonicalize_item_code(raw_code: object, raw_label: object = "") -> str:
    code_clean = re.sub(r"\s+", "_", str(raw_code).strip().lower())
    if code_clean in _EXACT_CODE_MAP:
        return _EXACT_CODE_MAP[code_clean]
    # Prevent collisions with composite/contra lines on Vietnamese bank balance sheets
    if code_clean in {"bsa96", "bsb104", "bsb105", "bs_total_liabilities_and_equity"}:
        return code_clean

    label_low = str(raw_label).strip().lower()
    combined = f"{code_clean.replace('_', ' ')} {code_clean} {label_low}".strip()
    if (
        ("cho vay khách hàng" in combined or "cho_vay_khach_hang" in combined)
        and "dự phòng" not in combined
        and "gross" not in combined
    ):
        return "loans"
    if "tiền gửi của khách hàng" in combined or "tien_gui_cua_khach_hang" in combined:
        return "customer_deposits"
    if (
        ("vốn chủ sở hữu" in combined or "von_chu_so_huu" in combined)
        and "nợ phải trả" not in combined
        and "nguồn vốn" not in combined
    ):
        return "equity"
    if (
        "tổng tài sản" in combined
        or "tổng cộng tài sản" in combined
        or "tong_tai_san" in combined
    ):
        return "assets"
    return code_clean or "unknown_item"


def fetch_vci_financials(
    ticker: str,
    period: str = "quarter",
    *,
    min_year: int = 2020,
    max_year: int = 2025,
) -> Dict[str, pd.DataFrame]:
    """Fetch 2020..max_year bank statements from approved VCI public insight endpoint with SHA-256 disk cache."""
    import hashlib
    import json
    import time
    import requests

    cache_dir = RAW_DATA_DIR / "vci_fundamentals"
    cache_dir.mkdir(parents=True, exist_ok=True)
    headers = {
        "User-Agent": "Mozilla/5.0",
        "Accept": "application/json",
        "Origin": "https://trading.vietcap.com.vn",
        "Referer": "https://trading.vietcap.com.vn/",
    }
    base_url = f"https://iq.vietcap.com.vn/api/iq-insight-service/v1/company/{ticker}/financial-statement"

    def _get_json(url: str, cache_name: str) -> Dict:
        cpath = cache_dir / cache_name
        if cpath.is_file():
            return json.loads(cpath.read_text(encoding="utf8"))
        time.sleep(0.6)
        res = requests.get(url, headers=headers, timeout=25)
        res.raise_for_status()
        payload = res.json()
        if not payload.get("successful"):
            raise ValueError(f"VCI endpoint unsuccessful for {url}")
        raw_bytes = res.content
        digest = hashlib.sha256(raw_bytes).hexdigest()
        (cache_dir / f"{digest}.json").write_bytes(raw_bytes)
        cpath.write_bytes(raw_bytes)
        return payload

    metrics_payload = _get_json(f"{base_url}/metrics", f"{ticker}_metrics.json").get("data", {})
    section_map = {
        "balance": "BALANCE_SHEET",
        "income": "INCOME_STATEMENT",
        "cash_flow": "CASH_FLOW",
    }
    list_key = "quarters" if period == "quarter" else "years"
    out: Dict[str, pd.DataFrame] = {}

    for kind, sec_name in section_map.items():
        field_titles = {
            str(m.get("field")).strip().lower(): (m.get("titleVi") or m.get("titleEn") or "")
            for m in metrics_payload.get(sec_name, [])
            if m.get("field")
        }
        sec_payload = _get_json(f"{base_url}?section={sec_name}", f"{ticker}_{sec_name}.json")
        entries = sec_payload.get("data", {}).get(list_key, []) or []
        records = []
        for entry in entries:
            yr = entry.get("yearReport")
            lr = entry.get("lengthReport")
            if not isinstance(yr, int) or not (min_year <= yr <= max_year):
                continue
            if period == "quarter":
                if lr not in (1, 2, 3, 4):
                    continue
                f_period = f"{yr}Q{lr}"
            else:
                if lr != 5:
                    continue
                f_period = f"{yr}"

            for k, val in entry.items():
                kl = str(k).strip().lower()
                if kl not in field_titles or val is None:
                    continue
                if isinstance(val, (int, float)) and np.isfinite(val):
                    records.append(
                        dict(
                            period=f_period,
                            id=kl,
                            name=field_titles[kl],
                            unit="VND",
                            value=float(val),
                        )
                    )
        out[kind] = pd.DataFrame(records)
    return out


def _parse_fiscal_period_meta(fiscal_period: str) -> Tuple[pd.Timestamp, str, bool]:
    """Return (period_end_timestamp, frequency, audited_flag)."""
    text = str(fiscal_period).upper().strip()
    m = re.fullmatch(r"(\d{4})[-_ ]?Q([1-4])", text)
    if m:
        year, q = int(m.group(1)), int(m.group(2))
        ends = {
            1: pd.Timestamp(f"{year}-03-31"),
            2: pd.Timestamp(f"{year}-06-30"),
            3: pd.Timestamp(f"{year}-09-30"),
            4: pd.Timestamp(f"{year}-12-31"),
        }
        return ends[q], "quarter", False
    m_year = re.fullmatch(r"(\d{4})", text)
    if m_year:
        year = int(m_year.group(1))
        return pd.Timestamp(f"{year}-12-31"), "annual", True
    raise ValueError(f"Unrecognized fiscal_period format: {fiscal_period}")


def _normalize_ascii_vi(text: object) -> str:
    """Normalize Vietnamese text to lowercase ASCII for deterministic disclosure matching."""
    import unicodedata

    raw = str(text or "").replace("đ", "d").replace("Đ", "D")
    nfkd = unicodedata.normalize("NFKD", raw)
    stripped = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", stripped).strip().lower()


def _strip_hose_date_prefix(ascii_text: str) -> str:
    """Remove leading HOSE filename upload date tokens (e.g., '20240401_20240329 - ') before year matching."""
    return re.sub(r"^\s*\d{8}(?:_\d{8})?\s*[-–:_]?\s*", "", ascii_text)


def _match_bctc_disclosure(
    cat203: pd.DataFrame,
    *,
    ticker: str,
    period_end: pd.Timestamp,
    freq: str,
    scope: str,
    audited: bool,
    lag_days: int,
) -> Optional[pd.Series]:
    """
    Strictly match a verified HOSE category-203 financial statement disclosure by:
    - exact ticker
    - plausible publication lag window (>=10d quarterly, >=45d annual audited)
    - non-midnight intraday/after-close clock timestamp
    - exact consolidation scope (consolidated vs separate/standalone)
    - exact fiscal period, year, and audit status (never matching prior-year audited annual to Q1,
      and never matching unaudited Q4 to audited annual)
    - excluding non-statement notices (explanation-only, CAR ratio, audit contract, revisions)
    """
    if cat203.empty:
        return None
    from src.data.phase02 import ZONE

    min_lag = 45 if (freq == "annual" and audited) else 10
    lo_bound = pd.Timestamp(period_end.date(), tz=ZONE) + pd.Timedelta(days=min_lag)
    hi_bound = pd.Timestamp(period_end.date(), tz=ZONE) + pd.Timedelta(days=lag_days + 15)

    sub = cat203[
        (cat203["ticker"] == ticker)
        & (cat203["published_at"] >= lo_bound)
        & (cat203["published_at"] <= hi_bound)
    ]
    if sub.empty:
        return None

    yr = period_end.year
    yr2 = str(yr)[-2:]
    q_map = {3: 1, 6: 2, 9: 3, 12: 4}
    q = q_map[period_end.month]
    roman_map = {1: "i", 2: "ii", 3: "iii", 4: "iv"}
    q_roman = roman_map[q]

    def _has_quarter_marker(txt: str, q_num: int) -> bool:
        rom = roman_map[q_num]
        pat = (
            rf"(?:quy\s*0?{q_num}(?!\d)|quy\s*{rom}\b|"
            rf"(?<![a-z0-9])q\.?\s*0?{q_num}(?:[^0-9]|$)|"
            rf"(?<![a-z0-9])q\.?\s*{rom}\b|"
            rf"(?<![0-9]){q_num}q\s*{yr2}\b)"
        )
        return bool(re.search(pat, txt))

    valid_rows = []
    for _, row in sub.sort_values("published_at").iterrows():
        pub = pd.Timestamp(row["published_at"])
        if pub.hour == 0 and pub.minute == 0 and pub.second == 0:
            continue

        title_ascii = _normalize_ascii_vi(row.get("title", ""))
        body_ascii = _normalize_ascii_vi(row.get("body", ""))
        combined = f"{title_ascii} {body_ascii}".strip()
        title_no_prefix = _strip_hose_date_prefix(title_ascii)
        combined_no_prefix = f"{title_no_prefix} {body_ascii}".strip()

        # Exclude non-BCTC / non-primary filings
        if re.search(r"ty le an toan von|an toan von|hop dong kiem toan|ky ket hop dong|dinh chinh|thay the", title_no_prefix):
            continue
        if re.search(r"giai trinh", title_no_prefix) and not re.search(r"bctc|bao cao tai chinh|financial statement", title_no_prefix):
            continue
        if not re.search(r"bctc|bao cao tai chinh|financial statement", combined_no_prefix):
            continue

        # Consolidation scope enforcement
        has_cons = bool(re.search(r"hop nhat|\bhn\b|consolidated", combined_no_prefix))
        has_sep = bool(re.search(r"rieng le|cong ty me|cty me|\brl\b|\brieng\b|separate|parent", combined_no_prefix))
        if scope == "consolidated":
            if not has_cons:
                continue
            if has_sep and not re.search(r"hop nhat|\bhn\b|consolidated", title_no_prefix):
                continue
        elif scope == "separate":
            if not has_sep:
                continue

        # Year consistency check on stripped title/body
        years_found = set(re.findall(r"(?<!\d)(20[1-3]\d)(?!\d)", combined_no_prefix))
        if years_found and str(yr) not in years_found:
            continue

        has_audited_kw = bool(re.search(r"kiem toan|audited|\bkt\b", combined_no_prefix))
        has_any_q = any(_has_quarter_marker(combined_no_prefix, k) for k in (1, 2, 3, 4))
        has_half_year = bool(re.search(r"ban nien|6\s*thang|giua nien do", combined_no_prefix))

        if freq == "annual":
            # Audited annual MUST NOT be an unaudited quarterly/Q4 or half-year report
            if has_any_q or has_half_year:
                continue
            has_annual_marker = bool(
                has_audited_kw
                or re.search(rf"\bye\s*{yr2}\b|\bfy\s*{yr2}\b|\bnam\s*{yr}\b|\bhn\s*{yr}\b|hop nhat\s*{yr}\b", combined_no_prefix)
            )
            if not has_annual_marker:
                continue
            if audited and not (has_audited_kw or re.search(rf"\bye\s*{yr2}\b|\bfy\s*{yr2}\b|hop nhat\s*{yr}\b|\bhn\s*{yr}\b", title_no_prefix)):
                continue
        else:
            # Quarterly: must match exact quarter q (or semi-annual for Q2) and NOT match another quarter
            other_qs = [k for k in (1, 2, 3, 4) if k != q]
            if any(_has_quarter_marker(combined_no_prefix, k) for k in other_qs):
                continue
            matches_this_q = _has_quarter_marker(combined_no_prefix, q) or (q == 2 and has_half_year)
            if not matches_this_q:
                continue
            # Never match an audited annual report to a quarterly statement
            if has_audited_kw and not (matches_this_q and re.search(r"soat xet|ban nien|6\s*thang", combined_no_prefix)):
                continue

        valid_rows.append(row)

    if not valid_rows:
        return None
    return valid_rows[0]


def normalize_banking_statements(
    df_long: pd.DataFrame,
    *,
    as_of: Union[str, pd.Timestamp],
    disclosures_df: Optional[pd.DataFrame] = None,
    delay_quarter: int = 45,
    delay_annual: int = 90,
    scope: str = "consolidated",
    source: str = "vnstock",
    run_id: str = "phase02",
) -> pd.DataFrame:
    """Convert standardized long statement rows into Phase 01 & Phase 03 banking contract schema.

    Columns emitted satisfy both `docs/01_universe_and_data_schema.md` and `src/features/pipeline.py::banking`:
    ticker, period_end, frequency, scope, statement_type, item_code, basis, value, unit,
    audited, disclosure_id, published_at, available_date, availability_method,
    source, source_url, source_id, raw_sha256, version, ingested_at, run_id.
    """
    from hashlib import sha256
    from src.data.phase02 import HOSE_LISTING_DATES, ZONE, eligible, window

    start, end = window(as_of)
    if df_long is None or df_long.empty:
        return pd.DataFrame()

    ingested_at = min(pd.Timestamp.now(tz=ZONE), end)
    cat203 = pd.DataFrame()
    if disclosures_df is not None and not disclosures_df.empty:
        valid_disc = eligible(disclosures_df, "published_at", as_of=end)
        if "category" in valid_disc.columns:
            cat203 = valid_disc[valid_disc["category"].astype(str) == "203"].copy()
        elif "event_type" in valid_disc.columns:
            cat203 = valid_disc[valid_disc["event_type"] == "earnings"].copy()

    # Cache per-(ticker, period_end, freq, scope, audited) filing lookup for speed & determinism
    match_cache: Dict[Tuple[str, pd.Timestamp, str, str, bool], Optional[pd.Series]] = {}

    rows = []
    for r in df_long.to_dict("records"):
        ticker = str(r["ticker"]).strip().upper()
        period_end, freq, audited = _parse_fiscal_period_meta(str(r["fiscal_period"]))
        min_hose = HOSE_LISTING_DATES.get(ticker)
        st_type = str(r.get("statement_type", "balance")).strip().lower()
        basis = "instant" if st_type == "balance" else ("year" if freq == "annual" else "quarter")
        unit = str(r.get("item_unit") or r.get("unit") or "VND")
        item_label = r.get("item_name") or r.get("line_name") or ""
        code = _canonicalize_item_code(r["item_code"], item_label)
        val = float(r["value"])
        if not np.isfinite(val):
            continue

        # Determine verified filing timestamp or conservative statutory end-of-day fallback
        lag_days = delay_annual if freq == "annual" else delay_quarter
        fallback_dt = (
            pd.Timestamp(period_end.date(), tz=ZONE)
            + pd.Timedelta(days=lag_days + 1)
            - pd.Timedelta(microseconds=1)
        )
        avail_dt = fallback_dt
        avail_method = f"lag{lag_days}"
        disc_id = None
        pub_dt = pd.NaT

        if not cat203.empty:
            cache_key = (ticker, period_end, freq, scope, audited)
            if cache_key not in match_cache:
                match_cache[cache_key] = _match_bctc_disclosure(
                    cat203,
                    ticker=ticker,
                    period_end=period_end,
                    freq=freq,
                    scope=scope,
                    audited=audited,
                    lag_days=lag_days,
                )
            first_filing = match_cache[cache_key]
            if first_filing is not None:
                pub_dt = first_filing["published_at"]
                avail_dt = pub_dt
                avail_method = "verified"
                disc_id = str(first_filing["disclosure_id"])

        if min_hose is not None and avail_dt.date() < min_hose:
            continue
        if not (start <= avail_dt <= end):
            continue

        filing_key = f"{source}|{ticker}|{period_end.date()}|{freq}|{scope}|{basis}|{unit}|{avail_dt.isoformat()}"
        filing_version = sha256(filing_key.encode("utf8")).hexdigest()[:16]
        source_id = disc_id or f"{ticker}_{period_end.date()}_{freq}_{scope}"
        row_hash = sha256(f"{filing_key}|{st_type}|{code}|{val}".encode("utf8")).hexdigest()

        rows.append(
            dict(
                ticker=ticker,
                period_end=period_end,
                frequency=freq,
                scope=scope,
                statement_type=st_type,
                item_code=code,
                basis=basis,
                value=val,
                unit=unit,
                audited=audited,
                disclosure_id=disc_id,
                published_at=pub_dt,
                available_date=avail_dt,
                availability_method=avail_method,
                source=source,
                source_url=f"vnstock://{source}/{ticker}/{period_end.date()}",
                source_id=source_id,
                raw_sha256=row_hash,
                version=filing_version,
                ingested_at=ingested_at,
                run_id=run_id,
            )
        )

    out_df = pd.DataFrame(rows)
    if not out_df.empty:
        # Deduplicate if multiple raw aliases mapped to the same canonical item_code within one filing
        out_df = (
            out_df.sort_values(["available_date", "raw_sha256"], kind="stable")
            .drop_duplicates(
                subset=["ticker", "period_end", "frequency", "scope", "statement_type", "basis", "unit", "item_code", "available_date"],
                keep="first",
            )
            .reset_index(drop=True)
        )
        assert_no_future(out_df, as_of=end, date_col="available_date")
    return out_df


if __name__ == "__main__":
    build_and_save_fundamentals()
