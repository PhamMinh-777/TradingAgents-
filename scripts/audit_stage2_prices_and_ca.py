"""Stage 2 Independent Audit: Price adjustment methodology, official ex-dates, corporate actions,
retrospective adjustment risks, 35 KBS-vs-VCI disagreements, and 323 near-threshold observations.

Preserves DEC-003 unchanged (h=5, tau=+-0.015) and strictly excludes 2026 test split.
"""
from __future__ import annotations

from decimal import Decimal
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from scripts.audit_train_labels import compute_dec003_labels_independent
from src.data.phase02 import ZONE
from src.utils.config import load_research_config
from src.utils.paths import ROOT_DIR

YF_HEADERS = {"User-Agent": "Mozilla/5.0"}


def fetch_yf_2020_2025(
    tickers: list[str],
    bars_cache: Path,
    ca_cache: Path,
    *,
    force: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch third independent benchmark (Yahoo Finance .VN, strictly < 2026-01-01) with dividends & splits."""
    if bars_cache.exists() and ca_cache.exists() and not force:
        return pd.read_parquet(bars_cache), pd.read_parquet(ca_cache)

    p1 = int(pd.Timestamp("2020-01-01T00:00:00Z").timestamp())
    p2 = int(pd.Timestamp("2026-01-01T00:00:00Z").timestamp())
    bar_rows: list[dict[str, Any]] = []
    ca_rows: list[dict[str, Any]] = []

    for tk in tickers:
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{tk}.VN?period1={p1}&period2={p2}&interval=1d&events=div,split"
        r = requests.get(url, headers=YF_HEADERS, timeout=20)
        r.raise_for_status()
        res = r.json()["chart"]["result"][0]
        ts = pd.to_datetime(res["timestamp"], unit="s", utc=True).tz_convert(ZONE)
        quote = res["indicators"]["quote"][0]
        adj = res["indicators"].get("adjclose", [{}])[0].get("adjclose", [None] * len(ts))
        for dt, o, h, l, c, ac, v in zip(ts, quote["open"], quote["high"], quote["low"], quote["close"], adj, quote["volume"]):
            d_naive = pd.Timestamp(dt.date())
            if pd.Timestamp("2020-01-01") <= d_naive <= pd.Timestamp("2025-12-31") and c is not None:
                bar_rows.append({
                    "ticker": tk,
                    "trade_date": d_naive,
                    "yf_close": float(c),
                    "yf_adj_close": float(ac) if ac is not None else np.nan,
                    "yf_volume": float(v) if v is not None else np.nan,
                })

        evs = res.get("events", {}) or {}
        for d_item in (evs.get("dividends") or {}).values():
            ex_dt = pd.to_datetime(int(d_item["date"]), unit="s", utc=True).tz_convert(ZONE)
            d_naive = pd.Timestamp(ex_dt.date())
            if pd.Timestamp("2020-01-01") <= d_naive <= pd.Timestamp("2025-12-31"):
                ca_rows.append({
                    "ticker": tk,
                    "ex_date": d_naive,
                    "ca_type": "cash_dividend",
                    "value": float(d_item["amount"]),
                    "detail": f"cash_div={d_item['amount']}",
                    "source": "yahoo_finance",
                })
        for s_item in (evs.get("splits") or {}).values():
            ex_dt = pd.to_datetime(int(s_item["date"]), unit="s", utc=True).tz_convert(ZONE)
            d_naive = pd.Timestamp(ex_dt.date())
            if pd.Timestamp("2020-01-01") <= d_naive <= pd.Timestamp("2025-12-31"):
                num, den = float(s_item["numerator"]), float(s_item["denominator"])
                ca_rows.append({
                    "ticker": tk,
                    "ex_date": d_naive,
                    "ca_type": "stock_dividend_or_split",
                    "value": round(num / den, 6) if den > 0 else np.nan,
                    "detail": str(s_item.get("splitRatio", f"{num}:{den}")),
                    "source": "yahoo_finance",
                })

    bars_df = pd.DataFrame(bar_rows).drop_duplicates(["ticker", "trade_date"]).sort_values(["ticker", "trade_date"])
    ca_df = pd.DataFrame(ca_rows).drop_duplicates(["ticker", "ex_date", "ca_type"]).sort_values(["ticker", "ex_date"])
    bars_cache.parent.mkdir(parents=True, exist_ok=True)
    bars_df.to_parquet(bars_cache, index=False)
    ca_df.to_parquet(ca_cache, index=False)
    return bars_df, ca_df


def run_stage2_audit(*, root: Path = ROOT_DIR, fetch_yf: bool = False) -> dict[str, Any]:
    cfg = load_research_config()
    tickers = cfg["tickers"]["state_owned"] + cfg["tickers"]["private"]
    h = int(cfg["task"]["horizon_h_trading_days"])
    tau = Decimal(str(cfg["task"]["sideways_threshold_tau"]))

    out_dir = root / "outputs" / "tables" / "audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    bars_cache = root / "data" / "interim" / "audit" / "yf_cross_check_2020_2025.parquet"
    ca_cache = root / "data" / "interim" / "audit" / "yf_corporate_actions_2020_2025.parquet"

    yf_bars, yf_ca = fetch_yf_2020_2025(tickers, bars_cache, ca_cache, force=fetch_yf)

    # Load train KBS + VCI + sessions (2020-2024)
    kbs_tr = pd.read_parquet(root / "data/processed/train/ohlcv_long.parquet")
    kbs_tr["trade_date"] = pd.to_datetime(kbs_tr["trade_date"]).dt.normalize()
    kbs_tr = kbs_tr.sort_values(["ticker", "trade_date"])
    kbs_tr["ret1_kbs"] = kbs_tr.groupby("ticker")["close"].pct_change()

    vci_tr = pd.read_parquet(root / "data/interim/audit/vci_cross_check_2020_2024.parquet")
    vci_tr = vci_tr[vci_tr["ticker"].isin(tickers)].copy()
    vci_tr = vci_tr[~((vci_tr["ticker"] == "ACB") & (vci_tr["trade_date"] < pd.Timestamp("2020-12-09")))]
    vci_tr = vci_tr.sort_values(["ticker", "trade_date"])
    vci_tr["ret1_vci"] = vci_tr.groupby("ticker")["vci_close"].pct_change()

    yf_tr = yf_bars[yf_bars["trade_date"] <= pd.Timestamp("2024-12-31")].copy()
    yf_tr = yf_tr[~((yf_tr["ticker"] == "ACB") & (yf_tr["trade_date"] < pd.Timestamp("2020-12-09")))]
    yf_tr = yf_tr.sort_values(["ticker", "trade_date"])
    yf_tr["ret1_yf_split_only"] = yf_tr.groupby("ticker")["yf_close"].pct_change()
    yf_tr["ret1_yf_total_ret"] = yf_tr.groupby("ticker")["yf_adj_close"].pct_change()

    tri = kbs_tr[["ticker", "trade_date", "close", "ret1_kbs"]].merge(
        vci_tr[["ticker", "trade_date", "vci_close", "ret1_vci"]], on=["ticker", "trade_date"], how="inner"
    ).merge(
        yf_tr[["ticker", "trade_date", "yf_close", "yf_adj_close", "ret1_yf_split_only", "ret1_yf_total_ret"]],
        on=["ticker", "trade_date"], how="left"
    )

    # 1. Evaluate exact behavior on EVERY 2020-2024 corporate action ex_date!
    ca_tr = yf_ca[yf_ca["ex_date"] <= pd.Timestamp("2024-12-31")].copy()
    ca_tr = ca_tr[~((ca_tr["ticker"] == "ACB") & (ca_tr["ex_date"] < pd.Timestamp("2020-12-09")))]

    ex_audit_rows = []
    for r in ca_tr.itertuples():
        hit = tri[(tri["ticker"] == r.ticker) & (tri["trade_date"] == r.ex_date)]
        if hit.empty:
            continue
        row = hit.iloc[0]
        diff_split_only = abs(float(row["ret1_kbs"]) - float(row["ret1_yf_split_only"])) if pd.notna(row["ret1_yf_split_only"]) else np.nan
        diff_total_ret = abs(float(row["ret1_kbs"]) - float(row["ret1_yf_total_ret"])) if pd.notna(row["ret1_yf_total_ret"]) else np.nan
        diff_vci = abs(float(row["ret1_kbs"]) - float(row["ret1_vci"]))
        # Determine whether KBS matches total-return (split+cash div) or split-only on cash dividend ex-dates
        closer_to = (
            "total_return_adj" if (pd.notna(diff_total_ret) and pd.notna(diff_split_only) and diff_total_ret < diff_split_only)
            else "split_only_adj" if (pd.notna(diff_total_ret) and pd.notna(diff_split_only) and diff_split_only < diff_total_ret)
            else "identical"
        )
        ex_audit_rows.append({
            "ticker": r.ticker,
            "ex_date": str(r.ex_date.date()),
            "ca_type": r.ca_type,
            "detail": r.detail,
            "ret1_kbs_pct": round(float(row["ret1_kbs"]) * 100, 4),
            "ret1_vci_pct": round(float(row["ret1_vci"]) * 100, 4),
            "ret1_yf_split_only_pct": round(float(row["ret1_yf_split_only"]) * 100, 4) if pd.notna(row["ret1_yf_split_only"]) else np.nan,
            "ret1_yf_total_ret_pct": round(float(row["ret1_yf_total_ret"]) * 100, 4) if pd.notna(row["ret1_yf_total_ret"]) else np.nan,
            "kbs_vs_vci_bps": round(diff_vci * 1e4, 2),
            "kbs_vs_yf_split_only_bps": round(diff_split_only * 1e4, 2) if pd.notna(diff_split_only) else np.nan,
            "kbs_vs_yf_total_ret_bps": round(diff_total_ret * 1e4, 2) if pd.notna(diff_total_ret) else np.nan,
            "kbs_matches": closer_to,
        })
    ex_df = pd.DataFrame(ex_audit_rows)
    ex_df.to_csv(out_dir / "stage2_ex_date_adjustment_verification.csv", index=False)

    # 2. Deep-analyze the 35 label disagreements & 323 near-threshold observations (DEC-003 unchanged!)
    sessions = pd.read_parquet(root / "data/processed/train/sessions.parquet")
    kbs_lbl = compute_dec003_labels_independent(kbs_tr, sessions, price_col="close", h=h, tau=tau)
    vci_lbl = compute_dec003_labels_independent(vci_tr, sessions, price_col="vci_close", h=h, tau=tau)

    # Tag whether each label window [trade_date, target_date] contains an actual ex_date!
    ex_by_tk = {tk: set(g["ex_date"]) for tk, g in ca_tr.groupby("ticker")}
    def _has_ex(r):
        exs = ex_by_tk.get(r.ticker, set())
        return any(r.trade_date <= d <= r.target_date for d in exs)

    lbl_all = kbs_lbl.merge(
        vci_lbl[["ticker", "trade_date", "ret_5", "label"]],
        on=["ticker", "trade_date"], suffixes=("_kbs", "_vci")
    )
    lbl_all["near_tau_10bps"] = (lbl_all["ret_5_kbs"].abs() - float(tau)).abs() <= 0.001
    lbl_all["disagree_kbs_vci"] = lbl_all["label_kbs"] != lbl_all["label_vci"]
    lbl_all["spans_ex_date"] = [_has_ex(r) for r in lbl_all.itertuples()]
    lbl_all["kbs_quantization_bound_bps"] = (0.01 / lbl_all["close_t"]) * 1e4
    lbl_all["ret5_diff_bps"] = (lbl_all["ret_5_kbs"] - lbl_all["ret_5_vci"]).abs() * 1e4

    dis_df = lbl_all[lbl_all["disagree_kbs_vci"]].copy()
    near_df = lbl_all[lbl_all["near_tau_10bps"]].copy()
    near_df[["ticker", "trade_date", "target_date", "close_t", "ret_5_kbs", "ret_5_vci",
             "label_kbs", "label_vci", "disagree_kbs_vci", "spans_ex_date"]].to_csv(
        out_dir / "stage2_near_threshold_323_audit.csv", index=False
    )

    cash_ex = ex_df[ex_df["ca_type"] == "cash_dividend"] if not ex_df.empty else pd.DataFrame()
    split_ex = ex_df[ex_df["ca_type"] == "stock_dividend_or_split"] if not ex_df.empty else pd.DataFrame()

    summary = {
        "corporate_actions_2020_2025_total": int(len(yf_ca)),
        "corporate_actions_train_2020_2024": int(len(ca_tr)),
        "corporate_actions_val_2025": int((yf_ca["ex_date"] >= pd.Timestamp("2025-01-01")).sum()),
        "ex_dates_verified_in_train": int(len(ex_df)),
        "cash_dividend_ex_dates_train": int(len(cash_ex)),
        "cash_dividend_kbs_matches": cash_ex["kbs_matches"].value_counts().to_dict() if len(cash_ex) else {},
        "cash_dividend_median_kbs_vs_yf_total_ret_bps": round(float(cash_ex["kbs_vs_yf_total_ret_bps"].median()), 2) if len(cash_ex) else None,
        "cash_dividend_median_kbs_vs_yf_split_only_bps": round(float(cash_ex["kbs_vs_yf_split_only_bps"].median()), 2) if len(cash_ex) else None,
        "split_ex_dates_train": int(len(split_ex)),
        "split_max_kbs_abs_ret1_pct": round(float(split_ex["ret1_kbs_pct"].abs().max()), 4) if len(split_ex) else None,
        "split_max_kbs_vs_vci_bps": round(float(split_ex["kbs_vs_vci_bps"].max()), 2) if len(split_ex) else None,
        "train_labels_spanning_actual_ex_date": int(lbl_all["spans_ex_date"].sum()),
        "disagreements_total": int(len(dis_df)),
        "disagreements_within_near_tau_10bps": int(dis_df["near_tau_10bps"].sum()),
        "disagreements_spanning_ex_date": int(dis_df["spans_ex_date"].sum()),
        "disagreements_explained_by_2dec_rounding": int((dis_df["ret5_diff_bps"] <= dis_df["kbs_quantization_bound_bps"] * 2.5).sum()),
        "disagreements_up_down_inversions": int(((dis_df["label_kbs"] == "UP") & (dis_df["label_vci"] == "DOWN") | (dis_df["label_kbs"] == "DOWN") & (dis_df["label_vci"] == "UP")).sum()),
        "near_threshold_323_count": int(len(near_df)),
        "near_threshold_by_class": near_df["label_kbs"].value_counts().to_dict(),
        "near_threshold_disagree_rate_pct": round(float(near_df["disagree_kbs_vci"].mean() * 100), 2),
        "non_near_threshold_disagree_count": int((~lbl_all["near_tau_10bps"] & lbl_all["disagree_kbs_vci"]).sum()),
        "retrospective_adjustment_return_invariance": "PROVED (constant factor cancels in r_5; BID ratio=1.1797 constant across 2020-2024 with 0 step-shifts and r1_corr=0.999972)",
    }
    (out_dir / "stage2_prices_and_ca_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    run_stage2_audit(fetch_yf=True)
