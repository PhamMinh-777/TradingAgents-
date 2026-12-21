"""Stage 5 Independent Audit on Validation 2025 (2025-01-01..2025-12-31).

Checks coverage, KBS-vs-VCI price & DEC-003 label agreement, train->validation distribution drift,
feature availability, fundamental PIT timestamps, and label boundaries WITHOUT accessing 2026.
"""
from __future__ import annotations

import argparse
from decimal import Decimal
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from scripts.audit_train_labels import VCI_CHART_URL, VCI_HEADERS, compute_dec003_labels_independent
from src.data.phase02 import ZONE
from src.features.pipeline import FEATURES, banking, targets, technical, transform
from src.utils.config import load_research_config
from src.utils.paths import ROOT_DIR


def fetch_vci_val_2025(tickers: list[str], cache_path: Path, *, force: bool = False) -> pd.DataFrame:
    """Fetch independent VCI OHLCV strictly for 2025-01-01..2025-12-31 (never touches 2026)."""
    if cache_path.exists() and not force:
        return pd.read_parquet(cache_path)

    rows: list[dict[str, Any]] = []
    # Strictly cap `to` at 2026-01-01 00:00:00 UTC (2025-12-31 end of year) and filter <= 2025-12-31
    to_ts = int(pd.Timestamp("2026-01-01T00:00:00Z").timestamp())
    for sym in tickers:
        r = requests.post(
            VCI_CHART_URL,
            json={"timeFrame": "ONE_DAY", "symbols": [sym], "to": to_ts, "countBack": 320},
            headers=VCI_HEADERS,
            timeout=20,
        )
        r.raise_for_status()
        item = r.json()[0]
        times = pd.to_datetime([int(x) for x in item["t"]], unit="s", utc=True).tz_convert(ZONE)
        for dt, o, h, l, c, v in zip(times, item["o"], item["h"], item["l"], item["c"], item["v"]):
            d_naive = pd.Timestamp(dt.date())
            if pd.Timestamp("2025-01-01") <= d_naive <= pd.Timestamp("2025-12-31"):
                rows.append({
                    "ticker": sym,
                    "trade_date": d_naive,
                    "vci_open": float(o),
                    "vci_high": float(h),
                    "vci_low": float(l),
                    "vci_close": float(c),
                    "vci_volume": float(v),
                })

    df = pd.DataFrame(rows).drop_duplicates(["ticker", "trade_date"]).sort_values(["ticker", "trade_date"])
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache_path, index=False)
    return df


def run_validation_audit(*, root: Path = ROOT_DIR, fetch_vci: bool = False, tag: str = "before") -> dict[str, Any]:
    cfg = load_research_config()
    tickers = cfg["tickers"]["state_owned"] + cfg["tickers"]["private"]
    benchmark = cfg["tickers"]["benchmark"]
    h = int(cfg["task"]["horizon_h_trading_days"])
    tau = Decimal(str(cfg["task"]["sideways_threshold_tau"]))
    val_cutoff = "2025-12-31T23:59:59+07:00"
    train_cutoff = "2024-12-31T23:59:59+07:00"

    base = root / cfg["data"]["processed_dir"]
    out_dir = root / "outputs" / "tables" / "audit"
    out_dir.mkdir(parents=True, exist_ok=True)

    bars_tr = pd.read_parquet(base / "train" / "ohlcv_long.parquet")
    sess_tr = pd.read_parquet(base / "train" / "sessions.parquet")
    bars_va = pd.read_parquet(base / "validation" / "ohlcv_long.parquet")
    vni_va = pd.read_parquet(base / "validation" / "vnindex.parquet")
    sess_va = pd.read_parquet(base / "validation" / "sessions.parquet")
    fund_va = pd.read_parquet(base / "validation" / "fundamentals.parquet")
    disc_va = pd.read_parquet(base / "validation" / "disclosures.parquet")
    ev_va = pd.read_parquet(base / "validation" / "corporate_events.parquet")
    news_va = pd.read_parquet(base / "validation" / "news.parquet")

    # 1. Validation DEC-003 label boundaries & exact reconstruction
    lbl_va_pipe = targets(bars_va, sess_va, as_of=val_cutoff)
    lbl_va_indep = compute_dec003_labels_independent(bars_va, sess_va, price_col="close", h=h, tau=tau)
    lbl_tr_pipe = targets(bars_tr, sess_tr, as_of=train_cutoff)

    repro_match = bool(
        len(lbl_va_pipe) == len(lbl_va_indep)
        and (
            lbl_va_pipe.assign(trade_date=pd.to_datetime(lbl_va_pipe["trade_date"]).dt.normalize())
            .sort_values(["ticker", "trade_date"])["label"].reset_index(drop=True)
            == lbl_va_indep.sort_values(["ticker", "trade_date"])["label"].reset_index(drop=True)
        ).all()
    )
    cross_2026 = int((pd.to_datetime(lbl_va_pipe["observed_at"]) > pd.Timestamp(val_cutoff)).sum())
    cross_2024 = int((pd.to_datetime(lbl_va_pipe["trade_date"]) < pd.Timestamp("2025-01-01")).sum())

    # 2. KBS vs VCI 2025 independent cross-check
    vci_cache = root / "data/interim/audit/vci_cross_check_2025.parquet"
    vci_df = fetch_vci_val_2025(tickers + [benchmark], vci_cache, force=fetch_vci)
    vci_eq = vci_df[vci_df["ticker"].isin(tickers)].copy()
    vci_vni = vci_df[vci_df["ticker"] == benchmark].copy()

    bars_s = bars_va.assign(trade_date_norm=pd.to_datetime(bars_va["trade_date"]).dt.normalize()).sort_values(["ticker", "trade_date_norm"])
    bars_s["ret1_kbs"] = bars_s.groupby("ticker")["close"].pct_change()
    comp = bars_s.merge(vci_eq, left_on=["ticker", "trade_date_norm"], right_on=["ticker", "trade_date"], how="outer")
    comp = comp.sort_values(["ticker", "trade_date_norm"])
    comp["ret1_vci"] = comp.groupby("ticker")["vci_close"].pct_change()
    matched = comp.dropna(subset=["close", "vci_close"])

    vci_lbl_va = compute_dec003_labels_independent(vci_eq, sess_va, price_col="vci_close", h=h, tau=tau)
    lc = lbl_va_indep.merge(vci_lbl_va, on=["ticker", "trade_date"], suffixes=("_kbs", "_vci"))
    agree = (lc["label_kbs"] == lc["label_vci"])

    vni_m = vni_va.assign(trade_date_norm=pd.to_datetime(vni_va["trade_date"]).dt.normalize()).merge(
        vci_vni, left_on="trade_date_norm", right_on="trade_date", how="inner"
    ).sort_values("trade_date_norm")
    vni_corr = float(vni_m["close"].pct_change().corr(vni_m["vci_close"].pct_change()))

    # 3. Distribution drift (Train 2020-2024 vs Validation 2025)
    tr_dist = (lbl_tr_pipe["label"].value_counts(normalize=True)).to_dict()
    va_dist = (lbl_va_pipe["label"].value_counts(normalize=True)).to_dict()
    lbl_drift = {cls: round(float(va_dist.get(cls, 0) - tr_dist.get(cls, 0)), 4) for cls in ["UP", "SIDEWAYS", "DOWN"]}

    # Technical feature availability & drift (strictly using train+val causal history, train-only scaler)
    bars_all = pd.concat([bars_tr, bars_va], ignore_index=True)
    sess_all = pd.concat([sess_tr, sess_va], ignore_index=True)
    tech_all = technical(bars_all, sess_all, as_of=val_cutoff)
    tech_va = tech_all[pd.to_datetime(tech_all["trade_date"]) >= pd.Timestamp("2025-01-01")].copy()
    tech_tr = tech_all[pd.to_datetime(tech_all["trade_date"]) < pd.Timestamp("2025-01-01")].copy()
    feat_drift = {}
    for col in FEATURES:
        tr_mean = float(tech_tr[col].dropna().mean())
        tr_std = float(tech_tr[col].dropna().std())
        va_mean = float(tech_va[col].dropna().mean())
        feat_drift[col] = {
            "train_mean": round(tr_mean, 4),
            "val_mean": round(va_mean, 4),
            "shift_in_train_sd": round((va_mean - tr_mean) / tr_std, 3) if tr_std > 0 else 0.0,
            "val_non_null_pct": round(float(tech_va[col].notna().mean() * 100), 2),
        }

    # Fundamental & news coverage in Validation 2025
    fund_all = pd.concat([pd.read_parquet(base / "train" / "fundamentals.parquet"), fund_va], ignore_index=True)
    ratios_va = banking(fund_all, as_of=val_cutoff)
    ratios_2025 = ratios_va[pd.to_datetime(ratios_va["available_date"]) >= pd.Timestamp("2025-01-01", tz=ZONE)]
    pe_va = pd.to_datetime(fund_va["period_end"]).dt.tz_localize(ZONE)
    ad_va = pd.to_datetime(fund_va["available_date"])
    lags_va = (ad_va - pe_va).dt.total_seconds() / 86400.0

    news_ym = pd.to_datetime(news_va["published_at"]).dt.strftime("%Y-%m").value_counts()
    missing_news_2025 = [m for m in pd.period_range("2025-01", "2025-12", freq="M").strftime("%Y-%m") if news_ym.get(m, 0) == 0]

    summary = {
        "tag": tag,
        "scope": "validation (2025-01-01..2025-12-31), DEC-003 unchanged, test 2026 untouched",
        "coverage": {
            "ohlcv_rows": int(len(bars_va)),
            "sessions": int(len(sess_va)),
            "vnindex_rows": int(len(vni_va)),
            "missing_equity_sessions": int(len(sess_va) * len(tickers) - len(bars_va)),
            "fundamentals_rows": int(len(fund_va)),
            "fundamentals_methods": fund_va["availability_method"].value_counts().to_dict(),
            "banking_ratios_available_in_2025": int(len(ratios_2025)),
            "disclosures_rows": int(len(disc_va)),
            "corporate_events_rows": int(len(ev_va)),
            "news_rows": int(len(news_va)),
            "missing_news_months_2025": missing_news_2025,
        },
        "labels_and_boundaries": {
            "val_labels_total": int(len(lbl_va_pipe)),
            "excluded_trailing_2025_rows": int(len(bars_va) - len(lbl_va_pipe)),
            "dec003_val_counts": lbl_va_pipe["label"].value_counts().to_dict(),
            "independent_reconstruction_100pct_match": repro_match,
            "cross_into_2026_labels": cross_2026,
            "cross_from_2024_labels": cross_2024,
            "label_drift_val_minus_train": lbl_drift,
        },
        "kbs_vs_vci_2025": {
            "matched_equity_bars": int(len(matched)),
            "kbs_only_bars": int((comp["close"].notna() & comp["vci_close"].isna()).sum()),
            "vci_only_bars": int((comp["close"].isna() & comp["vci_close"].notna()).sum()),
            "ret1_corr": round(float(matched["ret1_kbs"].corr(matched["ret1_vci"])), 6),
            "days_ret1_diff_gt_50bps": int(((matched["ret1_kbs"] - matched["ret1_vci"]).abs() > 0.005).sum()),
            "dec003_exact_agreement_pct": round(float(agree.mean() * 100), 4),
            "dec003_disagreements": int((~agree).sum()),
            "vnindex_ret1_corr": round(vni_corr, 6),
        },
        "feature_drift_and_availability": feat_drift,
        "fundamentals_pit_2025": {
            "lag_days_min": round(float(lags_va.min()), 2),
            "lag_days_median": round(float(lags_va.median()), 2),
            "lag_days_max": round(float(lags_va.max()), 2),
            "neg_or_zero_lag_rows": int((lags_va <= 0).sum()),
            "annual_lag_lt_45d_rows": int(((fund_va["frequency"] == "annual") & (lags_va < 45.0)).sum()),
        },
    }
    (out_dir / f"stage5_validation_2025_{tag}.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch-vci", action="store_true")
    parser.add_argument("--tag", default="before")
    args = parser.parse_args()
    run_validation_audit(fetch_vci=args.fetch_vci, tag=args.tag)
