"""Read the same point-in-time release as the Phase 04 pipeline."""
from hashlib import sha256
from io import BytesIO
import json

import pandas as pd

from src.data.phase02 import ZONE, eligible, window
from src.features.news_extractor import prepare_pit_news_table
from src.features.technical import build_technical_features
from src.live.data_updater import _enrich_pending_news_with_vn_rules
from src.utils.assert_no_future import assert_no_future
from src.utils.config import load_research_config
from src.utils.paths import ROOT_DIR


def validation_end():
    end = load_research_config()["dates"]["splits"]["validation"]["end"]
    return pd.Timestamp(end, tz=ZONE) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)


def _read(base, manifest, name, column, *, as_of):
    parts = []
    for split in ("train", "validation"):
        spec = manifest["tables"][name][split]
        path = base / split / f"{name}.parquet"
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != spec["sha256"]:
            raise ValueError(f"Checksum mismatch: {split}/{name}")
        frame = pd.read_parquet(BytesIO(raw))
        if frame.empty or len(frame) != spec["rows"]:
            raise ValueError(f"Unexpected row count: {split}/{name}")
        parts.append(frame)
    return eligible(pd.concat(parts, ignore_index=True), column, as_of=as_of)


def statements(frame, *, as_of):
    """Keep only published consolidated quarterly balances in VND."""
    frame = eligible(frame, "available_date", as_of=as_of)
    frame = frame.loc[
        frame.frequency.eq("quarter") & frame.scope.eq("consolidated")
        & frame.unit.eq("VND") & frame.statement_type.eq("balance")
        & frame.item_code.isin(["assets", "loans", "customer_deposits", "equity"])
    ].copy()
    keys = ["ticker", "period_end", "available_date", "availability_method", "source_id", "version"]
    wide = frame.pivot(index=keys, columns="item_code", values="value").reset_index()
    wide = wide.sort_values("available_date").drop_duplicates(["ticker", "period_end"], keep="last")
    wide["fiscal_period_end"] = pd.to_datetime(wide.period_end)
    wide["fiscal_period"] = wide.fiscal_period_end.dt.to_period("Q").astype(str)
    wide["pit_status"] = wide.availability_method
    wide["report_basis"] = "consolidated"
    wide["pit_eligible"] = True
    for code in ("assets", "loans", "customer_deposits", "equity"):
        if code not in wide:
            wide[code] = float("nan")
    wide["total_assets_bil"] = wide.assets / 1e9
    wide["loans_bil"] = wide.loans / 1e9
    wide["deposits_bil"] = wide.customer_deposits / 1e9
    wide["equity_bil"] = wide.equity / 1e9
    wide["ldr_proxy"] = wide.loans / wide.customer_deposits.where(wide.customer_deposits > 0)
    assert_no_future(wide, as_of=as_of, date_col="available_date")
    wide["available_date"] = wide.available_date.dt.tz_localize(None).dt.normalize()
    return wide


def load_dashboard(*, as_of, root=ROOT_DIR):
    _, cutoff = window(as_of)
    cfg = load_research_config()
    if cutoff < pd.Timestamp(cfg["dates"]["splits"]["validation"]["start"], tz=ZONE):
        raise ValueError("Expected a validation cutoff")
    base = root / cfg["data"]["processed_dir"]
    manifest = json.loads((base / "dataset_release_v2.json").read_bytes())
    if manifest["test_locked"] is not True or manifest["dec003_preserved"] is not True:
        raise ValueError("Expected a locked release")
    tickers = cfg["tickers"]["state_owned"] + cfg["tickers"]["private"]
    bars = _read(base, manifest, "ohlcv_long", "available_at", as_of=cutoff)
    bars = bars[bars.ticker.isin(tickers)]
    if not bars.price_unit.eq(cfg["project"]["price_unit"]).all():
        raise ValueError("Unexpected price unit")
    index = _read(base, manifest, "vnindex", "available_at", as_of=cutoff)
    index = index.sort_values("trade_date").copy()
    index["VNI_ret"] = index.close.pct_change(fill_method=None)
    idx = index[["trade_date", "close", "source", "VNI_ret"]].rename(
        columns={"close": "VNI_Close", "source": "vni_data_source"})
    market = bars.merge(idx, on="trade_date", how="left", validate="many_to_one").rename(
        columns={"trade_date": "date", "source": "stock_data_source",
                 **{k: k.title() for k in ("open", "high", "low", "close", "volume")}})
    tech = build_technical_features(market)
    assert_no_future(tech, as_of=cutoff.tz_localize(None), date_col="date")
    if set(tech.loc[tech.date == tech.date.max(), "ticker"]) != set(tickers):
        raise ValueError("Incomplete last market session")
    # All modalities share the last available close, including on non-trading days.
    close = bars.available_at.max()
    fund = statements(_read(base, manifest, "fundamentals", "available_date", as_of=close), as_of=close)
    events = _read(base, manifest, "corporate_events", "announced_at", as_of=close)
    events["raw_text"] = events.announced_at.dt.strftime("Công bố %d/%m/%Y") + " · " + events.source
    articles = _read(base, manifest, "news", "published_at", as_of=close)
    articles = articles.explode("tickers").rename(columns={"tickers": "source_symbol"})
    articles = articles[articles.source_symbol.isin(tickers)]
    notices = _read(base, manifest, "disclosures", "published_at", as_of=close).rename(
        columns={"ticker": "source_symbol", "source_url": "url", "disclosure_id": "article_id"})
    notices["lead"] = ""
    fields = ["article_id", "source_symbol", "url", "published_at", "title", "lead", "source"]
    news = prepare_pit_news_table(pd.concat([articles[fields], notices[fields]], ignore_index=True), tech.date)
    news = news[news.effective_date <= tech.date.max()].copy()
    news["extraction_status"] = "PENDING_LLM_EXTRACTION"
    news["summary_en"] = news.lead.fillna("")
    news, _ = _enrich_pending_news_with_vn_rules(news)
    assert_no_future(news, as_of=close, date_col="published_at")
    info = {"release": manifest["release_version"], "synced_at": close.isoformat(),
            "sources": sorted(news.source.dropna().unique().tolist()),
            "ohlcv": {"total_rows": len(tech)}, "news": {"total_live_news_rows": len(news)},
            "fundamentals": {"total_rows": len(fund), "eligible_rows": len(fund)}}
    return tech, news, fund, events, info
