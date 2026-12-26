"""Offline synthetic records only."""
import pandas as pd
import pytest

from src.data.events import standardize_corporate_events
from src.data.fundamentals import standardize_statements_to_long
from src.data.news import parse_vn_datetime, generate_article_id
from src.data.phase02 import ZONE, eligible, stage, window
from src.utils.assert_no_future import assert_no_future


def test_exact_cutoff():
    cutoff = pd.Timestamp("2024-04-01 12:00", tz=ZONE)
    df = pd.DataFrame({"published_at": [cutoff, cutoff + pd.Timedelta(seconds=1)]})
    with pytest.raises(ValueError, match="Look-ahead"):
        assert_no_future(df, as_of=cutoff, date_col="published_at")
    assert len(eligible(df, "published_at", as_of=cutoff)) == 1
    with pytest.raises(ValueError):
        eligible(df.assign(published_at=pd.NaT), "published_at", as_of=cutoff)


def test_archive_dates_and_identity():
    assert parse_vn_datetime("2024-01-01") is None
    assert parse_vn_datetime("2024-01-01T19:00:00Z").day == 2
    assert generate_article_id("https://example.org/?id=1") != generate_article_id("https://example.org/?id=2")
    with pytest.raises(ValueError):
        window("2026-01-01T00:00:00+07:00")


def test_split_order(tmp_path):
    df = pd.DataFrame({"t": pd.to_datetime(["2025-01-01", "2024-12-31"]).tz_localize(ZONE)})
    report = stage(df, tmp_path, "fixture", "t", as_of="2025-01-01T00:00:00+07:00")
    assert [report["splits"][s]["rows"] for s in ("train", "validation")] == [1, 1]
    assert not (tmp_path / "fixture_test.parquet").exists()


def test_v6_fixture():
    raw = pd.DataFrame([dict(report_period="2023Q4", item_id=12, item_value=9, item_unit="VND")])
    df = standardize_statements_to_long("TEST", raw, "balance")
    assert df.iloc[0].item_unit == "VND"
    assert df.iloc[0].available_date == pd.Timestamp("2024-02-14")
    events = standardize_corporate_events(pd.DataFrame([dict(ex_right_date="2024-02-01")]), "TEST")
    assert events.announce_date.isna().all()

def test_cafef_paging_and_rejections(tmp_path, monkeypatch):
    import time
    import requests
    import json
    from pathlib import Path
    from src.data.news import crawl_cafef

    monkeypatch.setattr(time, "sleep", lambda _: None)
    stamp = pd.Timestamp("2024-01-15 08:30", tz=ZONE)
    pages = []

    def get(url, params, **kwargs):
        response = requests.Response()
        response.status_code = 200
        if params:
            pages.append(params["PageIndex"])
            batch = [dict(LinkDetail="/test", DeployDate=f"/Date({stamp.value // 1000000})/"),
                     dict(LinkDetail="/invalid")] if len(pages) == 1 else []
            response._content = json.dumps({"Data": batch}).encode()
        else:
            response._content = (Path(__file__).parent / "fixtures/sample_cafef.html").read_bytes()
        return response

    monkeypatch.setattr(requests, "get", get)
    report = crawl_cafef(["VCB"], tmp_path, as_of=stamp)
    assert pages == [1, 2]
    assert report["splits"]["train"]["rows"] == 1
    assert pd.read_parquet(tmp_path / "rejected_news.parquet").reason.tolist() == ["invalid DeployDate"]


def test_official_notice_reconciliation(tmp_path, monkeypatch):
    import time
    import requests
    import json
    from src.data import hose
    from src.data.disclosures import crawl_disclosures

    when = pd.Timestamp("2024-01-15 08:30", tz=ZONE)
    rows = [dict(news_id=k, ticker="TEST", posted_at_candidate=when, title="fixture",
                 detail_url=f"https://example.org/{k}") for k in (1, 2)]
    pd.DataFrame(rows).to_parquet(tmp_path / "candidates.parquet")
    monkeypatch.setattr(time, "sleep", lambda _: None)
    monkeypatch.setattr(hose, "collect", lambda **kwargs: tmp_path)
    monkeypatch.setattr(hose, "audit", lambda *a, **kw: None)

    def get(url, **kwargs):
        k = int(url[-1])
        response = requests.Response()
        response.status_code = 200
        response._content = json.dumps({"data": dict(id=k, code="TEST", summary="fixture",
            postedDate=int(when.timestamp()), approvedDate=int(when.timestamp()), deleted=k == 2)}).encode()
        return response

    monkeypatch.setattr(requests, "get", get)
    report = crawl_disclosures(tmp_path, as_of=when)
    assert report["splits"]["train"]["rows"] == 1
    assert pd.read_parquet(tmp_path / "rejected_disclosures.parquet").source_id.tolist() == ["2"]


def test_real_hose_cms_quirks_and_prelisting_guard(tmp_path, monkeypatch):
    """Verify real api.hsx.vn quirks (code=None, CMS migration approvedDate > postedDate) and ACB pre-HOSE guard."""
    import json
    import time
    import requests
    from src.data import hose
    from src.data.disclosures import crawl_disclosures

    t_valid = pd.Timestamp("2023-08-16 14:45:00", tz=ZONE)
    t_pre_acb = pd.Timestamp("2020-10-20 10:00:00", tz=ZONE)  # ACB listed on HOSE 2020-12-09
    cms_approved = int(pd.Timestamp("2024-04-26 15:00:00", tz=ZONE).timestamp())

    rows = [
        dict(news_id=101, ticker="MBB", posted_at_candidate=t_valid, category=203,
             title="MBB: Báo cáo tài chính Quý 2/2023", detail_url="https://example.org/101"),
        dict(news_id=102, ticker="ACB", posted_at_candidate=t_pre_acb, category=343,
             title="ACB: Thông báo chuyển sàn", detail_url="https://example.org/102"),
    ]
    pd.DataFrame(rows).to_parquet(tmp_path / "candidates.parquet")
    monkeypatch.setattr(time, "sleep", lambda _: None)
    monkeypatch.setattr(hose, "collect", lambda **kwargs: tmp_path)
    monkeypatch.setattr(hose, "audit", lambda *a, **kw: None)

    def get(url, **kwargs):
        nid = int(url.rsplit("/", 1)[-1])
        stamp = int((t_valid if nid == 101 else t_pre_acb).timestamp())
        payload = {
            "data": dict(
                id=nid,
                code=None,  # Real HOSE API sets code=null
                summary="<p>Công bố BCTC hợp nhất Q2/2023</p>",
                postedDate=stamp,
                createdDate=stamp,
                approvedDate=cms_approved,  # Real HOSE CMS migration timestamp > postedDate
                updatedDate=None,
                deleted=0,
                catId=203 if nid == 101 else 343,
                link="https://staticfile.hsx.vn/Uploads/BCTC_Q2.pdf",
            )
        }
        res = requests.Response()
        res.status_code = 200
        res._content = json.dumps(payload).encode("utf8")
        return res

    monkeypatch.setattr(requests, "get", get)
    report = crawl_disclosures(tmp_path, as_of=pd.Timestamp("2024-12-31 23:59:00", tz=ZONE))
    assert report["splits"]["train"]["rows"] == 1

    staged_disc = pd.read_parquet(tmp_path / "disclosures_train.parquet")
    assert staged_disc.iloc[0]["ticker"] == "MBB"
    assert staged_disc.iloc[0]["event_type"] == "earnings"
    assert "https://staticfile.hsx.vn/Uploads/BCTC_Q2.pdf" in staged_disc.iloc[0]["attachment_urls"]

    rej = pd.read_parquet(tmp_path / "rejected_disclosures.parquet")
    assert rej["source_id"].tolist() == ["102"]
    assert rej["reason"].tolist() == ["pre_hose_listing"]


def test_phase02_to_phase03_and_phase05_contracts(tmp_path):
    """End-to-end offline contract test: Phase 02 tables plug directly into Phase 03 & Phase 05."""
    import numpy as np
    from src.data.events import reconcile_events_with_disclosures
    from src.data.fundamentals import normalize_banking_statements, standardize_statements_to_long
    from src.data.phase02 import normalize_market_bars, promote_staged_tables, stage
    from src.eventstudy.market import study
    from src.features.pipeline import banking, targets, technical
    from src.regime.causal import Detector

    b_dates = pd.bdate_range("2023-01-02", periods=160)
    rng = np.random.default_rng(42)
    idx_close = 1050.0 * np.cumprod(1.0 + rng.normal(0.0004, 0.008, len(b_dates)))
    vcb_close = 80.0 * np.cumprod(1.0 + 0.8 * pd.Series(idx_close).pct_change().fillna(0.0).to_numpy() + rng.normal(0.0, 0.006, len(b_dates)))

    raw_frames = {
        "VNINDEX": pd.DataFrame({
            "date": b_dates,
            "Open": idx_close * 0.998,
            "High": idx_close * 1.005,
            "Low": idx_close * 0.995,
            "Close": idx_close,
            "Volume": 500_000_000,
        }),
        "VCB": pd.DataFrame({
            "date": b_dates,
            "Open": vcb_close * 0.998,
            "High": vcb_close * 1.006,
            "Low": vcb_close * 0.994,
            "Close": vcb_close,
            "Volume": 1_500_000,
        }),
        "ACB": pd.DataFrame({
            "date": [pd.Timestamp("2020-06-01"), b_dates[0]],
            "Open": [20.0, 25.0],
            "High": [20.5, 25.5],
            "Low": [19.8, 24.8],
            "Close": [20.2, 25.2],
            "Volume": [1_000_000, 1_200_000],
        }),
    }

    cutoff = pd.Timestamp("2024-12-31 23:59:59", tz=ZONE)
    ohlcv_df, vnindex_df, sessions_df, rej_bars = normalize_market_bars(raw_frames, as_of=cutoff)
    assert "pre_hose_listing" in rej_bars["reason"].tolist()
    assert len(vnindex_df) == 160

    # Verify Phase 03 technical & target contracts
    vcb_only = ohlcv_df[ohlcv_df["ticker"] == "VCB"].copy()
    feat_df = technical(vcb_only, sessions_df, as_of=cutoff)
    lbl_df = targets(vcb_only, sessions_df, as_of=cutoff)
    assert not feat_df.empty and not lbl_df.empty

    # Verify Phase 02 fundamentals -> Phase 03 banking() contract with HOSE category-203 timestamp link
    disc_time = pd.Timestamp(b_dates[130].date(), tz=ZONE) + pd.Timedelta(hours=16, minutes=10)
    disclosures_df = pd.DataFrame([{
        "ticker": "VCB",
        "disclosure_id": "9001",
        "category": 203,
        "event_type": "earnings",
        "title": "VCB: Công bố BCTC Quý 1/2023",
        "body": "Báo cáo tài chính hợp nhất Quý 1/2023",
        "published_at": disc_time,
        "source_url": "https://api.hsx.vn/n/api/v1/1/news/9001",
        "raw_sha256": "a" * 64,
    }])

    raw_bal = pd.DataFrame([
        dict(report_period="2023Q1", item_id="Cho vay khách hàng", item_value=1_100_000, item_unit="million_VND"),
        dict(report_period="2023Q1", item_id="Tiền gửi của khách hàng", item_value=1_300_000, item_unit="million_VND"),
        dict(report_period="2023Q1", item_id="Tổng vốn chủ sở hữu", item_value=150_000, item_unit="million_VND"),
        dict(report_period="2023Q1", item_id="Tổng cộng tài sản", item_value=1_800_000, item_unit="million_VND"),
    ])
    # Place filing inside (2023-03-31, 2023-03-31 + 60d]
    q1_filing_time = pd.Timestamp("2023-04-25 17:00:00", tz=ZONE)
    disc_for_fund = disclosures_df.assign(published_at=q1_filing_time)
    long_bal = standardize_statements_to_long("VCB", raw_bal, "balance")
    norm_fund = normalize_banking_statements(long_bal, as_of=cutoff, disclosures_df=disc_for_fund)
    assert (norm_fund["availability_method"] == "verified").all()
    assert (norm_fund["available_date"] == q1_filing_time).all()
    ratios_df = banking(norm_fund, as_of=cutoff)
    assert set(ratios_df["ratio"]) == {"loan_deposit_proxy", "equity_assets"}

    # Verify events reconciliation
    prov_ev = pd.DataFrame([
        dict(ticker="VCB", event_type="earnings", announce_date=pd.NaT, ex_date=pd.Timestamp("2023-08-01"), record_date=pd.NaT, value=0.1),
        dict(ticker="VCB", event_type="cash_dividend", announce_date=pd.NaT, ex_date=pd.Timestamp("2021-01-10"), record_date=pd.NaT, value=0.08),
    ])
    acc_ev, rej_ev = reconcile_events_with_disclosures(prov_ev, disclosures_df, as_of=cutoff)
    assert len(acc_ev) == 1 and acc_ev.iloc[0]["disclosure_id"] == "9001"
    assert len(rej_ev) == 1 and rej_ev.iloc[0]["reason"] == "unmatched_official_disclosure"

    # Verify Phase 05 Detector.fit & Event Study on Phase 02 tables
    det = Detector.fit(vnindex_df, as_of=cutoff)
    ev_table, ev_excl = study(vnindex_df, vcb_only, disclosures_df, as_of=cutoff)
    assert det.trend_band > 0
    assert not ev_table.empty and ev_excl.empty

    # Verify staging & promotion keeps Test locked
    staging = tmp_path / "staging"
    processed = tmp_path / "processed"
    stage(vcb_only, staging, "ohlcv_long", "available_at", as_of=cutoff)
    stage(vnindex_df, staging, "vnindex", "available_at", as_of=cutoff)
    promo = promote_staged_tables(
        staging,
        {"ohlcv_long": "available_at", "vnindex": "available_at"},
        as_of=cutoff,
        processed_dir=processed,
    )
    assert promo["test_locked"] is True
    assert (processed / "train" / "ohlcv_long.parquet").is_file()
    assert (processed / "validation" / "ohlcv_long.parquet").is_file()
    assert not (processed / "test").exists()


def test_cross_source_news_merge(tmp_path):
    """Chronological cross-source deduplication keeps earliest publication across CafeF & Vietstock."""
    from src.data.news import merge_and_stage_news_frames

    t1 = pd.Timestamp("2024-03-10 08:00:00", tz=ZONE)
    t2 = pd.Timestamp("2024-03-10 09:30:00", tz=ZONE)
    f_cafef = pd.DataFrame([{
        "article_id": "a1",
        "url": "https://cafef.vn/vcb-bao-lai-ky-luc-nam-2023.chn",
        "title": "Vietcombank báo lãi kỷ lục hơn 41000 tỷ đồng trong năm 2023",
        "lead": "Ngân hàng TMCP Ngoại thương Việt Nam VCB tiếp tục dẫn đầu lợi nhuận toàn ngành.",
        "body": "Vietcombank ghi nhận tăng trưởng tín dụng ổn định và kiểm soát nợ xấu dưới 1 phần trăm.",
        "source": "cafef",
        "published_at": t1,
        "crawled_at": t1,
    }])
    f_vs = pd.DataFrame([{
        "article_id": "a2",
        "url": "https://vietstock.vn/2024/03/vcb-bao-lai-ky-luc-2023.htm",
        "title": "Vietcombank báo lãi kỷ lục hơn 41000 tỷ đồng trong năm 2023",
        "lead": "Ngân hàng TMCP Ngoại thương Việt Nam VCB tiếp tục dẫn đầu lợi nhuận toàn ngành.",
        "body": "Bản tin tổng hợp lại số liệu lợi nhuận trước thuế của Vietcombank.",
        "source": "vietstock",
        "published_at": t2,
        "crawled_at": t2,
    }])
    rep = merge_and_stage_news_frames([f_vs, f_cafef], tmp_path, as_of=t2)
    assert rep["splits"]["train"]["rows"] == 1
    kept = pd.read_parquet(tmp_path / "news_train.parquet")
    assert kept.iloc[0]["source"] == "cafef"
