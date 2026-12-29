"""Offline tests for CafeF provider extensions."""
import pytest

from src.data.news import CafeFSymbolNewsClient, collect_historical_bank_news, parse_dotnet_epoch_ms


def test_cafef_rejects_locked_window_before_network():
    from src.utils.config import load_research_config

    with pytest.raises(ValueError, match="locked"):
        CafeFSymbolNewsClient().fetch_ticker_history(
            "VCB", end_date=load_research_config()["dates"]["splits"]["test"]["start"])


def test_parse_dotnet_epoch_ms():
    ts = parse_dotnet_epoch_ms("/Date(1704067200000)/")
    assert ts is not None
    assert str(ts.tz) == "Asia/Ho_Chi_Minh"
    assert ts.year == 2024
    assert parse_dotnet_epoch_ms("invalid") is None


def test_cafef_symbol_client_and_historical_collector(tmp_path):
    from unittest.mock import MagicMock, patch

    fake_json = {
        "Data": [
            {
                "Title": "Vietcombank báo lãi tăng trưởng mạnh quý 1/2024",
                "SubTitle": "Ngân hàng Ngoại thương ghi nhận lợi nhuận kỷ lục.",
                "DeployDate": "/Date(1713142800000)/",
                "LinkDetail": "/vcb-bao-lai-q1-2024.chn?utm_source=du-lieu",
            },
            {
                "Title": "VCB: Nghị quyết HĐQT phê duyệt kế hoạch 2024",
                "SubTitle": "",
                "DeployDate": "/Date(1713229200000)/",
                "LinkDetail": "/du-lieu/VCB-123/vcb-nq-hdqt.chn",
            },
        ]
    }
    mock_res = MagicMock()
    mock_res.json.return_value = fake_json
    mock_res.raise_for_status.return_value = None

    client = CafeFSymbolNewsClient(rate_limit_delay=0.0)
    with patch("requests.get", return_value=mock_res):
        rows = client.fetch_page("VCB", page_index=1)
        assert len(rows) == 2
        assert rows[1]["body"] == rows[1]["title"]

        out_valid = tmp_path / "news_clean.parquet"
        out_rej = tmp_path / "news_rejected.parquet"
        out_cov = tmp_path / "cov.csv"
        out_png = tmp_path / "cov.png"
        valid_df, rej_df, _ = collect_historical_bank_news(
            tickers=["VCB"],
            start_date="2024-01-01",
            end_date="2024-12-31",
            max_pages_per_ticker=1,
            output_path=out_valid,
            rejected_path=out_rej,
            coverage_csv=out_cov,
            coverage_png=out_png,
            client=client,
        )
        assert len(valid_df) == 2
        assert out_valid.exists()
        assert out_cov.exists()
