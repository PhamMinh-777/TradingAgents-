"""
Unit tests cho module src/utils.
"""

import os
import pytest
import pandas as pd
from src.utils.config import load_config, load_research_config
from src.utils.logger import setup_logger
from src.utils.seed import set_seed
from src.utils.assert_no_future import assert_no_future
from src.utils.check_env import check_environment
from src.utils.paths import get_project_root, CONFIG_PATH, RESEARCH_CONFIG_PATH


def test_project_root():
    """Kiểm tra đường dẫn project root và sự tồn tại của file cấu hình."""
    root = get_project_root()
    assert root.exists()
    assert (root / "config" / "config.yaml").exists()


def test_load_config():
    """Kiểm tra việc tải file cấu hình YAML."""
    cfg = load_config(CONFIG_PATH)
    assert isinstance(cfg, dict)
    assert "tickers" in cfg
    assert "state_owned" in cfg["tickers"]
    assert "private" in cfg["tickers"]
    assert "VCB" in cfg["tickers"]["state_owned"]
    assert "dates" in cfg
    assert cfg["dates"]["start_date"] == "2020-01-01"
    assert cfg["dates"]["end_date"] == "2026-09-30"
    assert "trading" in cfg
    assert cfg["trading"]["horizon_h"] == 5
    assert cfg["trading"]["decision_every_n_days"] == 5


def test_setup_logger(tmp_path):
    """Kiểm tra khởi tạo logger ghi ra console và file."""
    logger = setup_logger("test_logger", log_file="test.log")
    assert logger is not None
    logger.info("Test logging message")


def test_set_seed():
    """Kiểm tra hàm cố định seed ngẫu nhiên."""
    set_seed(42)
    assert os.environ.get("PYTHONHASHSEED") == "42"


def test_assert_no_future_valid():
    """Kiểm tra assert_no_future không báo lỗi khi dữ liệu hoàn toàn trong quá khứ."""
    df = pd.DataFrame({
        "date": ["2023-01-01", "2023-06-01", "2024-01-01"],
        "price": [10.0, 11.0, 12.0]
    })
    # Không ném ngoại lệ khi as_of >= mọi mốc trong df
    assert_no_future(df, as_of="2024-01-01")
    assert_no_future(df, as_of="2024-12-31")


def test_assert_no_future_violation():
    """Kiểm tra assert_no_future phát hiện và ném lỗi khi có bản ghi tương lai."""
    df = pd.DataFrame({
        "date": ["2023-01-01", "2024-05-01", "2025-01-01"],
        "price": [10.0, 11.0, 12.0]
    })
    with pytest.raises(ValueError, match="Look-ahead violation"):
        assert_no_future(df, as_of="2024-01-01")


def test_assert_no_future_empty():
    """Kiểm tra assert_no_future hoạt động bình thường với DataFrame rỗng."""
    df = pd.DataFrame()
    assert_no_future(df, as_of="2024-01-01")


def test_check_environment():
    """Kiểm tra hàm kiểm tra biến môi trường."""
    res = check_environment()
    assert isinstance(res, bool)


def test_load_research_config_bm02_compliance():
    """Kiểm tra configs/research.yaml và các tài liệu Phase 00 tuân thủ chặt chẽ BM02.docx."""
    root = get_project_root()
    required_docs = [
        "AGENTS.md",
        "PROJECT_BRIEF.md",
        "RESEARCH_PLAN.md",
        "PROGRESS.md",
        "DECISIONS.md",
        "CHANGELOG.md",
        "README.md",
        "configs/research.yaml",
    ]
    for rel_path in required_docs:
        p = root / rel_path
        assert p.exists(), f"Thiếu file bắt buộc của Phase 00: {rel_path}"
        assert p.stat().st_size > 100, f"File rỗng hoặc quá ngắn: {rel_path}"

    rcfg = load_research_config(RESEARCH_CONFIG_PATH)
    assert rcfg["scope"]["exchange"] == "HOSE"
    all_tickers = rcfg["tickers"]["state_owned"] + rcfg["tickers"]["private"]
    assert rcfg["scope"]["min_tickers"] <= len(all_tickers) <= rcfg["scope"]["max_tickers"]

    splits = rcfg["dates"]["splits"]
    assert rcfg["dates"]["allow_random_shuffle"] is False
    assert splits["train"]["start"] == "2020-01-01"
    assert splits["train"]["end"] == "2024-12-31"
    assert splits["validation"]["start"] == "2025-01-01"
    assert splits["validation"]["end"] == "2025-12-31"
    assert splits["test"]["start"] == "2026-01-01"
    assert splits["test"]["end"] == "2026-09-30"
    assert pd.Timestamp(splits["train"]["end"]) < pd.Timestamp(splits["validation"]["start"])
    assert pd.Timestamp(splits["validation"]["end"]) < pd.Timestamp(splits["test"]["start"])

    assert set(rcfg["task"]["classes"]) == {"UP", "DOWN", "SIDEWAYS"}
    assert rcfg["budget"]["total_cap_vnd"] == 2600000
    assert rcfg["llm"]["temperature"] == 0.0
