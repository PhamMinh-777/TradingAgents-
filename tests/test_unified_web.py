"""Offline integration of the v2 validation release, audits and council."""
from hashlib import sha256
from datetime import timedelta

import pandas as pd
import pytest

from src.data.phase02 import ZONE
from src.web.research import _read, load_dashboard, statements, validation_end


def test_unified_dashboard_rejects_test_before_io(tmp_path):
    with pytest.raises(ValueError, match="Test remains locked"):
        load_dashboard(as_of=validation_end() + timedelta(days=1), root=tmp_path)


def test_verified_table_enforces_hash_and_time(tmp_path):
    cutoff = validation_end()
    manifest = {"tables": {"bars": {}}}
    for split, offset in (("train", -366), ("validation", 0)):
        path = tmp_path / split / "bars.parquet"
        path.parent.mkdir()
        sample = pd.DataFrame({"available_at": [cutoff + timedelta(days=offset)]})
        sample.to_parquet(path)
        manifest["tables"]["bars"][split] = {"rows": 1, "sha256": sha256(path.read_bytes()).hexdigest()}
    rows = _read(tmp_path, manifest, "bars", "available_at", as_of=cutoff - timedelta(hours=1))
    assert len(rows) == 1
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        _read(tmp_path, manifest, "bars", "available_at", as_of=cutoff)


def test_balances_do_not_mix_future_revisions():
    as_of = pd.Timestamp("2025-06-30 15:00", tz=ZONE)
    rows = []
    for day, loans in ((-1, 75), (1, 99)):
        for code, value in [("loans", loans), ("customer_deposits", 100), ("assets", 200)]:
            rows.append(dict(ticker="VCB", item_code=code, value=value * 1e9, scope="consolidated",
                             period_end="2025-03-31", frequency="quarter", statement_type="balance",
                             unit="VND", available_date=as_of + timedelta(days=day),
                             source_id=str(day), version=str(day), availability_method="verified"))
    result = statements(pd.DataFrame(rows), as_of=as_of)
    assert len(result) == 1
    assert result.iloc[0].loans_bil == 75
    assert result.iloc[0].ldr_proxy == pytest.approx(.75)
    assert pd.isna(result.iloc[0].equity_bil)


def test_decision_log_allowlist(tmp_path):
    from scripts.audit_phase04 import available_runs

    for name in ("phase04", "phase04_backup_20250412_020004", "phase04_other", "phase04_backup_2025"):
        folder = tmp_path / "outputs/tables" / name
        folder.mkdir(parents=True)
        (folder / "decisions.jsonl").touch()
    assert available_runs(tmp_path) == ["phase04", "phase04_backup_20250412_020004"]


def test_shared_config():
    from src.utils.config import load_config, load_research_config

    assert load_config() == load_research_config()


def test_dashboard_works_from_verified_release_without_upstream_parquet():
    from src.utils.config import load_research_config

    tech, news, funds, events, info = load_dashboard(as_of=validation_end())
    universe = load_research_config()["tickers"]
    assert set(tech.ticker) == set(universe["state_owned"] + universe["private"])
    cutoff = pd.Timestamp(info["synced_at"])
    assert cutoff <= validation_end()
    assert news.published_at.max() <= cutoff
    assert events.announced_at.max() <= cutoff
    assert funds.available_date.max() <= cutoff.tz_localize(None)
    assert not funds.duplicated(["ticker", "period_end"]).any()
    assert (funds.total_assets_bil.dropna() > 0).all()
