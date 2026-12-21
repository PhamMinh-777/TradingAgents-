"""Offline unit tests for scripts/audit_train_labels.py (synthetic fixtures only)."""
from __future__ import annotations

from decimal import Decimal
import pandas as pd
import pytest

from scripts.audit_train_labels import compute_dec003_labels_independent
from src.data.phase02 import ZONE
from src.features.pipeline import targets


@pytest.mark.parametrize(
    "final_price,expected",
    [(101.5, "SIDEWAYS"), (98.5, "SIDEWAYS"), (101.51, "UP"), (98.49, "DOWN")],
)
def test_independent_dec003_matches_pipeline_exact_boundaries(final_price, expected):
    dates = pd.bdate_range("2024-10-01", periods=6)
    ts = dates.tz_localize(ZONE) + pd.Timedelta(hours=15)
    bars = pd.DataFrame({
        "ticker": "VCB",
        "trade_date": dates,
        "close": [100.0, 100.5, 101.0, 101.0, 100.5, final_price],
        "volume": [1000] * 6,
        "available_at": ts,
    })
    sessions = pd.DataFrame({"trade_date": dates, "session_close": ts, "announced_at": ts})

    pipe = targets(bars, sessions, as_of=ts[-1])
    indep = compute_dec003_labels_independent(bars, sessions, price_col="close", h=5, tau=Decimal("0.015"))

    assert len(pipe) == len(indep) == 1
    assert pipe["label"].iloc[0] == indep["label"].iloc[0] == expected
    assert indep["session_gap"].iloc[0] == 5


def test_independent_dec003_respects_missing_session_and_holiday_calendar_span():
    # Include a 9-day holiday gap (e.g., Tet) between session 2 and session 3
    dates = pd.to_datetime([
        "2024-02-05", "2024-02-06", "2024-02-07",
        "2024-02-15", "2024-02-16", "2024-02-19", "2024-02-20",
    ])
    ts = dates.tz_localize(ZONE) + pd.Timedelta(hours=15)
    bars = pd.DataFrame({
        "ticker": "MBB",
        "trade_date": dates,
        "close": [20.0, 20.1, 20.2, 20.3, 20.4, 21.0, 21.2],
        "volume": [1000] * 7,
        "available_at": ts,
    })
    sessions = pd.DataFrame({"trade_date": dates, "session_close": ts, "announced_at": ts})

    # Drop session index 5 (2024-02-19) -> only index 1 -> index 6 has both endpoints!
    bars_missing = bars.drop(index=5).reset_index(drop=True)
    indep = compute_dec003_labels_independent(bars_missing, sessions, price_col="close", h=5, tau=Decimal("0.015"))
    assert len(indep) == 1
    assert indep["trade_date"].iloc[0] == pd.Timestamp("2024-02-06")
    assert indep["target_date"].iloc[0] == pd.Timestamp("2024-02-20")
    assert indep["session_gap"].iloc[0] == 5
    assert indep["calendar_days"].iloc[0] == 14
