"""Synthetic offline fixtures for HOSE metadata."""
import json

import pandas as pd
import pytest
import requests

from src.data import hose

CUTOFF = "2024-05-02T12:00:00+07:00"


def fixture_row(**fields):
    return dict({"relatedId": 1, "id": 2, "title": "fixture",
                 "postedDate": int(pd.Timestamp(CUTOFF).timestamp()), "catId": 203}, **fields)


def test_filter():
    rows = [fixture_row(), fixture_row(), fixture_row(id=3, postedDate=None),
            fixture_row(id=4, updatedDate=1), fixture_row(id=5, relatedId=2),
            fixture_row(id=6, postedDate=fixture_row()["postedDate"] + 1)]
    df, rejected = hose.normalize([("TEST", 1, x, "fixture") for x in rows], as_of=CUTOFF)
    assert df.news_id.tolist() == [2]
    assert rejected.reason.tolist() == ["duplicate", "missing_timestamp", "modified_or_deleted",
                                        "identity", "outside_window"]


@pytest.mark.parametrize("cutoff", ["2026-01-01T00:00:00+07:00", "2024-01-01", "NaT"])
def test_no_request_for_invalid_cutoff(cutoff):
    with pytest.raises(ValueError):
        hose.collect(as_of=cutoff)


def test_paging_and_checksum(tmp_path, monkeypatch):
    monkeypatch.setattr(hose.time, "sleep", lambda _: None)

    def fake_get(self, url, params, **kwargs):
        if "code" in params:
            data = {"list": [{"id": 1, "code": params["code"]}]}
        else:
            page = params["pageIndex"]
            data = {"list": [fixture_row(id=page)],
                    "paging": {"pageIndex": page, "totalPages": 2, "totalCount": 2}}
        response = requests.Response()
        response.status_code = 200
        response.url = url
        response._content = json.dumps({"success": True, "data": data}).encode()
        return response

    monkeypatch.setattr(requests.Session, "get", fake_get)
    run = hose.collect(as_of=CUTOFF, root=tmp_path).name
    counts = hose.audit(run, as_of=CUTOFF, root=tmp_path)
    assert (counts.category_203 == 2).all()
    next((tmp_path / "raw").rglob("*.json")).write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="checksum"):
        hose.audit(run, as_of=CUTOFF, root=tmp_path)
