"""Automated offline regression & leakage tests covering Stage 4 audit invariants."""
from __future__ import annotations

import json
import pandas as pd
import pytest

from src.utils.leakage_audit import (
    anonymize_agent_payload,
    run_leakage_audit,
)


def test_anonymize_agent_payload_masks_entities_and_dates():
    payload = {
        "ticker": "VCB",
        "as_of": "2024-05-15T15:00:00+07:00",
        "evidence_items": [
            {"evidence_id": "HOSE_1", "title": "Vietcombank báo cáo ngày 2024-05-10 về TCB và BIDV"}
        ],
    }
    masked = anonymize_agent_payload(payload)
    assert masked["ticker"] == "BANK_A"
    assert "2024-05-15" not in masked["as_of"]
    item_title = masked["evidence_items"][0]["title"]
    assert "Vietcombank" not in item_title
    assert "TCB" not in item_title
    assert "BIDV" not in item_title
    assert "2024-05-10" not in item_title
    assert "Bank_A" in item_title and "BANK_F" in item_title and "Bank_B" in item_title


def test_leakage_audit_test_isolation_and_temporal_pass():
    res = run_leakage_audit()
    by_name = {c["check"]: c for c in res["checks"]}
    assert by_name["test_split_isolation"]["status"] == "PASS"
    assert by_name["temporal_and_scaling_leakage"]["status"] == "PASS"
    assert by_name["fundamental_pit_and_restatements"]["details"]["total_pit_or_mapping_violations"] == 0
    assert by_name["fundamental_pit_and_restatements"]["status"] in ("PASS", "PARTIAL")
    assert by_name["news_and_disclosures_pit_availability"]["status"] == "PASS"
    assert by_name["news_and_disclosures_pit_availability"]["details"]["total_violations"] == 0
    assert by_name["llm_memory_and_grounding_controls"]["status"] in ("PASS", "PARTIAL")
    # The merged lexicons contain the phrase "nâng hạng". Keep this visible
    # for manual review and fail on any additional source matches.
    upgrade = by_name["market_upgrade_features_pit"]
    assert upgrade["status"] == "PARTIAL"
    assert {p.replace("\\", "/") for p in upgrade["details"]["matching_source_files"]} == {
        "src/agents/specialists.py", "src/live/data_updater.py", "src/live/notification_digest.py",
    }
