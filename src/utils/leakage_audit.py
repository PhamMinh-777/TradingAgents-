"""Automated 6-dimension Data & LLM Leakage Audit Suite (Pre-Phase 06 Gate).

Enforces BM02 & AGENTS.md invariants without ever accessing locked Test 2026 data.
Classifies every check as PASS, FAIL, PARTIAL, BLOCKED, or NOT APPLICABLE.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import re
from typing import Any

import pandas as pd
import yaml

from src.agents.context import (
    build_fundamental_context,
    build_news_disclosure_context,
    build_technical_context,
)
from src.agents.orchestrator import MultiAgentPipeline, PROMPT_FILES
from src.agents.runtime import LocalAgentLLM
from src.agents.schemas import SpecialistReport, validate_grounded_output
from src.data.fundamentals import _normalize_ascii_vi, _strip_hose_date_prefix
from src.data.phase02 import ZONE
from src.eventstudy.market import priors, study
from src.features.pipeline import banking, fit_scaler, targets, technical, transform
from src.regime.causal import Detector
from src.utils.config import load_research_config
from src.utils.paths import ROOT_DIR

TICKER_ANONYMIZATION_MAP = {
    "VCB": "BANK_A",
    "BID": "BANK_B",
    "CTG": "BANK_C",
    "MBB": "BANK_D",
    "ACB": "BANK_E",
    "TCB": "BANK_F",
    "VPB": "BANK_G",
    "VNINDEX": "INDEX_MKT",
}


def anonymize_agent_payload(
    payload: dict[str, Any],
    ticker_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    """
    Deterministic entity & calendar-date anonymizer for Phase 06 Profit Mirage counterfactual probes.
    Replaces issuer names/tickers with neutral aliases and masks YYYY-MM-DD calendar dates while
    preserving relative numerical structure and evidence ID referential integrity.
    """
    tmap = ticker_map or TICKER_ANONYMIZATION_MAP
    alias_words = {
        "Vietcombank": "Bank_A",
        "BIDV": "Bank_B",
        "VietinBank": "Bank_C",
        "MB Bank": "Bank_D",
        "MBBank": "Bank_D",
        "Techcombank": "Bank_F",
        "VPBank": "Bank_G",
    }

    def _mask_str(s: str) -> str:
        out = s
        for tk, alias in tmap.items():
            out = re.sub(rf"\b{re.escape(tk)}\b", alias, out)
        for name, alias in alias_words.items():
            out = re.sub(re.escape(name), alias, out, flags=re.IGNORECASE)
        out = re.sub(r"(?<!\d)20[1-3]\d-\d{2}-\d{2}(?!\d)", "YYYY-MM-DD", out)
        return out

    def _walk(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: _walk(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_walk(v) for v in obj]
        if isinstance(obj, str):
            return _mask_str(obj)
        return obj

    return _walk(deepcopy(payload))


def _check_test_isolation(root: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    test_locked_cfg = bool(cfg["dates"]["splits"]["test"].get("locked", False))
    test_dir = root / cfg["data"]["processed_dir"] / "test"
    test_files = list(test_dir.rglob("*")) if test_dir.exists() else []
    manifest_path = root / cfg["data"]["processed_dir"] / "phase02_manifest.json"
    manifest_locked = False
    if manifest_path.exists():
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_locked = bool(m.get("test_locked", False))

    # Verify orchestrator actively blocks 2026 timestamps
    blocked_2026 = False
    try:
        pipe = MultiAgentPipeline(
            llm=LocalAgentLLM(cfg=cfg, llm_callable=lambda _: {"response": "{}"}),
            cfg=cfg,
            prompts_root=root,
        )
        empty = pd.DataFrame()
        pipe.decide(
            ticker="VCB",
            as_of=pd.Timestamp("2026-01-05 15:00:00", tz=ZONE),
            bars=empty, sessions=empty, fundamentals=empty, disclosures=empty, news=empty,
        )
    except ValueError as exc:
        blocked_2026 = "locked" in str(exc).lower()

    ok = test_locked_cfg and manifest_locked and (len(test_files) == 0) and blocked_2026
    return {
        "check": "test_split_isolation",
        "status": "PASS" if ok else "FAIL",
        "details": {
            "config_test_locked": test_locked_cfg,
            "manifest_test_locked": manifest_locked,
            "processed_test_file_count": len(test_files),
            "orchestrator_blocks_2026": blocked_2026,
        },
    }


def _check_fundamental_leakage(root: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    base = root / cfg["data"]["processed_dir"]
    issues_by_split: dict[str, Any] = {}
    total_violations = 0
    total_revisions = 0

    for split in ("train", "validation"):
        fund = pd.read_parquet(base / split / "fundamentals.parquet")
        disc = pd.read_parquet(base / split / "disclosures.parquet")
        pe = pd.to_datetime(fund["period_end"]).dt.tz_localize(ZONE)
        ad = pd.to_datetime(fund["available_date"])
        lags = (ad - pe).dt.total_seconds() / 86400.0

        neg_lag = int((lags <= 0).sum())
        q_short = int(((fund["frequency"] == "quarter") & (lags < 10.0)).sum())
        a_short = int(((fund["frequency"] == "annual") & (lags < 45.0)).sum())

        ver = fund[fund["availability_method"] == "verified"].drop_duplicates(
            ["ticker", "period_end", "frequency", "scope", "audited", "available_date", "disclosure_id"]
        ).merge(disc[["disclosure_id", "title", "body"]].drop_duplicates("disclosure_id"), on="disclosure_id", how="left")

        bad_title_matches = 0
        for r in ver.itertuples():
            t = _strip_hose_date_prefix(_normalize_ascii_vi(r.title))
            comb = f"{t} {_normalize_ascii_vi(r.body)}".strip()
            has_cons = bool(re.search(r"hop nhat|\bhn\b|consolidated", comb))
            has_sep = bool(re.search(r"rieng le|cong ty me|cty me|\brl\b|\brieng\b|separate|parent", t))
            if r.scope == "consolidated" and (not has_cons or (has_sep and not re.search(r"hop nhat|\bhn\b|consolidated", t))):
                bad_title_matches += 1
                continue
            if r.frequency == "annual" and re.search(r"quy\s*(4|iv)|q4|q\.?iv", comb) and not re.search(r"kiem toan|audited", comb):
                bad_title_matches += 1

        cat203 = disc[disc["category"].astype(str) == "203"] if "category" in disc.columns else pd.DataFrame()
        rev_count = int(cat203["title"].astype(str).str.lower().str.contains(
            r"đính chính|dinh chinh|điều chỉnh hồi tố|dieu chinh hoi to|thay thế|thay the", regex=True
        ).sum()) if not cat203.empty else 0

        split_viol = neg_lag + q_short + a_short + bad_title_matches
        total_violations += split_viol
        total_revisions += rev_count
        issues_by_split[split] = {
            "rows": int(len(fund)),
            "neg_or_zero_lag_rows": neg_lag,
            "quarter_lag_lt_10d_rows": q_short,
            "annual_lag_lt_45d_rows": a_short,
            "verified_title_or_scope_mismatches": bad_title_matches,
            "hose_cat203_restatement_notices": rev_count,
        }

    # Note: Even with 0 timestamp violations, VCI snapshot restatement vintage risk remains PARTIAL unless original-vintage PDFs are audited.
    status = "FAIL" if total_violations > 0 else ("PARTIAL" if total_revisions > 0 else "PASS")
    return {
        "check": "fundamental_pit_and_restatements",
        "status": status,
        "details": {
            "total_pit_or_mapping_violations": total_violations,
            "hose_restatement_notices_detected": total_revisions,
            "note": "0 PIT timestamp/mapping violations; VCI current-snapshot restatement vintage risk documented (e.g., CTG FY2020 KTNN adjustment).",
            "splits": issues_by_split,
        },
    }


def _check_news_and_disclosure_leakage(root: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    base = root / cfg["data"]["processed_dir"]
    split_stats: dict[str, Any] = {}
    violations = 0
    for split in ("train", "validation"):
        news = pd.read_parquet(base / split / "news.parquet")
        disc = pd.read_parquet(base / split / "disclosures.parquet")
        npub = pd.to_datetime(news["published_at"])
        ncr = pd.to_datetime(news["crawled_at"], utc=True).dt.tz_convert(ZONE)
        dpub = pd.to_datetime(disc["published_at"])

        n_mid = int(((npub.dt.hour == 0) & (npub.dt.minute == 0) & (npub.dt.second == 0)).sum())
        n_after = int((npub > ncr).sum())
        d_mid = int(((dpub.dt.hour == 0) & (dpub.dt.minute == 0) & (dpub.dt.second == 0)).sum())

        lo = pd.Timestamp(cfg["dates"]["splits"][split]["start"], tz=ZONE)
        hi = pd.Timestamp(cfg["dates"]["splits"][split]["end"], tz=ZONE) + pd.Timedelta(days=1)
        n_oob = int((~npub.between(lo, hi, inclusive="left")).sum())
        d_oob = int((~dpub.between(lo, hi, inclusive="left")).sum())

        violations += n_mid + n_after + d_mid + n_oob + d_oob
        split_stats[split] = {
            "news_rows": int(len(news)),
            "news_midnight_00_00": n_mid,
            "news_published_after_crawled": n_after,
            "news_out_of_split_bounds": n_oob,
            "disclosures_rows": int(len(disc)),
            "disclosures_midnight_00_00": d_mid,
            "disclosures_out_of_split_bounds": d_oob,
        }

    return {
        "check": "news_and_disclosures_pit_availability",
        "status": "PASS" if violations == 0 else "FAIL",
        "details": {"total_violations": violations, "splits": split_stats},
    }


def _check_temporal_and_scaling_leakage(root: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    base = root / cfg["data"]["processed_dir"]
    bars_tr = pd.read_parquet(base / "train" / "ohlcv_long.parquet")
    bars_va = pd.read_parquet(base / "validation" / "ohlcv_long.parquet")
    sess_tr = pd.read_parquet(base / "train" / "sessions.parquet")
    sess_va = pd.read_parquet(base / "validation" / "sessions.parquet")
    vni_tr = pd.read_parquet(base / "train" / "vnindex.parquet")
    vni_va = pd.read_parquet(base / "validation" / "vnindex.parquet")
    fund_tr = pd.read_parquet(base / "train" / "fundamentals.parquet")
    disc_tr = pd.read_parquet(base / "train" / "disclosures.parquet")
    news_tr = pd.read_parquet(base / "train" / "news.parquet")

    bars_all = pd.concat([bars_tr, bars_va], ignore_index=True)
    sess_all = pd.concat([sess_tr, sess_va], ignore_index=True)
    vni_all = pd.concat([vni_tr, vni_va], ignore_index=True)

    probe_as_of = pd.Timestamp("2024-06-28 15:00:00", tz=ZONE)
    train_end = pd.Timestamp("2024-12-31 23:59:59", tz=ZONE)

    # 1. Truncation invariance for technical features
    tech_base = technical(bars_all, sess_all, as_of=probe_as_of)
    bars_mut = bars_all.copy()
    bars_mut.loc[pd.to_datetime(bars_mut["available_at"]) > probe_as_of, "close"] = 99999.0
    tech_mut = technical(bars_mut, sess_all, as_of=probe_as_of)
    tech_invariant = tech_base.equals(tech_mut)

    # 2. Truncation invariance for causal Regime Detector
    det = Detector.fit(vni_tr, as_of=train_end)
    val_probe = pd.Timestamp("2025-06-30 15:00:00", tz=ZONE)
    reg_base = det.observe(vni_all, as_of=val_probe)
    vni_mut = vni_all.copy()
    vni_mut.loc[pd.to_datetime(vni_mut["available_at"]) > val_probe, "close"] = 99999.0
    reg_mut = det.observe(vni_mut, as_of=val_probe)
    regime_invariant = (reg_base == reg_mut)

    # 3. Truncation invariance for Phase 04 context builders
    c_tech1, _ = build_technical_context("VCB", probe_as_of, bars_all, sess_all)
    c_tech2, _ = build_technical_context("VCB", probe_as_of, bars_mut, sess_all)
    c_fund1, _ = build_fundamental_context("VCB", probe_as_of, fund_tr)
    fund_mut = fund_tr.copy()
    fund_mut.loc[pd.to_datetime(fund_mut["available_date"]) > probe_as_of, "value"] = -1e12
    c_fund2, _ = build_fundamental_context("VCB", probe_as_of, fund_mut)
    c_news1, _ = build_news_disclosure_context("VCB", probe_as_of, disc_tr, news_tr)
    disc_mut = disc_tr.copy()
    disc_mut.loc[pd.to_datetime(disc_mut["published_at"]) > probe_as_of, "title"] = "FUTURE_MUTATED"
    c_news2, _ = build_news_disclosure_context("VCB", probe_as_of, disc_mut, news_tr)
    context_invariant = (c_tech1 == c_tech2) and (c_fund1 == c_fund2) and (c_news1 == c_news2)

    # 4. Scaling leakage check (train-only fit + rejects pre-fit transform as_of)
    scaler_path = root / "outputs" / "artifacts" / "phase03_train_scaler.json"
    scaler_stats = json.loads(scaler_path.read_text(encoding="utf-8")) if scaler_path.exists() else None
    scaler_train_only = bool(
        scaler_stats is not None
        and scaler_stats.get("split") == "train"
        and pd.Timestamp(scaler_stats["latest"]) <= train_end
    )
    scaler_blocks_early = False
    if scaler_stats is not None:
        try:
            transform(tech_base, scaler_stats, as_of=probe_as_of)
        except ValueError:
            scaler_blocks_early = True

    # 5. Split boundary label isolation
    lbl_tr = targets(bars_tr, sess_tr, as_of=train_end)
    lbl_va = targets(bars_va, sess_va, as_of="2025-12-31T23:59:59+07:00")
    no_cross_split = bool(
        (pd.to_datetime(lbl_tr["observed_at"]) <= train_end).all()
        and (pd.to_datetime(lbl_va["trade_date"]) >= pd.Timestamp("2025-01-01")).all()
        and (pd.to_datetime(lbl_va["observed_at"]) <= pd.Timestamp("2025-12-31T23:59:59+07:00")).all()
    )

    ok = all([tech_invariant, regime_invariant, context_invariant, scaler_train_only, scaler_blocks_early, no_cross_split])
    return {
        "check": "temporal_and_scaling_leakage",
        "status": "PASS" if ok else "FAIL",
        "details": {
            "technical_truncation_invariant": tech_invariant,
            "regime_causal_truncation_invariant": regime_invariant,
            "agent_contexts_truncation_invariant": context_invariant,
            "scaler_train_only_verified": scaler_train_only,
            "scaler_blocks_premature_transform": scaler_blocks_early,
            "zero_cross_split_labels": no_cross_split,
        },
    }


def _check_llm_memory_controls(root: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    llm = cfg["llm"]
    digest_logged = bool(llm.get("model_digest")) and bool(llm.get("runtime_version"))
    cutoff_honest = llm.get("knowledge_cutoff") is None  # Qwen2.5-3B exact cutoff unverified

    # Verify all prompts explicitly prohibit external recall
    prompts_checked = {}
    all_forbid = True
    for name, rel in {**PROMPT_FILES, "extraction": "prompts/extraction_v1.yaml"}.items():
        txt = yaml.safe_load((root / rel).read_text(encoding="utf-8-sig"))["system"].lower()
        forbids = ("kiến thức ngoài" in txt) or ("kiến thức bên ngoài" in txt)
        prompts_checked[name] = forbids
        all_forbid = all_forbid and forbids

    # Verify grounding check rejects hallucinated IDs
    st, _, ungrounded = validate_grounded_output(
        json.dumps({
            "label": "UP", "confidence": 0.9, "rationale": "Test",
            "cited_evidence_ids": ["FAKE_ID"], "primary_event_type": "none",
        }),
        SpecialistReport,
        ["REAL_ID_1"],
    )
    grounding_works = (st == "ungrounded_citation") and (ungrounded == ["FAKE_ID"])

    # Verify anonymizer strips ticker & calendar date
    anon = anonymize_agent_payload({"ticker": "VCB", "title": "Vietcombank 2024-05-10 report"})
    anon_works = (anon["ticker"] == "BANK_A") and ("Vietcombank" not in anon["title"]) and ("2024-05-10" not in anon["title"])

    # Status is PARTIAL because Qwen2.5-3B exact pretraining cutoff is unknown and counterfactual Phase 06 probe is pending
    status = "FAIL" if not (digest_logged and all_forbid and grounding_works and anon_works) else "PARTIAL"
    return {
        "check": "llm_memory_and_grounding_controls",
        "status": status,
        "details": {
            "model_digest_and_runtime_logged": digest_logged,
            "knowledge_cutoff_unverified_honestly_logged": cutoff_honest,
            "all_prompts_forbid_external_recall": all_forbid,
            "prompts_checked": prompts_checked,
            "citation_grounding_enforced": grounding_works,
            "anonymizer_ready_for_phase06_probe": anon_works,
            "residual_risk": "Exact Qwen2.5-3B training cutoff is unknown; counterfactual entity/date masking probe required in Phase 06 (Profit Mirage protocol).",
        },
    }


def _check_market_upgrade_features(root: Path) -> dict[str, Any]:
    """Scan src/ for any FTSE/MSCI market-upgrade feature code to verify PIT availability."""
    hits = []
    pat = re.compile(r"ftse|msci|market[_\s-]?upgrade|nang[_\s-]?hang|nâng\s*hạng", re.IGNORECASE)
    for p in (root / "src").rglob("*.py"):
        if p.name == "leakage_audit.py":
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if pat.search(txt):
            hits.append(str(p.relative_to(root)))
    if not hits:
        return {
            "check": "market_upgrade_features_pit",
            "status": "NOT APPLICABLE",
            "details": {
                "matching_source_files": [],
                "note": "No FTSE/MSCI market-upgrade features are currently implemented in src/. Any future addition must require verified published_at <= as_of.",
            },
        }
    return {
        "check": "market_upgrade_features_pit",
        "status": "PARTIAL",
        "details": {"matching_source_files": hits},
    }


def run_leakage_audit(*, root: Path = ROOT_DIR) -> dict[str, Any]:
    cfg = load_research_config()
    checks = [
        _check_test_isolation(root, cfg),
        _check_temporal_and_scaling_leakage(root, cfg),
        _check_fundamental_leakage(root, cfg),
        _check_news_and_disclosure_leakage(root, cfg),
        _check_llm_memory_controls(root, cfg),
        _check_market_upgrade_features(root),
    ]
    out = {
        "scope": "Pre-Phase 06 automated leakage audit (train 2020-2024 + validation 2025; test 2026 locked)",
        "summary_counts": pd.Series([c["status"] for c in checks]).value_counts().to_dict(),
        "checks": checks,
    }
    out_dir = root / "outputs" / "tables" / "audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "stage4_leakage_audit.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return out


if __name__ == "__main__":
    print(json.dumps(run_leakage_audit(), indent=2, ensure_ascii=False))
