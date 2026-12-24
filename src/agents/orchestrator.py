"""Phase 04 Multi-Agent Architecture & Controlled Coordinator Synthesis (referencing TradingAgents)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.agents.context import (
    build_fundamental_context,
    build_news_disclosure_context,
    build_technical_context,
)
from src.agents.runtime import LocalAgentLLM
from src.agents.schemas import (
    SPECIALIST_AGENTS,
    CoordinatorDecision,
    SpecialistReport,
    validate_grounded_output,
)
from src.data.phase02 import window
from src.utils.config import load_research_config
from src.utils.paths import ROOT_DIR

PROMPT_FILES = {
    "technical_analyst": "prompts/agents/technical_v1.yaml",
    "fundamental_analyst": "prompts/agents/fundamental_v1.yaml",
    "news_disclosure_analyst": "prompts/agents/news_disclosure_v1.yaml",
    "coordinator_judge": "prompts/agents/coordinator_v1.yaml",
}


def load_agent_prompts(root: Path = ROOT_DIR) -> dict[str, dict[str, Any]]:
    prompts: dict[str, dict[str, Any]] = {}
    for role, rel_path in PROMPT_FILES.items():
        data = yaml.safe_load((root / rel_path).read_text(encoding="utf-8-sig"))
        prompts[role] = data
    return prompts


class MultiAgentPipeline:
    """
    Controlled Multi-Agent decision pipeline:
      1. Technical Analysis Agent (as_of quantitative indicators)
      2. Fundamental Analysis Agent (as_of available_date filings/ratios)
      3. News & Disclosure Agent (as_of HOSE disclosures + financial news + Phase 03 signals)
      4. Controlled Coordinator / Judge (grounded synthesis with citation verification)
    """

    def __init__(
        self,
        *,
        llm: LocalAgentLLM | None = None,
        cfg: dict[str, Any] | None = None,
        prompts_root: Path = ROOT_DIR,
    ) -> None:
        self.cfg = cfg or load_research_config()
        self.llm = llm or LocalAgentLLM(cfg=self.cfg)
        self.prompts = load_agent_prompts(prompts_root)
        self.approved_tickers = set(
            self.cfg["tickers"]["state_owned"] + self.cfg["tickers"]["private"]
        )

    def _run_specialist(
        self,
        role: str,
        payload: dict[str, Any],
        allowed_ids: list[str],
    ) -> dict[str, Any]:
        prompt_cfg = self.prompts[role]
        call = self.llm.generate(
            role=role,
            prompt_version=int(prompt_cfg["version"]),
            system_prompt=prompt_cfg["system"],
            user_payload=payload,
            json_schema=SpecialistReport.model_json_schema(),
            num_predict=560,
        )
        status, parsed, ungrounded = validate_grounded_output(
            call["raw_text"], SpecialistReport, allowed_ids
        )
        fallback_used = status != "valid"
        if fallback_used:
            final_report = {
                "label": "SIDEWAYS",
                "confidence": 0.0,
                "rationale": f"Fallback SIDEWAYS due to {status}",
                "cited_evidence_ids": [allowed_ids[0]],
                "primary_event_type": "none",
            }
        else:
            final_report = parsed

        return {
            "agent": role,
            "audit_status": status,
            "fallback_used": fallback_used,
            "ungrounded_ids": ungrounded,
            "report": final_report,
            "allowed_evidence_ids": allowed_ids,
            "cache_hit": call["cache_hit"],
            "cache_key": call["cache_key"],
            "latency_s": call["latency_s"],
            "input_tokens": call["input_tokens"],
            "output_tokens": call["output_tokens"],
        }

    def decide(
        self,
        *,
        ticker: str,
        as_of: str | pd.Timestamp,
        bars: pd.DataFrame,
        sessions: pd.DataFrame,
        fundamentals: pd.DataFrame,
        disclosures: pd.DataFrame,
        news: pd.DataFrame,
        extracted_signals: pd.DataFrame | None = None,
        scaler_stats: dict[str, Any] | None = None,
        vnindex: pd.DataFrame | None = None,
        regime_context: dict[str, Any] | None = None,
        event_priors: dict[str, Any] | None = None,
        lookback_days: int = 30,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """
        Produce a grounded 3-class reference decision and 3 Phase-05-compatible specialist vote rows.
        Strictly enforces `as_of` and never touches locked test split unless explicitly configured.
        """
        if ticker not in self.approved_tickers:
            raise ValueError(f"Ticker {ticker} is outside approved HOSE universe")

        _, cutoff = window(as_of)
        test_start = pd.Timestamp(self.cfg["dates"]["splits"]["test"]["start"], tz=cutoff.tz)
        if self.cfg["dates"]["splits"]["test"].get("locked", True) and cutoff >= test_start:
            raise ValueError("Held-out test split is locked; Phase 04 cannot run on test dates")

        tech_payload, tech_ids = build_technical_context(
            ticker, cutoff, bars, sessions, scaler_stats=scaler_stats, vnindex=vnindex
        )
        fund_payload, fund_ids = build_fundamental_context(ticker, cutoff, fundamentals)
        news_payload, news_ids = build_news_disclosure_context(
            ticker, cutoff, disclosures, news, extracted_signals=extracted_signals, lookback_days=lookback_days
        )

        specialists: dict[str, dict[str, Any]] = {
            "technical_analyst": self._run_specialist("technical_analyst", tech_payload, tech_ids),
            "fundamental_analyst": self._run_specialist("fundamental_analyst", fund_payload, fund_ids),
            "news_disclosure_analyst": self._run_specialist("news_disclosure_analyst", news_payload, news_ids),
        }

        combined_allowed_ids: list[str] = []
        for role in SPECIALIST_AGENTS:
            for eid in specialists[role]["allowed_evidence_ids"]:
                if eid not in combined_allowed_ids:
                    combined_allowed_ids.append(eid)

        coord_payload: dict[str, Any] = {
            "ticker": ticker,
            "as_of": cutoff.isoformat(),
            "specialist_reports": {
                role: {
                    "label": specialists[role]["report"]["label"],
                    "confidence": specialists[role]["report"]["confidence"],
                    "rationale": specialists[role]["report"]["rationale"],
                    "key_signals": specialists[role]["report"].get("key_signals", []),
                    "cited_evidence_ids": specialists[role]["report"]["cited_evidence_ids"],
                    "primary_event_type": specialists[role]["report"]["primary_event_type"],
                    "audit_status": specialists[role]["audit_status"],
                }
                for role in SPECIALIST_AGENTS
            },
            "allowed_evidence_ids": combined_allowed_ids,
        }
        if regime_context is not None:
            coord_payload["market_regime_vnindex"] = regime_context
        if event_priors:
            coord_payload["historical_event_study_priors"] = event_priors
        coord_prompt = self.prompts["coordinator_judge"]
        coord_call = self.llm.generate(
            role="coordinator_judge",
            prompt_version=int(coord_prompt["version"]),
            system_prompt=coord_prompt["system"],
            user_payload=coord_payload,
            json_schema=CoordinatorDecision.model_json_schema(),
            num_predict=640,
        )
        coord_status, coord_parsed, coord_ungrounded = validate_grounded_output(
            coord_call["raw_text"], CoordinatorDecision, combined_allowed_ids
        )
        coord_fallback = coord_status != "valid"
        if coord_fallback:
            final_decision = {
                "trend_class": "SIDEWAYS",
                "confidence": 0.0,
                "rationale": f"Coordinator fallback SIDEWAYS due to {coord_status}",
                "cited_evidence_ids": [combined_allowed_ids[0]],
                "dissent_summary": "Fallback triggered by grounding/schema failure",
            }
        else:
            final_decision = coord_parsed

        # Build Phase 05-compatible specialist votes rows
        vote_rows: list[dict[str, Any]] = []
        for role in SPECIALIST_AGENTS:
            rep = specialists[role]["report"]
            vote_rows.append({
                "ticker": ticker,
                "agent": role,
                "decision_at": cutoff,
                "available_at": cutoff,
                "label": rep["label"],
                "confidence": float(rep["confidence"]),
                "evidence_id": str(rep["cited_evidence_ids"][0]),
                "event_type": str(rep["primary_event_type"]),
                "audit_status": specialists[role]["audit_status"],
            })

        total_in = coord_call["input_tokens"] + sum(specialists[r]["input_tokens"] for r in SPECIALIST_AGENTS)
        total_out = coord_call["output_tokens"] + sum(specialists[r]["output_tokens"] for r in SPECIALIST_AGENTS)
        total_lat = coord_call["latency_s"] + sum(specialists[r]["latency_s"] for r in SPECIALIST_AGENTS)
        cache_hits = int(coord_call["cache_hit"]) + sum(int(specialists[r]["cache_hit"]) for r in SPECIALIST_AGENTS)
        fresh_calls = [call for call in [*specialists.values(), coord_call] if not call["cache_hit"]]

        decision_record = {
            "ticker": ticker,
            "as_of": cutoff.isoformat(),
            "trend_class": final_decision["trend_class"],
            "confidence": float(final_decision["confidence"]),
            "rationale": final_decision["rationale"],
            "cited_evidence_ids": final_decision["cited_evidence_ids"],
            "dissent_summary": final_decision.get("dissent_summary", ""),
            "key_risks": final_decision.get("key_risks", ""),
            "coordinator_audit_status": coord_status,
            "coordinator_fallback_used": coord_fallback,
            "coordinator_ungrounded_ids": coord_ungrounded,
            "specialist_audit_statuses": {r: specialists[r]["audit_status"] for r in SPECIALIST_AGENTS},
            "specialist_labels": {r: specialists[r]["report"]["label"] for r in SPECIALIST_AGENTS},
            "specialist_confidences": {r: float(specialists[r]["report"]["confidence"]) for r in SPECIALIST_AGENTS},
            "specialist_evidence_ids": {r: specialists[r]["report"]["cited_evidence_ids"] for r in SPECIALIST_AGENTS},
            "total_input_tokens": total_in,
            "total_output_tokens": total_out,
            "total_latency_s": round(total_lat, 4),
            "uncached_usage": {
                field: sum(call[field] for call in fresh_calls)
                for field in ("input_tokens", "output_tokens", "latency_s")
            },
            "cache_hits": cache_hits,
            "total_calls": 4,
        }
        return decision_record, vote_rows
