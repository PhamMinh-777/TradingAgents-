"""Pydantic schemas and citation grounding validators for Phase 04 Multi-Agent system."""
from __future__ import annotations

import json
from typing import Any, Literal, Sequence

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

TrendClass = Literal["UP", "DOWN", "SIDEWAYS"]
EventType = Literal["report", "governance", "ownership", "dividend", "other", "none"]
AuditStatus = Literal["valid", "ungrounded_citation", "invalid_schema", "malformed_json"]

SPECIALIST_AGENTS: tuple[str, ...] = (
    "technical_analyst",
    "fundamental_analyst",
    "news_disclosure_analyst",
)


class SpecialistReport(BaseModel):
    """Strict output contract for each specialist LLM agent."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    label: TrendClass
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = Field(min_length=1, max_length=900)
    cited_evidence_ids: list[str] = Field(min_length=1, max_length=10)
    primary_event_type: EventType = "none"
    key_signals: list[str] = Field(default_factory=list, max_length=5)

    @field_validator("rationale")
    @classmethod
    def _non_blank_rationale(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("Rationale cannot be blank")
        return s

    @field_validator("cited_evidence_ids")
    @classmethod
    def _clean_ids(cls, v: list[str]) -> list[str]:
        cleaned = [item.strip() for item in v if isinstance(item, str) and item.strip()]
        if not cleaned:
            raise ValueError("At least one non-blank evidence ID is required")
        return cleaned


class CoordinatorDecision(BaseModel):
    """Strict output contract for the Controlled Coordinator / Judge."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    trend_class: TrendClass
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = Field(min_length=1, max_length=1000)
    cited_evidence_ids: list[str] = Field(min_length=1, max_length=15)
    dissent_summary: str = Field(default="", max_length=500)
    key_risks: str = Field(default="", max_length=400)

    @field_validator("rationale")
    @classmethod
    def _non_blank_rationale(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("Rationale cannot be blank")
        return s

    @field_validator("cited_evidence_ids")
    @classmethod
    def _clean_ids(cls, v: list[str]) -> list[str]:
        cleaned = [item.strip() for item in v if isinstance(item, str) and item.strip()]
        if not cleaned:
            raise ValueError("At least one non-blank evidence ID is required")
        return cleaned


def validate_grounded_output(
    raw_text: str | None,
    schema_cls: type[BaseModel],
    allowed_evidence_ids: Sequence[str],
) -> tuple[AuditStatus, dict[str, Any], list[str]]:
    """
    Validate raw LLM JSON against a Pydantic schema and verify every cited evidence ID
    exists verbatim in `allowed_evidence_ids`.

    Returns:
        (audit_status, parsed_dict_or_empty, ungrounded_ids)
    """
    try:
        parsed = json.loads(raw_text) if isinstance(raw_text, str) else None
        if not isinstance(parsed, dict):
            return "malformed_json", {}, []
    except (ValueError, TypeError):
        return "malformed_json", {}, []

    try:
        model_obj = schema_cls.model_validate(parsed)
    except ValidationError:
        return "invalid_schema", {}, []

    data = model_obj.model_dump()
    allowed = set(allowed_evidence_ids)
    cited = data.get("cited_evidence_ids", [])
    ungrounded = [cid for cid in cited if cid not in allowed]
    if ungrounded:
        return "ungrounded_citation", data, ungrounded
    return "valid", data, []
