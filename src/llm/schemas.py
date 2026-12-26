"""Evidence-grounded extraction schema v1."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Signal(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    event_type: Literal["report", "governance", "ownership", "dividend", "other"]
    sentiment_polarity: Literal["negative", "neutral", "positive"]
    sentiment_score: float = Field(ge=-1, le=1)
    impact_direction: Literal["positive", "negative", "neutral", "unknown"]
    salience: float = Field(ge=0, le=1)
    evidence_span: str = Field(min_length=1)
    expected_horizon: Literal["short", "medium", "long", "unknown"]
    confidence: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def consistent(self):
        sign = "positive" if self.sentiment_score > 0 else "negative" if self.sentiment_score < 0 else "neutral"
        if sign != self.sentiment_polarity or not self.evidence_span.strip():
            raise ValueError("Inconsistent sentiment or blank evidence")
        return self
