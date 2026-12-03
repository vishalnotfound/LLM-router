"""Versioned, validated routing result schema (v1.0).

Every response the router produces is an instance of :class:`RouteResult`.
The router only *predicts* what the user wants; it never executes anything.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, field_validator

SCHEMA_VERSION = "1.0"

SideEffects = Literal["none", "read", "write", "destructive", "financial"]


class Status(str, Enum):
    success = "success"  # confident single intent, required fields present
    needs_clarification = "needs_clarification"  # missing required info or low-confidence guess
    ambiguous = "ambiguous"  # top candidates too close to call
    unknown = "unknown"  # nothing in the registry fits
    multi_intent = "multi_intent"  # several actions, see `tasks`
    invalid_input = "invalid_input"  # empty / non-linguistic input


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Alternative(_Strict):
    intent: str
    action: str
    target: str | None = None
    domain: str
    # Raw aggregated cosine similarity. NOT a probability.
    score: float = Field(ge=-1.0, le=1.0)


class Verification(_Strict):
    """Present when the optional NLI verifier checked the request (ROUTER_VERIFIER=nli).

    ``null`` means it did not run: it is disabled, or the request is not a
    destructive/financial one, or it is a follow-up (judged by the rules alone).
    """

    method: Literal["nli"] = "nli"
    model: str
    # True: the message contradicts the intent, so it was NOT routed for execution.
    blocked: bool
    # Highest contradiction / entailment probability over the intent's statements.
    contradiction: float = Field(ge=0.0, le=1.0)
    entailment: float = Field(ge=0.0, le=1.0)
    error: bool = False  # inference failed; the request was blocked (fail closed)


class Reasoning(_Strict):
    """How much reasoning the next model likely needs, to pick a weak or strong model.

    A heuristic, not a measurement: the intent's baseline level (a lookup is low,
    writing or debugging code is high) raised by what the message asks for
    (analysis or justification, conditions, many constraints, long or pasted text,
    code, dependent tasks). ``signals`` lists what raised it.
    """

    level: Literal["low", "medium", "high"]
    score: float = Field(ge=0.0, le=1.0)
    model_tier: Literal["weak", "strong"]
    signals: list[str] = Field(default_factory=list)


class Task(_Strict):
    """One action inside a multi-intent request."""

    index: int = Field(ge=0)
    text: str
    status: Status
    intent: str | None
    action: str | None
    target: str | None
    domain: str | None
    entities: dict[str, JsonValue] = Field(default_factory=dict)
    filters: dict[str, JsonValue] = Field(default_factory=dict)
    missing_fields: list[str] = Field(default_factory=list)
    optional_missing_fields: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    depends_on: list[int] = Field(default_factory=list)
    side_effects: SideEffects = "none"
    requires_confirmation: bool = False
    verification: Verification | None = None  # set when the NLI verifier checked this task
    reasoning: Reasoning | None = None  # how much reasoning this task needs


class ConversationContext(_Strict):
    """Explicit conversation state. The caller stores it and sends it back.

    The router keeps no hidden state between calls.
    """

    previous_message: str | None = Field(default=None, max_length=2000)
    intent: str | None = Field(default=None, max_length=100)
    action: str | None = Field(default=None, max_length=50)
    target: str | None = Field(default=None, max_length=100)
    domain: str | None = Field(default=None, max_length=50)
    entities: dict[str, JsonValue] = Field(default_factory=dict)
    filters: dict[str, JsonValue] = Field(default_factory=dict)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)

    @field_validator("entities", "filters")
    @classmethod
    def _limit_size(cls, value: dict[str, Any]) -> dict[str, Any]:
        if len(value) > 50:
            raise ValueError("at most 50 keys allowed")
        if len(str(value)) > 10_000:
            raise ValueError("value too large")
        return value


class DebugInfo(_Strict):
    normalized_text: str
    routing_text: str  # instruction part after typo correction, as embedded
    top_scores: list[Alternative] = Field(default_factory=list)
    action_scores: dict[str, float] = Field(default_factory=dict)
    typo_corrections: list[list[str]] = Field(default_factory=list)
    thresholds: dict[str, float] = Field(default_factory=dict)
    timings_ms: dict[str, float] = Field(default_factory=dict)
    fallback_used: bool = False
    model: str


class RouteResult(_Strict):
    version: Literal["1.0"] = SCHEMA_VERSION
    status: Status
    intent: str | None = None  # canonical intent id, "unknown", or None when ambiguous/multi
    action: str | None = None  # broad action, e.g. "search"
    target: str | None = None  # resource type, e.g. "job_openings"
    domain: str | None = None
    entities: dict[str, JsonValue] = Field(default_factory=dict)
    filters: dict[str, JsonValue] = Field(default_factory=dict)
    missing_fields: list[str] = Field(default_factory=list)  # required and absent
    optional_missing_fields: list[str] = Field(default_factory=list)  # useful but optional
    needs_clarification: bool = False
    clarification_question: str | None = None
    # Heuristic score in [0, 1] derived from similarity and margin. Not a calibrated
    # probability and never an authorization signal.
    confidence: float = Field(ge=0.0, le=1.0)
    response_time: float | None = Field(default=None, ge=0.0, description="Total response time in milliseconds")
    alternatives: list[Alternative] = Field(default_factory=list)
    tasks: list[Task] = Field(default_factory=list)
    is_follow_up: bool = False
    context_used: bool = False
    # How the intent was chosen: embedding similarity, supplied context, or the optional LLM fallback.
    resolved_by: Literal["embedding", "context", "fallback", "none"] = "embedding"
    side_effects: SideEffects = "none"
    requires_confirmation: bool = False
    # Set when the NLI verifier checked this request; for multi_intent see each task.
    verification: Verification | None = None
    # How much reasoning the request needs: pick a weak or strong model by `model_tier`.
    # For multi_intent it covers the whole request; each task carries its own.
    # null only for invalid_input.
    reasoning: Reasoning | None = None
    reasoning_summary: str = Field(default="", max_length=400)
    context: ConversationContext | None = None  # updated context to send back next turn
    debug: DebugInfo | None = None

    @field_validator("confidence")
    @classmethod
    def _round(cls, value: float) -> float:
        return round(value, 4)

    @field_validator("response_time")
    @classmethod
    def _round_response_time(cls, value: float | None) -> float | None:
        return round(value, 2) if value is not None else None
