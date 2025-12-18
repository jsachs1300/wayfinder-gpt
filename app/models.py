from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class LoggingLevel(str, Enum):
    """Log level choices for routing decisions."""

    SILENT = "silent"
    INFO = "info"
    DEBUG = "debug"


class ConfidenceBand(str, Enum):
    """Discrete confidence bands derived from agreement scores."""

    STRONG = "strong"
    MODERATE = "moderate"
    LOW = "low"


class PolicyRule(BaseModel):
    """A structured representation of a policy rule.

    Rules are intentionally kept minimal for now but can be expanded as the
    enforcement engine becomes more expressive. All rule types are explicit
    and deterministic.
    """

    intent: str = Field(..., description="Intent label the rule targets")
    force_model: Optional[str] = Field(
        None, description="If set, this model must be used for the given intent"
    )
    restrict_allowed_models: Optional[List[str]] = Field(
        None,
        description=(
            "If provided, the eligible models for this intent are limited to the"
            " intersection of this list and other allowlists."
        ),
    )


class ApiToken(BaseModel):
    """API token configuration acting as a policy boundary."""

    token: str
    trusted_anchor_model: Optional[str] = None
    allowed_models: List[str] = Field(default_factory=list)
    denied_models: List[str] = Field(default_factory=list)
    policy_rules: List[PolicyRule] = Field(default_factory=list)
    confidence_threshold: float = 0.6
    logging_level: LoggingLevel = LoggingLevel.INFO


class RoutingKnowledgeRecord(BaseModel):
    """Captures accumulated routing signals for an intent cluster."""

    model_votes: Dict[str, int] = Field(default_factory=dict)
    agreement_score: float = 0.0
    confidence_level: ConfidenceBand = ConfidenceBand.LOW
    last_updated: datetime = Field(default_factory=datetime.utcnow)
    decay_factor: float = 0.95


class RoutingRequest(BaseModel):
    """Payload received by the routing API."""

    api_token: str
    query: str
    user_config_models: Optional[List[str]] = None


class RoutingDecision(BaseModel):
    """Explainable routing decision returned to the caller."""

    selected_model: str
    reason: str
    confidence_level: ConfidenceBand
    uncertainty_present: bool


class RoutingResponse(BaseModel):
    """Full routing response payload."""

    model: str
    routing_decision: RoutingDecision


class OpinionPollResult(BaseModel):
    """Represents the result of an opinion polling round."""

    intent: str
    model_votes: Dict[str, int]
    agreement_score: float
    confidence_level: ConfidenceBand
    timestamp: datetime = Field(default_factory=datetime.utcnow)

