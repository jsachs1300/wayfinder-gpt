from __future__ import annotations

import asyncio
from typing import List, Optional

from app.intent import IntentClassifier
from app.knowledge import InMemoryRoutingKnowledgeStore, compute_agreement
from app.models import (
    ApiToken,
    ConfidenceBand,
    OpinionPollResult,
    RoutingDecision,
    RoutingKnowledgeRecord,
    RoutingResponse,
)
from app.opinion_polling import OpinionPollingService
from app.policy import PolicyDecision, PolicyEnforcer

DEFAULT_GENERALIST_MODEL = "gpt-4o-mini"


class RoutingEngine:
    """Core orchestrator for policy enforcement and routing decisions."""

    def __init__(
        self,
        knowledge_store: InMemoryRoutingKnowledgeStore,
        policy_enforcer: PolicyEnforcer,
        intent_classifier: IntentClassifier,
        opinion_polling: OpinionPollingService,
    ) -> None:
        self.knowledge_store = knowledge_store
        self.policy_enforcer = policy_enforcer
        self.intent_classifier = intent_classifier
        self.opinion_polling = opinion_polling

    async def route(
        self, query: str, token: ApiToken, user_config_models: Optional[List[str]]
    ) -> RoutingResponse:
        intent = self.intent_classifier.classify(query)
        policy_decision: PolicyDecision = self.policy_enforcer.apply(
            intent, token, user_config_models
        )

        if policy_decision.forced_model:
            return RoutingResponse(
                model=policy_decision.forced_model,
                routing_decision=RoutingDecision(
                    selected_model=policy_decision.forced_model,
                    reason=policy_decision.reason,
                    confidence_level=ConfidenceBand.STRONG,
                    uncertainty_present=False,
                ),
            )

        knowledge_record = self.knowledge_store.get(intent)

        selected, reason, uncertainty = self._select_model_from_knowledge(
            knowledge_record,
            token.confidence_threshold,
            token.trusted_anchor_model,
            policy_decision.allowed_models,
        )

        asyncio.create_task(self._refresh_knowledge(intent, policy_decision.allowed_models))

        return RoutingResponse(
            model=selected,
            routing_decision=RoutingDecision(
                selected_model=selected,
                reason=reason,
                confidence_level=knowledge_record.confidence_level,
                uncertainty_present=uncertainty,
            ),
        )

    def _select_model_from_knowledge(
        self,
        knowledge_record: RoutingKnowledgeRecord,
        threshold: float,
        anchor_model: Optional[str],
        allowed_models: Optional[List[str]],
    ) -> tuple[str, str, bool]:
        model_votes = knowledge_record.model_votes
        if allowed_models and "*" not in allowed_models:
            model_votes = {m: votes for m, votes in model_votes.items() if m in allowed_models}
        agreement_score, confidence_level = compute_agreement(model_votes)

        if agreement_score >= threshold and model_votes:
            best_model = max(model_votes, key=model_votes.get)
            return best_model, "consensus_within_threshold", confidence_level == ConfidenceBand.LOW

        if anchor_model:
            return anchor_model, "anchor_fallback_due_to_uncertainty", True

        return DEFAULT_GENERALIST_MODEL, "default_generalist_fallback", True

    async def _refresh_knowledge(self, intent: str, allowed_models: Optional[List[str]]) -> None:
        poll_result = await self.opinion_polling.poll(intent)
        if allowed_models and "*" not in allowed_models:
            filtered_votes = {m: v for m, v in poll_result.model_votes.items() if m in allowed_models}
            poll_result = OpinionPollResult(
                intent=poll_result.intent,
                model_votes=filtered_votes,
                agreement_score=poll_result.agreement_score,
                confidence_level=poll_result.confidence_level,
                timestamp=poll_result.timestamp,
            )
        self.knowledge_store.update_with_poll(poll_result)

