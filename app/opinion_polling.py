from __future__ import annotations

import asyncio
import random
from typing import List

from app.models import ConfidenceBand, OpinionPollResult


class OpinionPollingService:
    """Async stub that simulates gathering model opinions.

    In production this would fan out to models, ask for a routing suggestion,
    and aggregate results. Here we simulate with random votes to exercise the
    knowledge store update flow.
    """

    def __init__(self, candidate_models: List[str]) -> None:
        self.candidate_models = candidate_models

    async def poll(self, intent: str) -> OpinionPollResult:
        await asyncio.sleep(0)  # non-blocking placeholder
        votes = {model: random.randint(0, 3) for model in self.candidate_models}
        total_votes = sum(votes.values()) or 1
        agreement = max(votes.values()) / total_votes
        confidence = (
            ConfidenceBand.STRONG
            if agreement >= 0.75
            else ConfidenceBand.MODERATE
            if agreement >= 0.5
            else ConfidenceBand.LOW
        )
        return OpinionPollResult(
            intent=intent,
            model_votes=votes,
            agreement_score=agreement,
            confidence_level=confidence,
        )

