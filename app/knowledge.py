from __future__ import annotations

from datetime import datetime
from threading import RLock
from typing import Dict

from app.models import ConfidenceBand, OpinionPollResult, RoutingKnowledgeRecord


class InMemoryRoutingKnowledgeStore:
    """Persistent-ish store for routing signals keyed by intent cluster."""

    def __init__(self) -> None:
        self._store: Dict[str, RoutingKnowledgeRecord] = {}
        self._lock = RLock()

    def get(self, intent: str) -> RoutingKnowledgeRecord:
        with self._lock:
            record = self._store.get(intent)
            if record:
                return record
            empty = RoutingKnowledgeRecord()
            self._store[intent] = empty
            return empty

    def update_with_poll(self, poll: OpinionPollResult) -> RoutingKnowledgeRecord:
        with self._lock:
            existing = self._store.get(poll.intent)
            if not existing:
                existing = RoutingKnowledgeRecord()
            decayed_votes = {
                model: int(count * existing.decay_factor)
                for model, count in existing.model_votes.items()
            }
            for model, votes in poll.model_votes.items():
                decayed_votes[model] = decayed_votes.get(model, 0) + votes
            agreement_score, confidence = compute_agreement(decayed_votes)
            updated = RoutingKnowledgeRecord(
                model_votes=decayed_votes,
                agreement_score=agreement_score,
                confidence_level=confidence,
                last_updated=datetime.utcnow(),
                decay_factor=existing.decay_factor,
            )
            self._store[poll.intent] = updated
            return updated


def compute_agreement(model_votes: Dict[str, int]) -> tuple[float, ConfidenceBand]:
    if not model_votes:
        return 0.0, ConfidenceBand.LOW
    total_votes = sum(model_votes.values())
    max_votes = max(model_votes.values()) if total_votes > 0 else 0
    agreement = max_votes / total_votes if total_votes else 0.0
    if agreement >= 0.75:
        band = ConfidenceBand.STRONG
    elif agreement >= 0.5:
        band = ConfidenceBand.MODERATE
    else:
        band = ConfidenceBand.LOW
    return agreement, band

