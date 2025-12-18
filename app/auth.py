from __future__ import annotations

from threading import RLock
from typing import Dict, Optional

from app.models import ApiToken


class InMemoryTokenStore:
    """Thread-safe token store with hot-reload semantics.

    In production this could be backed by a database or secret manager. For now
    the mutable in-memory store allows policies to be updated without a service
    restart.
    """

    def __init__(self) -> None:
        self._tokens: Dict[str, ApiToken] = {}
        self._lock = RLock()

    def upsert_token(self, token: ApiToken) -> None:
        with self._lock:
            self._tokens[token.token] = token

    def get_token(self, token_value: str) -> Optional[ApiToken]:
        with self._lock:
            return self._tokens.get(token_value)

    def delete_token(self, token_value: str) -> None:
        with self._lock:
            self._tokens.pop(token_value, None)


# Initialize store with an example token for demo purposes.
def bootstrap_example_token(store: InMemoryTokenStore) -> None:
    example = ApiToken(
        token="demo-token",
        trusted_anchor_model="gpt-4o-mini",
        allowed_models=["gpt-4o-mini", "claude-3-5-sonnet", "mistral-large"],
        denied_models=["gpt-3.5-turbo"],
        confidence_threshold=0.65,
    )
    store.upsert_token(example)

