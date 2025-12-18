from __future__ import annotations

from typing import List, Optional, Tuple

from app.models import ApiToken, PolicyRule


class PolicyDecision:
    """Result of applying policy rules to an incoming request."""

    def __init__(
        self,
        forced_model: Optional[str] = None,
        allowed_models: Optional[List[str]] = None,
        reason: str = "policy_applied",
    ) -> None:
        self.forced_model = forced_model
        self.allowed_models = allowed_models
        self.reason = reason


class PolicyEnforcer:
    """Deterministic policy evaluation prior to routing optimization."""

    def apply(
        self, intent: str, token: ApiToken, user_config_models: Optional[List[str]]
    ) -> PolicyDecision:
        eligible = self._initial_allowed_models(token, user_config_models)

        forced_model, restricted_allowed = self._apply_intent_rules(intent, token)

        if restricted_allowed is not None:
            eligible = self._intersect(eligible, restricted_allowed)

        if forced_model:
            return PolicyDecision(
                forced_model=forced_model,
                allowed_models=eligible,
                reason=f"forced_model_for_intent:{intent}",
            )

        if token.denied_models:
            eligible = [m for m in eligible if m not in set(token.denied_models)]

        if not eligible:
            raise PolicyViolationError("No models remain after policy enforcement")

        return PolicyDecision(forced_model=None, allowed_models=eligible)

    def _apply_intent_rules(
        self, intent: str, token: ApiToken
    ) -> Tuple[Optional[str], Optional[List[str]]]:
        forced_model = None
        restricted: Optional[List[str]] = None
        for rule in token.policy_rules:
            if rule.intent != intent:
                continue
            if rule.force_model:
                forced_model = rule.force_model
            if rule.restrict_allowed_models is not None:
                restricted = rule.restrict_allowed_models
        return forced_model, restricted

    def _initial_allowed_models(
        self, token: ApiToken, user_config_models: Optional[List[str]]
    ) -> List[str]:
        if user_config_models:
            eligible = [m for m in user_config_models if m not in token.denied_models]
        elif token.allowed_models:
            eligible = list(token.allowed_models)
        else:
            # No explicit allowlist or user preference means we defer restriction
            # to later policy steps and knowledge store data.
            eligible = [
                m for m in user_config_models or [] if m not in token.denied_models
            ] or list(token.allowed_models or []) or []

        if token.allowed_models and eligible:
            eligible = self._intersect(eligible, token.allowed_models)

        # If everything is unrestricted, return a sentinel list containing a
        # generic placeholder to avoid accidental empty sets.
        return eligible or ["*"]

    def _intersect(self, first: List[str], second: List[str]) -> List[str]:
        return [m for m in first if m in set(second)]


class PolicyViolationError(Exception):
    """Raised when policies produce an empty candidate set."""

