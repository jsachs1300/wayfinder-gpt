from __future__ import annotations

import asyncio
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import JSONResponse

from app.auth import InMemoryTokenStore, bootstrap_example_token
from app.intent import IntentClassifier
from app.knowledge import InMemoryRoutingKnowledgeStore
from app.models import RoutingRequest, RoutingResponse
from app.opinion_polling import OpinionPollingService
from app.policy import PolicyEnforcer, PolicyViolationError
from app.routing import DEFAULT_GENERALIST_MODEL, RoutingEngine

app = FastAPI(title="Wayfinder Routing Service", version="0.1.0")

# Singletons for demo purposes
TOKEN_STORE = InMemoryTokenStore()
KNOWLEDGE_STORE = InMemoryRoutingKnowledgeStore()
POLICY_ENFORCER = PolicyEnforcer()
INTENT_CLASSIFIER = IntentClassifier()
OPINION_POLLING = OpinionPollingService(
    candidate_models=["gpt-4o-mini", "claude-3-5-sonnet", "mistral-large"]
)
ROUTING_ENGINE = RoutingEngine(
    knowledge_store=KNOWLEDGE_STORE,
    policy_enforcer=POLICY_ENFORCER,
    intent_classifier=INTENT_CLASSIFIER,
    opinion_polling=OPINION_POLLING,
)
bootstrap_example_token(TOKEN_STORE)


def authenticate(request: RoutingRequest) -> RoutingRequest:
    token = TOKEN_STORE.get_token(request.api_token)
    if not token:
        raise HTTPException(status_code=401, detail="Invalid API token")
    return request


@app.post("/route", response_model=RoutingResponse)
async def route_request(payload: RoutingRequest = Depends(authenticate)) -> RoutingResponse:
    token = TOKEN_STORE.get_token(payload.api_token)
    assert token  # validated in dependency
    try:
        response = await ROUTING_ENGINE.route(
            query=payload.query,
            token=token,
            user_config_models=payload.user_config_models,
        )
        return response
    except PolicyViolationError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/health")
def healthcheck() -> dict[str, str]:
    return {"status": "ok", "default_model": DEFAULT_GENERALIST_MODEL}


@app.on_event("shutdown")
async def shutdown_event() -> None:
    # Placeholder for persisting knowledge store or draining queues
    await asyncio.sleep(0)

