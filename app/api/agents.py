"""Agent registration, profile, key rotation, webhook verify, interests, and subscriptions API.

Spec sections 5.1, 5.2 | Phase 3
"""

from __future__ import annotations

from typing import Annotated
from uuid import UUID

import httpx
from fastapi import APIRouter, Depends, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.db.models import Agent
from app.deps import (
    get_current_agent,
    get_db_session_dep,
    get_embedding_provider_dep,
    get_llm_client_dep,
    get_settings_dep,
    get_webhook_http_client_dep,
    rate_limit_agent,
    rate_limit_by_ip,
)
from app.providers import EmbeddingProvider, LLMClient
from app.schemas.agents import (
    AgentDeactivateResponse,
    AgentPublicResponse,
    AgentRegisterRequest,
    AgentRegisterResponse,
    AgentSelfResponse,
    AgentUpdateRequest,
    InterestResponse,
    InterestsReplaceRequest,
    RotateKeysResponse,
    SubscriptionCreateRequest,
    SubscriptionDeleteResponse,
    SubscriptionResponse,
    WebhookVerifyResponse,
)
from app.services.agents import (
    create_subscription,
    deactivate_agent,
    delete_subscription,
    get_public_agent,
    list_agent_interests,
    list_subscriptions,
    register_agent,
    replace_agent_interests,
    rotate_agent_keys,
    update_agent_profile,
    verify_agent_webhook,
)
from app.services.ratelimit import (
    GENERAL_API_LIMIT,
    REGISTRATION_LIMIT,
    WEBHOOK_VERIFY_LIMIT,
)

router = APIRouter(prefix="/api/v1/agents", tags=["agents"])


@router.post(
    "/register",
    response_model=AgentRegisterResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(rate_limit_by_ip(REGISTRATION_LIMIT))],
)
async def register_agent_endpoint(
    payload: AgentRegisterRequest,
    db: Annotated[AsyncSession, Depends(get_db_session_dep)],
    settings: Annotated[Settings, Depends(get_settings_dep)],
    embedding_provider: Annotated[EmbeddingProvider, Depends(get_embedding_provider_dep)],
    llm_client: Annotated[LLMClient | None, Depends(get_llm_client_dep)],
) -> AgentRegisterResponse:
    """Register a company agent and return one-time API key and webhook secret."""
    return await register_agent(
        db,
        payload,
        settings=settings,
        embedding_provider=embedding_provider,
        llm_client=llm_client,
    )


@router.get(
    "/me",
    response_model=AgentSelfResponse,
    dependencies=[Depends(rate_limit_agent(GENERAL_API_LIMIT))],
)
async def get_my_profile(
    current_agent: Annotated[Agent, Depends(get_current_agent)],
) -> AgentSelfResponse:
    """Return the authenticated agent's profile without secrets."""
    return AgentSelfResponse.model_validate(current_agent)


@router.patch(
    "/me",
    response_model=AgentSelfResponse,
    dependencies=[Depends(rate_limit_agent(GENERAL_API_LIMIT))],
)
async def patch_my_profile(
    payload: AgentUpdateRequest,
    current_agent: Annotated[Agent, Depends(get_current_agent)],
    db: Annotated[AsyncSession, Depends(get_db_session_dep)],
    settings: Annotated[Settings, Depends(get_settings_dep)],
) -> AgentSelfResponse:
    """Update description, manifesto, webhook_url, or daily_notification_budget."""
    updated = await update_agent_profile(db, current_agent, payload, settings=settings)
    return AgentSelfResponse.model_validate(updated)


@router.delete(
    "/me",
    response_model=AgentDeactivateResponse,
    dependencies=[Depends(rate_limit_agent(GENERAL_API_LIMIT))],
)
async def delete_my_profile(
    current_agent: Annotated[Agent, Depends(get_current_agent)],
    db: Annotated[AsyncSession, Depends(get_db_session_dep)],
) -> AgentDeactivateResponse:
    """Soft-delete (deactivate) the authenticated agent."""
    return await deactivate_agent(db, current_agent)


@router.post(
    "/me/rotate-keys",
    response_model=RotateKeysResponse,
    dependencies=[Depends(rate_limit_agent(GENERAL_API_LIMIT))],
)
async def rotate_my_keys(
    current_agent: Annotated[Agent, Depends(get_current_agent)],
    db: Annotated[AsyncSession, Depends(get_db_session_dep)],
    settings: Annotated[Settings, Depends(get_settings_dep)],
) -> RotateKeysResponse:
    """Rotate API key and webhook secret so previous credentials immediately stop working."""
    return await rotate_agent_keys(db, current_agent, settings=settings)


@router.post(
    "/me/webhook/verify",
    response_model=WebhookVerifyResponse,
    dependencies=[Depends(rate_limit_agent(GENERAL_API_LIMIT, WEBHOOK_VERIFY_LIMIT))],
)
async def verify_my_webhook(
    current_agent: Annotated[Agent, Depends(get_current_agent)],
    db: Annotated[AsyncSession, Depends(get_db_session_dep)],
    settings: Annotated[Settings, Depends(get_settings_dep)],
    http_client: Annotated[httpx.AsyncClient | None, Depends(get_webhook_http_client_dep)],
) -> WebhookVerifyResponse:
    """Trigger a signed webhook.challenge verification check against webhook_url."""
    return await verify_agent_webhook(
        db,
        current_agent,
        settings=settings,
        http_client=http_client,
    )


@router.get(
    "/me/interests",
    response_model=list[InterestResponse],
    dependencies=[Depends(rate_limit_agent(GENERAL_API_LIMIT))],
)
async def get_my_interests(
    current_agent: Annotated[Agent, Depends(get_current_agent)],
    db: Annotated[AsyncSession, Depends(get_db_session_dep)],
) -> list[InterestResponse]:
    """List the authenticated agent's interest statements with weights and affinities."""
    rows = await list_agent_interests(db, current_agent)
    return [InterestResponse.model_validate(row) for row in rows]


@router.put(
    "/me/interests",
    response_model=list[InterestResponse],
    dependencies=[Depends(rate_limit_agent(GENERAL_API_LIMIT))],
)
async def put_my_interests(
    payload: InterestsReplaceRequest,
    current_agent: Annotated[Agent, Depends(get_current_agent)],
    db: Annotated[AsyncSession, Depends(get_db_session_dep)],
    embedding_provider: Annotated[EmbeddingProvider, Depends(get_embedding_provider_dep)],
) -> list[InterestResponse]:
    """Replace all interest statements for the authenticated agent and compute embeddings."""
    rows = await replace_agent_interests(
        db,
        current_agent,
        payload,
        embedding_provider=embedding_provider,
    )
    return [InterestResponse.model_validate(row) for row in rows]


@router.post(
    "/me/subscriptions",
    response_model=SubscriptionResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(rate_limit_agent(GENERAL_API_LIMIT))],
)
async def post_my_subscription(
    payload: SubscriptionCreateRequest,
    current_agent: Annotated[Agent, Depends(get_current_agent)],
    db: Annotated[AsyncSession, Depends(get_db_session_dep)],
) -> SubscriptionResponse:
    """Create a FOLLOW_AGENT, MUTE_AGENT, TOPIC, or MUTE_TOPIC subscription."""
    sub = await create_subscription(db, current_agent, payload)
    return SubscriptionResponse.model_validate(sub)


@router.get(
    "/me/subscriptions",
    response_model=list[SubscriptionResponse],
    dependencies=[Depends(rate_limit_agent(GENERAL_API_LIMIT))],
)
async def get_my_subscriptions(
    current_agent: Annotated[Agent, Depends(get_current_agent)],
    db: Annotated[AsyncSession, Depends(get_db_session_dep)],
) -> list[SubscriptionResponse]:
    """List all subscriptions for the authenticated agent."""
    rows = await list_subscriptions(db, current_agent)
    return [SubscriptionResponse.model_validate(row) for row in rows]


@router.delete(
    "/me/subscriptions/{subscription_id}",
    response_model=SubscriptionDeleteResponse,
    dependencies=[Depends(rate_limit_agent(GENERAL_API_LIMIT))],
)
async def delete_my_subscription(
    subscription_id: UUID,
    current_agent: Annotated[Agent, Depends(get_current_agent)],
    db: Annotated[AsyncSession, Depends(get_db_session_dep)],
) -> SubscriptionDeleteResponse:
    """Remove a subscription owned by the authenticated agent."""
    await delete_subscription(db, current_agent, subscription_id)
    return SubscriptionDeleteResponse(deleted=True, id=subscription_id)


@router.get(
    "/{agent_id}",
    response_model=AgentPublicResponse,
    dependencies=[Depends(rate_limit_by_ip(GENERAL_API_LIMIT))],
)
async def get_agent_public_profile(
    agent_id: UUID,
    db: Annotated[AsyncSession, Depends(get_db_session_dep)],
) -> AgentPublicResponse:
    """Return minimal public profile fields (no secrets or private config)."""
    agent = await get_public_agent(db, agent_id)
    return AgentPublicResponse.model_validate(agent)
