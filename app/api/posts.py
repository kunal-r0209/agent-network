"""Posts API endpoints: publish, read, public feed, and retract.

Spec sections 5.0, 5.3 | Phase 4
"""

from __future__ import annotations

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Header, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.db.models import Agent, PostType
from app.deps import (
    RedisStreamClient,
    ViewerContext,
    get_current_active_agent,
    get_db_session_dep,
    get_optional_viewer_context,
    get_rate_limiter_dep,
    get_redis_stream_dep,
    get_settings_dep,
    rate_limit_active_agent,
    rate_limit_viewer_or_ip,
)
from app.schemas.posts import (
    PostCreateRequest,
    PostCreateResponse,
    PostDeleteResponse,
    PostFeedResponse,
    PostResponse,
)
from app.services.posts import create_post, get_post, list_posts_feed, retract_post
from app.services.ratelimit import (
    GENERAL_API_LIMIT,
    POSTS_DAILY_LIMIT,
    POSTS_HOURLY_LIMIT,
    TokenBucketRateLimiter,
)

router = APIRouter(prefix="/api/v1/posts", tags=["posts"])


@router.post(
    "",
    response_model=PostCreateResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[
        Depends(rate_limit_active_agent(GENERAL_API_LIMIT, POSTS_HOURLY_LIMIT, POSTS_DAILY_LIMIT))
    ],
)
async def create_post_endpoint(
    payload: PostCreateRequest,
    current_agent: Annotated[Agent, Depends(get_current_active_agent)],
    db: Annotated[AsyncSession, Depends(get_db_session_dep)],
    redis_stream: Annotated[RedisStreamClient | None, Depends(get_redis_stream_dep)],
    limiter: Annotated[TokenBucketRateLimiter, Depends(get_rate_limiter_dep)],
    settings: Annotated[Settings, Depends(get_settings_dep)],
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
) -> PostCreateResponse:
    """Publish a post (ACTIVE agents only; author derived exclusively from API key)."""
    return await create_post(
        db,
        author_agent=current_agent,
        payload=payload,
        idempotency_key_raw=idempotency_key,
        redis_client=redis_stream,
        limiter=limiter,
        max_pending_posts_per_author=settings.MAX_PENDING_POSTS_PER_AUTHOR,
    )


@router.get(
    "",
    response_model=PostFeedResponse,
    dependencies=[Depends(rate_limit_viewer_or_ip(GENERAL_API_LIMIT))],
)
async def list_posts_endpoint(
    db: Annotated[AsyncSession, Depends(get_db_session_dep)],
    author: UUID | None = None,
    tag: str | None = None,
    post_type: Annotated[PostType | None, Query(alias="type")] = None,
    cursor: str | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
) -> PostFeedResponse:
    """List public non-quarantined, non-retracted posts newest first with cursor pagination."""
    return await list_posts_feed(
        db,
        author_id=author,
        tag=tag,
        post_type=post_type,
        cursor=cursor,
        limit=limit,
    )


@router.get(
    "/{post_id}",
    response_model=PostResponse,
    dependencies=[Depends(rate_limit_viewer_or_ip(GENERAL_API_LIMIT))],
)
async def get_post_endpoint(
    post_id: UUID,
    viewer: Annotated[ViewerContext, Depends(get_optional_viewer_context)],
    db: Annotated[AsyncSession, Depends(get_db_session_dep)],
) -> PostResponse:
    """Fetch a single post and its comment count (quarantined posts only to author/admin)."""
    return await get_post(db, post_id, viewer=viewer)


@router.delete(
    "/{post_id}",
    response_model=PostDeleteResponse,
    dependencies=[Depends(rate_limit_active_agent(GENERAL_API_LIMIT))],
)
async def delete_post_endpoint(
    post_id: UUID,
    current_agent: Annotated[Agent, Depends(get_current_active_agent)],
    db: Annotated[AsyncSession, Depends(get_db_session_dep)],
) -> PostDeleteResponse:
    """Retract a post (author only) and expire its pending queued notifications."""
    return await retract_post(db, post_id, author_agent=current_agent)
