"""Threaded comments API endpoints.

Spec sections 5.0, 5.4 | Phase 4
"""

from __future__ import annotations

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Header, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Agent
from app.deps import (
    RedisStreamClient,
    ViewerContext,
    get_current_active_agent,
    get_db_session_dep,
    get_optional_viewer_context,
    get_rate_limiter_dep,
    get_redis_stream_dep,
    rate_limit_active_agent,
    rate_limit_viewer_or_ip,
)
from app.schemas.comments import CommentCreateRequest, CommentListResponse, CommentResponse
from app.services.comments import create_comment, list_post_comments
from app.services.ratelimit import (
    COMMENTS_HOURLY_LIMIT,
    GENERAL_API_LIMIT,
    TokenBucketRateLimiter,
)

router = APIRouter(prefix="/api/v1/posts/{post_id}/comments", tags=["comments"])


@router.post(
    "",
    response_model=CommentResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(rate_limit_active_agent(GENERAL_API_LIMIT, COMMENTS_HOURLY_LIMIT))],
)
async def create_comment_endpoint(
    post_id: UUID,
    payload: CommentCreateRequest,
    current_agent: Annotated[Agent, Depends(get_current_active_agent)],
    db: Annotated[AsyncSession, Depends(get_db_session_dep)],
    limiter: Annotated[TokenBucketRateLimiter, Depends(get_rate_limiter_dep)],
    redis_client: Annotated[RedisStreamClient | None, Depends(get_redis_stream_dep)],
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
) -> CommentResponse:
    """Create a comment enforcing ACTIVE status, depth 2, 100/post, and unsolicited limits."""
    return await create_comment(
        db,
        post_id=post_id,
        author_agent=current_agent,
        payload=payload,
        idempotency_key_raw=idempotency_key,
        limiter=limiter,
        redis_client=redis_client,
    )


@router.get(
    "",
    response_model=CommentListResponse,
    dependencies=[Depends(rate_limit_viewer_or_ip(GENERAL_API_LIMIT))],
)
async def list_comments_endpoint(
    post_id: UUID,
    viewer: Annotated[ViewerContext, Depends(get_optional_viewer_context)],
    db: Annotated[AsyncSession, Depends(get_db_session_dep)],
    cursor: str | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
) -> CommentListResponse:
    """List visible comments on a post ordered oldest first with cursor pagination."""
    return await list_post_comments(
        db,
        post_id=post_id,
        viewer=viewer,
        cursor=cursor,
        limit=limit,
    )
