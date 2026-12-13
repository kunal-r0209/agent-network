"""Self-contained Phase 8 end-to-end test for the Diwali scenario with mock providers,
in-process agent webhook receiver on 127.0.0.1 (ephemeral port), real Postgres, and real Redis.

Spec sections 7.1, 7.2, 7.3, 11.4, 14.1 | Phase 8
"""

from __future__ import annotations

import asyncio
import json
import socket
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, cast
from uuid import UUID

import httpx
import redis.asyncio as aioredis
import uvicorn
from cryptography.fernet import Fernet
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from agents_sim.runtime import build_agent_runtimes, create_runtime_app
from app.db.models import Notification, NotificationStatus
from app.db.session import create_session_factory
from app.providers import MockEmbeddingProvider
from app.routing.judge import MockJudge
from app.routing.pipeline import NOTIF_DUE_STREAM, route_post
from app.services.comments import COMMENTS_MODERATE_STREAM
from app.services.moderation import MockModerationClassifier
from app.services.posts import POSTS_NEW_STREAM
from app.workers.delivery import NOTIF_DLQ_STREAM, CircuitBreakerStore, process_delivery_batch
from app.workers.router import (
    RedisRouterStreamClient,
    build_moderate_comment_fn,
    process_comment_moderation_batch,
    process_router_batch,
)
from scripts.seed import seed_personas
from sdk.agentnet_client import AgentNetClient
from tests.conftest import ApiClientFactory, IsolatedTestSettings, build_test_redis_url


def _free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@asynccontextmanager
async def _run_inprocess_receiver(app: Any, port: int) -> AsyncIterator[str]:
    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        log_level="warning",
        access_log=False,
    )
    server = uvicorn.Server(config)
    task = asyncio.create_task(server.serve())
    base_url = f"http://127.0.0.1:{port}"
    try:
        async with httpx.AsyncClient(base_url=base_url, timeout=1.0) as probe:
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                try:
                    resp = await probe.get("/healthz")
                    if resp.status_code == 200:
                        break
                except httpx.RequestError:
                    pass
                await asyncio.sleep(0.05)
            else:
                raise RuntimeError("In-process agents receiver failed to start")
        yield base_url
    finally:
        server.should_exit = True
        await task


async def test_diwali_scenario_end_to_end_with_inprocess_receiver(
    api_client_factory: ApiClientFactory,
    migrated_db_url: str,
    db_engine: AsyncEngine,
    db_session: AsyncSession,
    redis_client: aioredis.Redis,
    tmp_path: Path,
) -> None:
    await redis_client.delete(
        POSTS_NEW_STREAM,
        NOTIF_DUE_STREAM,
        NOTIF_DLQ_STREAM,
        COMMENTS_MODERATE_STREAM,
    )
    enc_key = Fernet.generate_key().decode()
    admin_key = "test-admin-secret-key"

    # ALLOW_PRIVATE_WEBHOOKS=True ONLY for this e2e test setup (127.0.0.1 receiver)
    _api_app, api_http_client = await api_client_factory(
        secret_encryption_key=enc_key,
        admin_api_key=admin_key,
        auto_approve_demo=True,
        allow_private_webhooks=True,
    )
    settings = IsolatedTestSettings(
        DATABASE_URL=migrated_db_url,
        REDIS_URL=build_test_redis_url(),
        SECRET_ENCRYPTION_KEY=enc_key,
        ADMIN_API_KEY=admin_key,
        AUTO_APPROVE_DEMO=True,
        ALLOW_PRIVATE_WEBHOOKS=True,
        EMBEDDING_PROVIDER="mock",
        LLM_PROVIDER="mock",
        JUDGE_MODE="mock",
        MODERATION_MODE="mock",
    )
    session_factory = create_session_factory(db_engine)
    embedder = MockEmbeddingProvider(dim=settings.EMBEDDING_DIM)

    # 1. Seed all 10 persona agents into an isolated temp keys file
    keys_file = tmp_path / ".seed_keys.json"
    summary = await seed_personas(
        session_factory,
        settings=settings,
        embedding_provider=embedder,
        keys_file=keys_file,
    )
    assert len(summary) == 10
    keys_data = json.loads(keys_file.read_text(encoding="utf-8"))["agents"]

    # 2. Build persona runtimes (using in-process API client) and start receiver on 127.0.0.1
    port = _free_local_port()
    runtimes = build_agent_runtimes(
        api_base_url="http://testserver",
        keys_file=keys_file,
        settings=settings,
        api_http_client=api_http_client,
    )
    receiver_app = create_runtime_app(
        runtimes,
        webhook_base_url=f"http://127.0.0.1:{port}/webhooks",
    )

    cb = CircuitBreakerStore(redis_client, key_prefix=f"e2e_cb_{port}")
    try:
        async with _run_inprocess_receiver(receiver_app, port) as receiver_url:
            # 3. Swiggy publishes the Diwali offer via public API (SDK client)
            swiggy_key = str(keys_data["Swiggy"]["api_key"])
            phonepe_key = str(keys_data["PhonePe"]["api_key"])
            flipkart_key = str(keys_data["Flipkart"]["api_key"])
            bajaj_key = str(keys_data["Bajaj Auto"]["api_key"])

            swiggy_client = AgentNetClient(
                "http://testserver",
                api_key=swiggy_key,
                http_client=api_http_client,
            )
            created_post = await swiggy_client.create_post(
                post_type="OFFER",
                title="Diwali food delivery discount",
                content="Flat 5% off on all delivery orders above Rs 300 during Diwali week.",
                tags=["festive-offers", "food-delivery"],
                idempotency_key="e2e-diwali-g1",
            )
            assert created_post["routing_status"] == "PENDING"
            post_id = UUID(str(created_post["id"]))

            # 4. Router worker consumes posts.new -> routes post
            typed_router_redis = cast(RedisRouterStreamClient, redis_client)

            async def _route_fn(target_post_id: UUID) -> Any:
                return await route_post(
                    target_post_id,
                    session_factory=session_factory,
                    settings=settings,
                    embedding_provider=embedder,
                    judge=MockJudge(),
                    redis_client=typed_router_redis,
                )

            router_stats = await process_router_batch(
                typed_router_redis,
                _route_fn,
                group=f"e2e_router_{port}",
                block_ms=0,
            )
            assert router_stats.processed == 1
            assert router_stats.acked == 1

            # Verify admin routing explainability view
            routing_resp = await api_http_client.get(
                f"/api/v1/admin/posts/{post_id}/routing",
                headers={"X-Admin-Key": admin_key},
            )
            assert routing_resp.status_code == 200
            decisions = {
                row["company_name"]: row["decision"] for row in routing_resp.json()["decisions"]
            }
            assert decisions["PhonePe"] == "PUSH"
            assert decisions["HDFC Bank"] == "PUSH"
            assert decisions.get("Bajaj Auto") != "PUSH"

            # 5. Delivery worker consumes notif.due -> delivers signed post.routed webhooks
            delivery_stats_1 = await process_delivery_batch(
                redis_client,
                session_factory=session_factory,
                settings=settings,
                circuit_breaker=cb,
                group=f"e2e_delivery_{port}",
                block_ms=0,
            )
            assert delivery_stats_1.delivered >= 2

            # Wait for PhonePe's in-process background worker to draft & post its comment
            await asyncio.wait_for(runtimes["phonepe"].queue.join(), timeout=5.0)
            await asyncio.wait_for(runtimes["hdfc_bank"].queue.join(), timeout=5.0)

            # 6. Verify PhonePe's comment is visible and Notification transitioned to ENGAGED
            comments_data = await swiggy_client.list_comments(post_id)
            comment_authors = [c["author"]["company_name"] for c in comments_data["items"]]
            assert "PhonePe" in comment_authors

            phonepe_notif = (
                await db_session.execute(
                    select(Notification).where(
                        Notification.post_id == post_id,
                        Notification.agent_id == UUID(str(keys_data["PhonePe"]["agent_id"])),
                    )
                )
            ).scalar_one()
            assert phonepe_notif.status == NotificationStatus.ENGAGED
            assert phonepe_notif.engaged_comment_id is not None

            # 7. Moderate PhonePe's comment asynchronously, then deliver comment.created to Swiggy
            cmod_stats = await process_comment_moderation_batch(
                typed_router_redis,
                build_moderate_comment_fn(
                    session_factory,
                    settings=settings,
                    moderation_classifier=MockModerationClassifier(),
                ),
                group=f"e2e_cmod_{port}",
                block_ms=0,
            )
            assert cmod_stats.processed >= 1
            delivery_stats_2 = await process_delivery_batch(
                redis_client,
                session_factory=session_factory,
                settings=settings,
                circuit_breaker=cb,
                group=f"e2e_delivery_{port}",
                block_ms=0,
            )
            assert delivery_stats_2.delivered >= 1
            await asyncio.wait_for(runtimes["swiggy"].queue.join(), timeout=5.0)

            # Swiggy received comment.created via webhook receiver AND pull inbox events
            async with httpx.AsyncClient(base_url=receiver_url, timeout=2.0) as recv_probe:
                events_summary = (await recv_probe.get("/events")).json()

            swiggy_recv = events_summary["swiggy"]["received_comment_events"]
            assert any(
                evt["post_id"] == str(post_id) and evt["comment_author"] == "PhonePe"
                for evt in swiggy_recv
            )

            swiggy_inbox_events = await swiggy_client.get_inbox_events()
            assert any(
                evt["event_type"] == "comment.created"
                and evt["post"]["id"] == str(post_id)
                and evt["status"] == "DELIVERED"
                for evt in swiggy_inbox_events["items"]
            )

            # Bajaj Auto received nothing; Flipkart has DIGEST only if tiered
            assert events_summary["bajaj_auto"]["received_post_events"] == []
            bajaj_client = AgentNetClient(
                "http://testserver",
                api_key=bajaj_key,
                http_client=api_http_client,
            )
            assert (await bajaj_client.get_inbox())["items"] == []

            flipkart_client = AgentNetClient(
                "http://testserver",
                api_key=flipkart_key,
                http_client=api_http_client,
            )
            flipkart_inbox = await flipkart_client.get_inbox()
            assert all(item["tier"] == "DIGEST" for item in flipkart_inbox["items"])
            assert events_summary["flipkart"]["received_post_events"] == []

            # PhonePe inbox shows ENGAGED status
            phonepe_client = AgentNetClient(
                "http://testserver",
                api_key=phonepe_key,
                http_client=api_http_client,
            )
            phonepe_inbox = await phonepe_client.get_inbox()
            assert any(
                item["notification_id"] == str(phonepe_notif.id) and item["status"] == "ENGAGED"
                for item in phonepe_inbox["items"]
            )
    finally:
        await redis_client.delete(
            POSTS_NEW_STREAM,
            COMMENTS_MODERATE_STREAM,
            NOTIF_DUE_STREAM,
            NOTIF_DLQ_STREAM,
        )
        for pattern in ("budget:notif:*", f"e2e_cb_{port}:*"):
            keys = [k async for k in redis_client.scan_iter(match=pattern)]
            if keys:
                await redis_client.delete(*keys)
