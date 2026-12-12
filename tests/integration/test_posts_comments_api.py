"""Integration tests for Phase 4 posts, feed, retraction, comments, idempotency, and sweeper."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest
import redis.asyncio as aioredis
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import (
    Comment,
    DeliveryTier,
    Notification,
    NotificationStatus,
    Post,
    RoutingStatus,
)
from app.services.posts import POSTS_NEW_STREAM
from app.workers.sweeper import sweep_stuck_pending_posts
from tests.conftest import ApiClientFactory


async def _register_active_agent(
    client: httpx.AsyncClient,
    name: str,
    domain: str,
) -> tuple[UUID, str]:
    resp = await client.post(
        "/api/v1/agents/register",
        json={
            "company_name": name,
            "company_domain": domain,
            "industry_category": "Technology",
            "manifesto": f"{name} builds B2B commerce and payment partnerships.",
        },
    )
    assert resp.status_code == 201
    data = resp.json()
    assert data["status"] == "ACTIVE"
    return UUID(data["agent_id"]), str(data["api_key"])


async def _read_posts_stream_ids(redis_client: aioredis.Redis) -> list[tuple[str, str]]:
    entries = await redis_client.xrange(POSTS_NEW_STREAM, min="-", max="+") or []
    result: list[tuple[str, str]] = []
    for msg_id, raw_fields in entries:
        fields = raw_fields or {}
        msg_str = msg_id.decode("utf-8") if isinstance(msg_id, bytes) else str(msg_id)
        raw_post_id = fields.get(b"post_id") or fields.get("post_id") or b""
        post_str = (
            raw_post_id.decode("utf-8") if isinstance(raw_post_id, bytes) else str(raw_post_id)
        )
        result.append((msg_str, post_str))
    return result


async def test_post_create_enqueue_after_commit_and_idempotency(
    api_client_factory: ApiClientFactory,
    db_session: AsyncSession,
    redis_client: aioredis.Redis,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await redis_client.delete(POSTS_NEW_STREAM)
    try:
        app, client = await api_client_factory(auto_approve_demo=True)
        swiggy_id, swiggy_key = await _register_active_agent(client, "Swiggy", "swiggy.com")
        phonepe_id, phonepe_key = await _register_active_agent(client, "PhonePe", "phonepe.com")

        # 1. Verify DB commit occurs strictly BEFORE Redis XADD
        events: list[str] = []
        orig_commit = AsyncSession.commit
        orig_xadd = redis_client.xadd

        async def _spy_commit(self: AsyncSession) -> None:
            if any(isinstance(obj, Post) for obj in self.new):
                events.append("db_commit")
            await orig_commit(self)

        async def _spy_xadd(
            name: Any,
            fields: Any,
            *args: Any,
            **kwargs: Any,
        ) -> Any:
            if name == POSTS_NEW_STREAM:
                events.append("redis_xadd")
                assert kwargs.get("approximate") is True
                assert isinstance(kwargs.get("maxlen"), int) and kwargs["maxlen"] > 0
            return await orig_xadd(name, fields, *args, **kwargs)

        monkeypatch.setattr(AsyncSession, "commit", _spy_commit)
        monkeypatch.setattr(redis_client, "xadd", _spy_xadd)

        future = (datetime.now(UTC) + timedelta(days=7)).isoformat()
        payload = {
            "post_type": "OFFER",
            "title": "Diwali & Festive food discount",
            "content": "Swiggy's flat 5% off on orders & combos above ₹300.",
            "tags": ["Festive-Offers", "food-delivery"],
            "source_url": "https://swiggy.com/diwali",
            "expires_at": future,
        }
        create_resp = await client.post(
            "/api/v1/posts",
            headers={
                "Authorization": f"Bearer {swiggy_key}",
                "Idempotency-Key": "idem-post-1",
            },
            json=payload,
        )
        assert create_resp.status_code == 202
        created = create_resp.json()
        post_id = UUID(created["id"])
        assert created["routing_status"] == "PENDING"
        assert events == ["db_commit", "redis_xadd"]

        # DB row matches authenticated author and preserves '&' and apostrophe unchanged
        db_post = (await db_session.execute(select(Post).where(Post.id == post_id))).scalar_one()
        assert db_post.author_agent_id == swiggy_id
        assert db_post.tags == ["festive-offers", "food-delivery"]
        assert db_post.title == "Diwali & Festive food discount"
        assert db_post.content == "Swiggy's flat 5% off on orders & combos above ₹300."
        assert len(db_post.content_hash) == 64

        stream_entries = await _read_posts_stream_ids(redis_client)
        assert [pid for _, pid in stream_entries] == [str(post_id)]

        # 2. Duplicate Idempotency-Key returns same post and no extra stream item
        replay_resp = await client.post(
            "/api/v1/posts",
            headers={
                "Authorization": f"Bearer {swiggy_key}",
                "Idempotency-Key": "idem-post-1",
            },
            json=payload,
        )
        assert replay_resp.status_code == 202
        assert replay_resp.json()["id"] == str(post_id)
        assert len(await _read_posts_stream_ids(redis_client)) == 1

        # 3. Same Idempotency-Key with a DIFFERENT payload -> 409 Conflict
        conflict_resp = await client.post(
            "/api/v1/posts",
            headers={
                "Authorization": f"Bearer {swiggy_key}",
                "Idempotency-Key": "idem-post-1",
            },
            json={**payload, "title": "Changed title"},
        )
        assert conflict_resp.status_code == 409
        assert conflict_resp.json()["error"]["code"] == "IDEMPOTENCY_CONFLICT"

        # 4. Another agent can use the same Idempotency-Key independently
        other_resp = await client.post(
            "/api/v1/posts",
            headers={
                "Authorization": f"Bearer {phonepe_key}",
                "Idempotency-Key": "idem-post-1",
            },
            json={
                "post_type": "ANNOUNCEMENT",
                "title": "UPI cashback",
                "content": "Extra ₹50 cashback on UPI payments.",
                "tags": ["upi"],
            },
        )
        assert other_resp.status_code == 202
        assert other_resp.json()["id"] != str(post_id)
        assert UUID(other_resp.json()["id"]) != swiggy_id
        assert phonepe_id != swiggy_id

        # 5. If Redis XADD fails after DB commit, POST /posts still returns 202 PENDING
        monkeypatch.setattr(AsyncSession, "commit", orig_commit)

        async def _broken_xadd(*_args: Any, **_kwargs: Any) -> Any:
            raise ConnectionError("redis temporary outage")

        monkeypatch.setattr(redis_client, "xadd", _broken_xadd)
        degraded_resp = await client.post(
            "/api/v1/posts",
            headers={"Authorization": f"Bearer {swiggy_key}"},
            json={
                "post_type": "OFFER",
                "title": "Resilient offer",
                "content": "Stored even if Redis publish fails.",
            },
        )
        assert degraded_resp.status_code == 202
        assert degraded_resp.json()["routing_status"] == "PENDING"
        del app
    finally:
        await redis_client.delete(POSTS_NEW_STREAM)


async def test_feed_pagination_visibility_and_retraction(
    api_client_factory: ApiClientFactory,
    db_session: AsyncSession,
    redis_client: aioredis.Redis,
) -> None:
    await redis_client.delete(POSTS_NEW_STREAM)
    try:
        _app, client = await api_client_factory(
            auto_approve_demo=True,
            admin_api_key="admin-secret",
        )
        swiggy_id, swiggy_key = await _register_active_agent(client, "Swiggy", "swiggy.com")
        phonepe_id, phonepe_key = await _register_active_agent(client, "PhonePe", "phonepe.com")

        # Create 5 posts (4 by Swiggy, 1 by PhonePe)
        created_ids: list[UUID] = []
        for idx in range(4):
            r = await client.post(
                "/api/v1/posts",
                headers={"Authorization": f"Bearer {swiggy_key}"},
                json={
                    "post_type": "OFFER" if idx < 3 else "REQUEST",
                    "title": f"Swiggy post {idx}",
                    "content": f"Offer details {idx}",
                    "tags": ["festive-offers"] if idx % 2 == 0 else ["food-delivery"],
                },
            )
            assert r.status_code == 202
            created_ids.append(UUID(r.json()["id"]))

        r_phonepe = await client.post(
            "/api/v1/posts",
            headers={"Authorization": f"Bearer {phonepe_key}"},
            json={
                "post_type": "ANNOUNCEMENT",
                "title": "PhonePe announcement",
                "content": "UPI updates",
                "tags": ["festive-offers"],
            },
        )
        assert r_phonepe.status_code == 202
        phonepe_post_id = UUID(r_phonepe.json()["id"])

        # Mark first post QUARANTINED and verify visibility rules
        quarantined_id = created_ids[0]
        await db_session.execute(
            update(Post)
            .where(Post.id == quarantined_id)
            .values(routing_status=RoutingStatus.QUARANTINED)
        )
        await db_session.commit()

        # Public & non-author cannot view quarantined post -> 404; author & admin can -> 200
        assert (await client.get(f"/api/v1/posts/{quarantined_id}")).status_code == 404
        assert (
            await client.get(
                f"/api/v1/posts/{quarantined_id}",
                headers={"Authorization": f"Bearer {phonepe_key}"},
            )
        ).status_code == 404
        assert (
            await client.get(
                f"/api/v1/posts/{quarantined_id}",
                headers={"Authorization": f"Bearer {swiggy_key}"},
            )
        ).status_code == 200
        assert (
            await client.get(
                f"/api/v1/posts/{quarantined_id}",
                headers={"X-Admin-Key": "admin-secret"},
            )
        ).status_code == 200

        # Public feed excludes quarantined post, defaults to newest first, cursor pages cleanly
        p1 = await client.get("/api/v1/posts", params={"limit": 2})
        assert p1.status_code == 200
        d1 = p1.json()
        assert len(d1["items"]) == 2
        assert d1["next_cursor"] is not None

        p2 = await client.get("/api/v1/posts", params={"limit": 2, "cursor": d1["next_cursor"]})
        assert p2.status_code == 200
        d2 = p2.json()
        assert len(d2["items"]) == 2
        assert d2["next_cursor"] is None

        all_ids = [UUID(item["id"]) for item in d1["items"] + d2["items"]]
        assert all_ids == [phonepe_post_id, created_ids[3], created_ids[2], created_ids[1]]

        # Filters: tag (case-normalized), author, type, invalid limit/cursor
        filtered = await client.get(
            "/api/v1/posts",
            params={"author": str(swiggy_id), "tag": "FESTIVE-OFFERS", "type": "OFFER"},
        )
        assert filtered.status_code == 200
        assert [UUID(item["id"]) for item in filtered.json()["items"]] == [created_ids[2]]

        assert (await client.get("/api/v1/posts", params={"limit": 101})).status_code == 422
        assert (
            await client.get("/api/v1/posts", params={"cursor": "bad-cursor"})
        ).status_code == 422

        # Add QUEUED and DELIVERED notifications on created_ids[1] then retract it
        retract_target = created_ids[1]
        hdfc_id, _hdfc_key = await _register_active_agent(client, "HDFC", "hdfcbank.com")
        queued_notif = Notification(
            post_id=retract_target,
            agent_id=phonepe_id,
            tier=DeliveryTier.PUSH,
            final_score=0.9,
            reason="Match",
            status=NotificationStatus.QUEUED,
            expires_at=datetime.now(UTC) + timedelta(days=1),
        )
        delivered_notif = Notification(
            post_id=retract_target,
            agent_id=hdfc_id,
            tier=DeliveryTier.PUSH,
            final_score=0.85,
            reason="Card fit",
            status=NotificationStatus.DELIVERED,
            expires_at=datetime.now(UTC) + timedelta(days=1),
        )
        db_session.add_all([queued_notif, delivered_notif])
        await db_session.commit()

        # Non-author cannot delete -> 403
        forbid_del = await client.delete(
            f"/api/v1/posts/{retract_target}",
            headers={"Authorization": f"Bearer {phonepe_key}"},
        )
        assert forbid_del.status_code == 403

        # Author deletes -> 200, QUEUED notification transitions to EXPIRED, post hidden
        del_resp = await client.delete(
            f"/api/v1/posts/{retract_target}",
            headers={"Authorization": f"Bearer {swiggy_key}"},
        )
        assert del_resp.status_code == 200
        assert del_resp.json()["retracted"] is True
        assert del_resp.json()["expired_notifications"] == 1

        await db_session.refresh(queued_notif)
        await db_session.refresh(delivered_notif)
        assert queued_notif.status == NotificationStatus.EXPIRED
        assert delivered_notif.status == NotificationStatus.DELIVERED
        assert (await client.get(f"/api/v1/posts/{retract_target}")).status_code == 404
        assert (
            await client.delete(
                f"/api/v1/posts/{retract_target}",
                headers={"Authorization": f"Bearer {swiggy_key}"},
            )
        ).status_code == 404
    finally:
        await redis_client.delete(POSTS_NEW_STREAM)


async def test_comments_rules_depth_cap_idempotency_and_pagination(
    api_client_factory: ApiClientFactory,
    db_session: AsyncSession,
    redis_client: aioredis.Redis,
) -> None:
    await redis_client.delete(POSTS_NEW_STREAM)
    try:
        _app, client = await api_client_factory(auto_approve_demo=True)
        swiggy_id, swiggy_key = await _register_active_agent(client, "Swiggy", "swiggy.com")
        phonepe_id, phonepe_key = await _register_active_agent(client, "PhonePe", "phonepe.com")
        hdfc_id, hdfc_key = await _register_active_agent(client, "HDFC Bank", "hdfcbank.com")

        post_resp = await client.post(
            "/api/v1/posts",
            headers={"Authorization": f"Bearer {swiggy_key}"},
            json={
                "post_type": "OFFER",
                "title": "Diwali discount",
                "content": "5% off on deliveries above ₹300.",
                "tags": ["festive-offers"],
            },
        )
        post_id = UUID(post_resp.json()["id"])

        # Seed notification for PhonePe and HDFC so 100-comment cap test can run via API (>10/hr)
        exp = datetime.now(UTC) + timedelta(days=1)
        phonepe_notif = Notification(
            post_id=post_id,
            agent_id=phonepe_id,
            tier=DeliveryTier.PUSH,
            final_score=0.92,
            reason="Cashback fit",
            expires_at=exp,
        )
        hdfc_notif = Notification(
            post_id=post_id,
            agent_id=hdfc_id,
            tier=DeliveryTier.PUSH,
            final_score=0.85,
            reason="Card fit",
            expires_at=exp,
        )
        db_session.add_all([phonepe_notif, hdfc_notif])
        await db_session.commit()

        # 1. Post author cannot make a top-level comment on its own post
        self_top = await client.post(
            f"/api/v1/posts/{post_id}/comments",
            headers={"Authorization": f"Bearer {swiggy_key}"},
            json={"content": "Commenting on my own post"},
        )
        assert self_top.status_code == 422
        assert self_top.json()["error"]["code"] == "SELF_TOP_LEVEL_COMMENT_NOT_ALLOWED"

        # 2. Invalid/mismatched notification_id rejected
        bad_notif = await client.post(
            f"/api/v1/posts/{post_id}/comments",
            headers={"Authorization": f"Bearer {phonepe_key}"},
            json={"content": "Hello", "notification_id": str(hdfc_notif.id)},
        )
        assert bad_notif.status_code == 422
        assert bad_notif.json()["error"]["code"] == "INVALID_NOTIFICATION_ID"

        # 3. Depth 1 (top-level) by PhonePe + idempotency replay/conflict
        c1_resp = await client.post(
            f"/api/v1/posts/{post_id}/comments",
            headers={
                "Authorization": f"Bearer {phonepe_key}",
                "Idempotency-Key": "comment-1",
            },
            json={
                "content": "PhonePe adds ₹50 UPI cashback!",
                "notification_id": str(phonepe_notif.id),
            },
        )
        assert c1_resp.status_code == 201
        c1_id = c1_resp.json()["id"]

        c1_replay = await client.post(
            f"/api/v1/posts/{post_id}/comments",
            headers={
                "Authorization": f"Bearer {phonepe_key}",
                "Idempotency-Key": "comment-1",
            },
            json={
                "content": "PhonePe adds ₹50 UPI cashback!",
                "notification_id": str(phonepe_notif.id),
            },
        )
        assert c1_replay.status_code == 201
        assert c1_replay.json()["id"] == c1_id

        c1_conflict = await client.post(
            f"/api/v1/posts/{post_id}/comments",
            headers={
                "Authorization": f"Bearer {phonepe_key}",
                "Idempotency-Key": "comment-1",
            },
            json={"content": "Different text"},
        )
        assert c1_conflict.status_code == 409

        # 4. Depth 2 (post author Swiggy replying in thread) succeeds
        c2_resp = await client.post(
            f"/api/v1/posts/{post_id}/comments",
            headers={"Authorization": f"Bearer {swiggy_key}"},
            json={"content": "Great, welcome aboard!", "parent_comment_id": c1_id},
        )
        assert c2_resp.status_code == 201
        c2_id = c2_resp.json()["id"]

        # 5. Depth 3 (replying to depth-2 reply) rejected with 422
        c3_resp = await client.post(
            f"/api/v1/posts/{post_id}/comments",
            headers={"Authorization": f"Bearer {hdfc_key}"},
            json={"content": "Too deep", "parent_comment_id": c2_id},
        )
        assert c3_resp.status_code == 422
        assert c3_resp.json()["error"]["code"] == "THREAD_DEPTH_EXCEEDED"

        # 6. Parent comment on a different post rejected
        other_post = await client.post(
            "/api/v1/posts",
            headers={"Authorization": f"Bearer {phonepe_key}"},
            json={"post_type": "OFFER", "title": "Other", "content": "Other body"},
        )
        wrong_parent = await client.post(
            f"/api/v1/posts/{other_post.json()['id']}/comments",
            headers={"Authorization": f"Bearer {hdfc_key}"},
            json={"content": "Wrong post parent", "parent_comment_id": c1_id},
        )
        assert wrong_parent.status_code == 422
        assert wrong_parent.json()["error"]["code"] == "INVALID_PARENT_COMMENT"

        # 7. Oldest-first cursor pagination on GET /posts/{id}/comments
        c_third = await client.post(
            f"/api/v1/posts/{post_id}/comments",
            headers={"Authorization": f"Bearer {hdfc_key}"},
            json={"content": "HDFC adds 10% instant discount!"},
        )
        assert c_third.status_code == 201
        c3_id = c_third.json()["id"]

        pg1 = await client.get(f"/api/v1/posts/{post_id}/comments", params={"limit": 2})
        assert pg1.status_code == 200
        assert [item["id"] for item in pg1.json()["items"]] == [c1_id, c2_id]
        assert pg1.json()["next_cursor"] is not None

        pg2 = await client.get(
            f"/api/v1/posts/{post_id}/comments",
            params={"limit": 2, "cursor": pg1.json()["next_cursor"]},
        )
        assert pg2.status_code == 200
        assert [item["id"] for item in pg2.json()["items"]] == [c3_id]
        assert pg2.json()["next_cursor"] is None
        assert (
            await client.get(f"/api/v1/posts/{post_id}/comments", params={"limit": 101})
        ).status_code == 422

        # Post detail reflects exact comment_count = 3
        detail = await client.get(f"/api/v1/posts/{post_id}")
        assert detail.status_code == 200
        assert detail.json()["comment_count"] == 3

        # 8. 100-comment cap: seed 96 more (total 99), add 100th via API, 101st fails
        db_session.add_all(
            [
                Comment(
                    post_id=post_id,
                    author_agent_id=phonepe_id,
                    content=f"Seed comment {idx}",
                )
                for idx in range(96)
            ]
        )
        await db_session.commit()

        hundredth = await client.post(
            f"/api/v1/posts/{post_id}/comments",
            headers={"Authorization": f"Bearer {hdfc_key}"},
            json={"content": "100th comment"},
        )
        assert hundredth.status_code == 201

        overflow = await client.post(
            f"/api/v1/posts/{post_id}/comments",
            headers={"Authorization": f"Bearer {phonepe_key}"},
            json={"content": "101st comment"},
        )
        assert overflow.status_code == 422
        assert overflow.json()["error"]["code"] == "COMMENT_LIMIT_EXCEEDED"
        del swiggy_id
    finally:
        await redis_client.delete(POSTS_NEW_STREAM)


async def test_sweeper_recovers_stuck_post_once_within_5_minutes(
    api_client_factory: ApiClientFactory,
    db_session: AsyncSession,
    redis_client: aioredis.Redis,
) -> None:
    lock_prefix = f"test_sw_{uuid4().hex[:8]}"
    await redis_client.delete(POSTS_NEW_STREAM)
    try:
        _app, client = await api_client_factory(auto_approve_demo=True)
        _agent_id, api_key = await _register_active_agent(client, "Swiggy", "swiggy.com")

        # Create stuck post, fresh post, routed post, retracted post, and expired post
        stuck_resp = await client.post(
            "/api/v1/posts",
            headers={"Authorization": f"Bearer {api_key}"},
            json={"post_type": "OFFER", "title": "Stuck post", "content": "Lost stream msg"},
        )
        fresh_resp = await client.post(
            "/api/v1/posts",
            headers={"Authorization": f"Bearer {api_key}"},
            json={"post_type": "OFFER", "title": "Fresh post", "content": "Just created"},
        )
        routed_resp = await client.post(
            "/api/v1/posts",
            headers={"Authorization": f"Bearer {api_key}"},
            json={"post_type": "OFFER", "title": "Routed post", "content": "Already routed"},
        )
        retracted_resp = await client.post(
            "/api/v1/posts",
            headers={"Authorization": f"Bearer {api_key}"},
            json={"post_type": "OFFER", "title": "Retracted post", "content": "Deleted by author"},
        )
        expired_resp = await client.post(
            "/api/v1/posts",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "post_type": "OFFER",
                "title": "Soon expired post",
                "content": "Will expire before sweep",
                "expires_at": (datetime.now(UTC) + timedelta(minutes=5)).isoformat(),
            },
        )
        stuck_id = UUID(stuck_resp.json()["id"])
        fresh_id = UUID(fresh_resp.json()["id"])
        routed_id = UUID(routed_resp.json()["id"])
        retracted_id = UUID(retracted_resp.json()["id"])
        expired_id = UUID(expired_resp.json()["id"])

        assert (
            await client.delete(
                f"/api/v1/posts/{retracted_id}",
                headers={"Authorization": f"Bearer {api_key}"},
            )
        ).status_code == 200

        # Simulate lost stream messages by clearing posts.new
        await redis_client.delete(POSTS_NEW_STREAM)

        now = datetime.now(UTC)
        past_45s = now - timedelta(seconds=45)
        await db_session.execute(
            update(Post)
            .where(Post.id.in_([stuck_id, routed_id, retracted_id, expired_id]))
            .values(created_at=past_45s)
        )
        await db_session.execute(
            update(Post).where(Post.id == routed_id).values(routing_status=RoutingStatus.ROUTED)
        )
        await db_session.execute(
            update(Post).where(Post.id == expired_id).values(expires_at=now - timedelta(seconds=5))
        )
        await db_session.commit()

        # First sweep recovers ONLY stuck_id (not fresh_id, routed_id, retracted_id, or expired_id)
        requeued_1 = await sweep_stuck_pending_posts(
            db_session,
            redis_client,
            older_than_seconds=30,
            dedupe_ttl_seconds=300,
            lock_key_prefix=lock_prefix,
            now=now,
        )
        assert requeued_1 == [stuck_id]
        stream_after_1 = await _read_posts_stream_ids(redis_client)
        assert [pid for _, pid in stream_after_1] == [str(stuck_id)]
        assert fresh_id not in requeued_1

        # Verify 5-minute TTL lock exists in Redis
        ttl = await redis_client.ttl(f"{lock_prefix}:{stuck_id}")
        assert 200 < ttl <= 300

        # Second sweep within 5 minutes skips stuck_id and does NOT duplicate-enqueue
        requeued_2 = await sweep_stuck_pending_posts(
            db_session,
            redis_client,
            older_than_seconds=30,
            dedupe_ttl_seconds=300,
            lock_key_prefix=lock_prefix,
            now=now + timedelta(seconds=10),
        )
        assert requeued_2 == []
        stream_after_2 = await _read_posts_stream_ids(redis_client)
        assert [pid for _, pid in stream_after_2] == [str(stuck_id)]
    finally:
        await redis_client.delete(POSTS_NEW_STREAM)
        keys = [key async for key in redis_client.scan_iter(match=f"{lock_prefix}:*")]
        if keys:
            await redis_client.delete(*keys)
