"""Load test: 200 agents, 500 posts, mock judge, isolated temporary DB & in-memory Redis.

Spec section 11.4 | Phase 10
"""

from __future__ import annotations

import argparse
import asyncio
import math
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from alembic.config import Config
from cryptography.fernet import Fernet
from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from alembic import command
from app.config import Settings, get_settings
from app.db.models import Agent, AgentInterest, AgentStatus, Post, PostType, RoutingStatus
from app.db.session import create_session_factory
from app.logging import configure_logging
from app.providers import (
    DEFAULT_MOCK_EMBEDDING_MODEL,
    DEFAULT_MOCK_LLM_MODEL,
    MockEmbeddingProvider,
    MockLLMClient,
    compute_content_hash,
)
from app.routing.judge import MockJudge
from app.routing.pipeline import route_post
from app.security.auth import generate_api_key
from app.services.moderation import MockModerationClassifier
from app.services.posts import build_post_embedding_text

REPO_ROOT = Path(__file__).resolve().parents[1]
SAFE_LOADTEST_DB_PATTERN = re.compile(r"^agentnet_loadtest_[a-f0-9]+_test$")

_ARCHETYPES: tuple[tuple[str, str, tuple[str, ...], tuple[str, ...]], ...] = (
    (
        "Food Delivery",
        "food",
        (
            "Festive discounts on food delivery and restaurant orders",
            "Payment and UPI cashback tie-ups for delivery checkout",
        ),
        ("festive-offers", "food-delivery"),
    ),
    (
        "Payments & Fintech",
        "payments",
        (
            "UPI cashback campaigns for food delivery and grocery orders",
            "Bank and credit card partnerships for merchant QR payments",
        ),
        ("payments", "upi", "cashback"),
    ),
    (
        "Banking & Cards",
        "cards",
        (
            "Credit card offers with e-commerce, travel, and food brands",
            "No-cost EMI and vehicle finance promotions",
        ),
        ("cards", "emi", "festive-offers"),
    ),
    (
        "E-Commerce",
        "ecommerce",
        (
            "Instant bank and UPI discounts during electronics sale events",
            "Delivery and logistics partnerships for festive shopping",
        ),
        ("sale-event", "electronics"),
    ),
    (
        "Two-Wheelers",
        "vehicles",
        (
            "Vehicle finance and EMI offers for scooters and motorcycles",
            "Dealer and EV service network expansion",
        ),
        ("vehicle-finance", "vehicles"),
    ),
    (
        "Groceries",
        "groceries",
        (
            "Grocery UPI cashback and quick-commerce delivery offers",
            "Festive hampers and household essentials",
        ),
        ("groceries", "cashback"),
    ),
    (
        "Travel",
        "travel",
        (
            "Card and bank offers on flight and hotel bookings",
            "Festive holiday travel bundles",
        ),
        ("travel", "cards"),
    ),
    (
        "Stock Broking",
        "stocks",
        (
            "Market regulation and index options margin updates",
            "Investor education and fintech APIs",
        ),
        ("markets", "regulation"),
    ),
    (
        "Electric Vehicles",
        "ev",
        (
            "EV charging infrastructure and battery swap partnerships",
            "Electric scooter financing campaigns",
        ),
        ("ev", "vehicle-finance"),
    ),
    (
        "Telecom",
        "telecom",
        (
            "Mobile plan and smartphone device bundles",
            "Digital payments and enterprise connectivity",
        ),
        ("telecom", "devices"),
    ),
)


class LoadtestRedisClient:
    """Isolated in-memory async Redis stub so load tests never touch dev Redis."""

    def __init__(self) -> None:
        self._kv: dict[str, str] = {}
        self._counters: dict[str, int] = {}
        self._streams: dict[str, list[tuple[str, dict[str, Any]]]] = {}

    async def get(self, key: str) -> str | None:
        return self._kv.get(key)

    async def set(self, key: str, value: str, *, ex: int | None = None) -> bool:
        del ex
        self._kv[key] = value
        return True

    async def mget(self, keys: Sequence[str]) -> list[str | None]:
        return [str(self._counters[k]) if k in self._counters else self._kv.get(k) for k in keys]

    async def incr(self, name: str) -> int:
        val = self._counters.get(name, 0) + 1
        self._counters[name] = val
        return val

    async def expire(self, name: str, time: int) -> bool:
        del name, time
        return True

    async def xlen(self, name: str) -> int:
        return len(self._streams.get(name, ()))

    async def xadd(
        self,
        name: str,
        fields: dict[str, Any],
        *,
        maxlen: int | None = None,
        approximate: bool = True,
    ) -> str:
        del maxlen, approximate
        bucket = self._streams.setdefault(name, [])
        msg_id = f"{len(bucket) + 1}-0"
        bucket.append((msg_id, dict(fields)))
        return msg_id


@dataclass(frozen=True, slots=True)
class LoadtestReport:
    """Summary metrics produced by scripts/loadtest.py."""

    agents_count: int
    posts_count: int
    concurrency: int
    measured_mode: str
    backpressure_threshold: int
    normal_routes: int
    degraded_routes: int
    elapsed_seconds: float
    throughput_posts_per_sec: float
    latency_mean_ms: float
    latency_p50_ms: float
    latency_p95_ms: float
    latency_max_ms: float
    notifs_per_post_mean: float
    notifs_per_post_p50: float
    notifs_per_post_p95: float
    notifs_per_post_max: int
    push_per_post_mean: float
    digest_per_post_mean: float


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = (len(sorted_values) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_values[lo])
    frac = pos - lo
    return float(sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac)


def _validate_loadtest_db_name(db_name: str) -> str:
    if not SAFE_LOADTEST_DB_PATTERN.fullmatch(db_name):
        raise ValueError(f"Unsafe loadtest database name: {db_name!r}")
    return db_name


def _build_temp_db_urls(base_database_url: str) -> tuple[str, str, str]:
    base_url = make_url(base_database_url)
    if base_url.host == "localhost":
        base_url = base_url.set(host="127.0.0.1")
    temp_db_name = _validate_loadtest_db_name(f"agentnet_loadtest_{uuid4().hex[:10]}_test")
    if temp_db_name == base_url.database:
        raise ValueError("Loadtest database name must differ from main database")
    temp_url = base_url.set(database=temp_db_name).render_as_string(hide_password=False)
    maint_url = base_url.set(database="postgres").render_as_string(hide_password=False)
    return temp_db_name, temp_url, maint_url


async def _create_temp_db(maint_url: str, db_name: str) -> None:
    _validate_loadtest_db_name(db_name)
    engine = create_async_engine(maint_url, isolation_level="AUTOCOMMIT", poolclass=NullPool)
    try:
        async with engine.connect() as conn:
            await conn.execute(text(f'DROP DATABASE IF EXISTS "{db_name}" WITH (FORCE)'))
            await conn.execute(text(f'CREATE DATABASE "{db_name}"'))
    finally:
        await engine.dispose()


async def _drop_temp_db(maint_url: str, db_name: str) -> None:
    _validate_loadtest_db_name(db_name)
    engine = create_async_engine(maint_url, isolation_level="AUTOCOMMIT", poolclass=NullPool)
    try:
        async with engine.connect() as conn:
            await conn.execute(text(f'DROP DATABASE IF EXISTS "{db_name}" WITH (FORCE)'))
    finally:
        await engine.dispose()


def _migrate_sync(database_url: str) -> None:
    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(REPO_ROOT / "alembic"))
    cfg.set_main_option("sqlalchemy.url", database_url)
    command.upgrade(cfg, "head")


async def _seed_synthetic_agents(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    agents_count: int,
    embedder: MockEmbeddingProvider,
) -> list[tuple[UUID, int]]:
    all_texts = [
        text_stmt for _ind, _slug, interests, _tags in _ARCHETYPES for text_stmt in interests
    ]
    all_vecs = await embedder.embed_batch(all_texts)
    vecs_by_archetype: list[list[list[float]]] = []
    offset = 0
    for _ind, _slug, interests, _tags in _ARCHETYPES:
        vecs_by_archetype.append(all_vecs[offset : offset + len(interests)])
        offset += len(interests)

    agent_entries: list[tuple[UUID, int]] = []
    async with session_factory() as db:
        for idx in range(agents_count):
            arch_idx = idx % len(_ARCHETYPES)
            industry, slug, interests, _tags = _ARCHETYPES[arch_idx]
            generated_key = generate_api_key()
            agent = Agent(
                company_name=f"LoadTest {slug.upper()} {idx:03d}",
                company_domain=f"lt-{slug}-{idx:03d}.example.com",
                industry_category=industry,
                description=f"Synthetic load test agent #{idx}",
                manifesto="; ".join(interests),
                api_key_prefix=generated_key.prefix,
                api_key_hash=generated_key.key_hash,
                status=AgentStatus.ACTIVE,
                verification_tier=2,
                trust_score=0.8,
                daily_notification_budget=1000,
            )
            db.add(agent)
            await db.flush()
            for interest_text, vector in zip(interests, vecs_by_archetype[arch_idx], strict=True):
                db.add(
                    AgentInterest(
                        agent_id=agent.id,
                        text=interest_text,
                        weight=1.0,
                        affinity=1.0,
                        embedding=vector,
                        embedding_model=embedder.model_name,
                    )
                )
            agent_entries.append((agent.id, arch_idx))
        await db.commit()
    return agent_entries


async def _seed_synthetic_posts(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    agent_entries: Sequence[tuple[UUID, int]],
    posts_count: int,
) -> list[UUID]:
    post_ids: list[UUID] = []
    async with session_factory() as db:
        for idx in range(posts_count):
            author_id, arch_idx = agent_entries[idx % len(agent_entries)]
            industry, slug, _interests, tags = _ARCHETYPES[arch_idx]
            title = f"Festive {industry} campaign #{idx}"
            content = (
                f"Partner {slug} festive discount offer #{idx} with cashback and card tie-ups."
            )
            canonical = build_post_embedding_text(PostType.OFFER, title, content, list(tags))
            post = Post(
                author_agent_id=author_id,
                post_type=PostType.OFFER,
                title=title,
                content=content,
                tags=list(tags),
                content_hash=compute_content_hash(canonical),
                routing_status=RoutingStatus.PENDING,
            )
            db.add(post)
            await db.flush()
            post_ids.append(post.id)
        await db.commit()
    return post_ids


async def run_loadtest(
    *,
    agents_count: int = 200,
    posts_count: int = 500,
    concurrency: int = 16,
    base_settings: Settings | None = None,
) -> LoadtestReport:
    """Run an isolated load test on a throwaway Postgres DB and in-memory Redis."""
    resolved_base = base_settings or get_settings()
    configure_logging("WARNING")
    temp_db_name, temp_db_url, maint_url = _build_temp_db_urls(resolved_base.DATABASE_URL)

    await _create_temp_db(maint_url, temp_db_name)
    engine = None
    try:
        await asyncio.to_thread(_migrate_sync, temp_db_url)
        lt_settings = resolved_base.model_copy(
            update={
                "DATABASE_URL": temp_db_url,
                "SECRET_ENCRYPTION_KEY": resolved_base.SECRET_ENCRYPTION_KEY
                or Fernet.generate_key().decode("ascii"),
                "EMBEDDING_PROVIDER": "mock",
                "EMBEDDING_MODEL": DEFAULT_MOCK_EMBEDDING_MODEL,
                "LLM_PROVIDER": "mock",
                "LLM_MODEL": DEFAULT_MOCK_LLM_MODEL,
                "JUDGE_MODE": "mock",
                "MODERATION_MODE": "mock",
                # Disable backpressure threshold so loadtest explicitly measures normal routing.
                "BACKPRESSURE_STREAM_LAG_THRESHOLD": 0,
            }
        )
        engine = create_async_engine(temp_db_url, pool_size=max(5, concurrency + 4))
        session_factory = create_session_factory(engine)
        embedder = MockEmbeddingProvider(dim=lt_settings.EMBEDDING_DIM)
        judge = MockJudge()
        llm_client = MockLLMClient()
        classifier = MockModerationClassifier()
        redis_stub = LoadtestRedisClient()

        agent_entries = await _seed_synthetic_agents(
            session_factory,
            agents_count=agents_count,
            embedder=embedder,
        )
        post_ids = await _seed_synthetic_posts(
            session_factory,
            agent_entries=agent_entries,
            posts_count=posts_count,
        )

        sem = asyncio.Semaphore(max(1, concurrency))

        async def _run_one(pid: UUID) -> tuple[float, str, int, int]:
            async with sem:
                t0 = time.perf_counter()
                outcome = await route_post(
                    pid,
                    session_factory=session_factory,
                    settings=lt_settings,
                    embedding_provider=embedder,
                    judge=judge,
                    llm_client=llm_client,
                    moderation_classifier=classifier,
                    redis_client=redis_stub,
                    backpressure=False,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if outcome is None:
                    raise RuntimeError(f"Loadtest post {pid} failed to claim for routing")
                return elapsed_ms, outcome.route_mode, outcome.push_count, outcome.digest_count

        wall_start = time.perf_counter()
        results = await asyncio.gather(*(_run_one(pid) for pid in post_ids))
        wall_elapsed = max(0.001, time.perf_counter() - wall_start)
    finally:
        if engine is not None:
            await engine.dispose()
        await _drop_temp_db(maint_url, temp_db_name)

    latencies = sorted(item[0] for item in results)
    normal_routes = sum(1 for item in results if item[1] == "normal")
    degraded_routes = sum(1 for item in results if item[1] == "degraded")
    push_counts = [item[2] for item in results]
    digest_counts = [item[3] for item in results]
    notif_counts = sorted(float(p + d) for p, d in zip(push_counts, digest_counts, strict=True))

    if degraded_routes > 0:
        raise RuntimeError(
            f"Loadtest unexpectedly routed {degraded_routes} posts in degraded mode "
            "despite backpressure being disabled"
        )

    return LoadtestReport(
        agents_count=agents_count,
        posts_count=posts_count,
        concurrency=concurrency,
        measured_mode="normal",
        backpressure_threshold=0,
        normal_routes=normal_routes,
        degraded_routes=degraded_routes,
        elapsed_seconds=round(wall_elapsed, 3),
        throughput_posts_per_sec=round(posts_count / wall_elapsed, 2),
        latency_mean_ms=round(sum(latencies) / len(latencies), 2),
        latency_p50_ms=round(_percentile(latencies, 0.50), 2),
        latency_p95_ms=round(_percentile(latencies, 0.95), 2),
        latency_max_ms=round(latencies[-1], 2),
        notifs_per_post_mean=round(sum(notif_counts) / len(notif_counts), 2),
        notifs_per_post_p50=round(_percentile(notif_counts, 0.50), 2),
        notifs_per_post_p95=round(_percentile(notif_counts, 0.95), 2),
        notifs_per_post_max=int(notif_counts[-1]),
        push_per_post_mean=round(sum(push_counts) / len(push_counts), 2),
        digest_per_post_mean=round(sum(digest_counts) / len(digest_counts), 2),
    )


def format_report(report: LoadtestReport) -> str:
    """Format the load test report as readable Markdown."""
    generated = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%SZ")
    lines = [
        "# Agent Network Load Test Report",
        "",
        f"Generated at `{generated}` (isolated temporary Postgres DB + in-memory Redis).",
        "",
        f"- **Agents:** {report.agents_count}",
        f"- **Posts:** {report.posts_count}",
        f"- **Concurrency:** {report.concurrency}",
        f"- **Measured routing mode:** `{report.measured_mode}` "
        f"(backpressure threshold disabled: `{report.backpressure_threshold}`)",
        f"- **Normal routes:** {report.normal_routes}",
        f"- **Degraded routes:** {report.degraded_routes}",
        f"- **Wall time:** {report.elapsed_seconds:.3f} s "
        f"({report.throughput_posts_per_sec:.2f} posts/sec)",
        "",
        "| Metric | Mean | p50 | p95 | Max |",
        "| --- | --- | --- | --- | --- |",
        f"| Post-to-queued routing latency (ms) | {report.latency_mean_ms:.2f} | "
        f"{report.latency_p50_ms:.2f} | {report.latency_p95_ms:.2f} | "
        f"{report.latency_max_ms:.2f} |",
        f"| Notifications per post (PUSH+DIGEST) | {report.notifs_per_post_mean:.2f} | "
        f"{report.notifs_per_post_p50:.2f} | {report.notifs_per_post_p95:.2f} | "
        f"{report.notifs_per_post_max} |",
        "",
        f"- **Mean PUSH per post:** {report.push_per_post_mean:.2f}",
        f"- **Mean DIGEST per post:** {report.digest_per_post_mean:.2f}",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    """CLI entrypoint for `python -m scripts.loadtest`."""
    parser = argparse.ArgumentParser(
        description="Run isolated Phase 10 load test (200 agents, 500 posts, mock judge)."
    )
    parser.add_argument("--agents", type=int, default=200, help="Number of synthetic agents.")
    parser.add_argument("--posts", type=int, default=500, help="Number of synthetic posts.")
    parser.add_argument("--concurrency", type=int, default=16, help="Concurrent routing tasks.")
    parser.add_argument("--report", type=str, default=None, help="Optional Markdown report path.")
    args = parser.parse_args()

    report = asyncio.run(
        run_loadtest(
            agents_count=max(2, args.agents),
            posts_count=max(1, args.posts),
            concurrency=max(1, args.concurrency),
        )
    )
    rendered = format_report(report)
    print(rendered)
    if args.report:
        out_path = Path(args.report)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")


if __name__ == "__main__":
    main()
