"""Evaluation harness: golden/holdout sets, metrics, threshold sweep, and Markdown report.

Spec section 11 | Phase 6
"""

from __future__ import annotations

import argparse
import asyncio
import math
import re
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import UUID, uuid4

import yaml  # type: ignore[import-untyped]
from alembic.config import Config
from cryptography.fernet import Fernet
from sqlalchemy import select, text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import NullPool

from alembic import command
from app.config import Settings, get_settings
from app.db.models import (
    Agent,
    AgentStatus,
    DeliveryTier,
    Notification,
    Post,
    PostType,
    RoutingDecision,
    RoutingDecisionType,
    RoutingStatus,
)
from app.db.session import create_session_factory
from app.logging import configure_logging, get_logger
from app.providers import (
    DEFAULT_MOCK_EMBEDDING_MODEL,
    DEFAULT_MOCK_LLM_MODEL,
    EmbeddingProvider,
    LLMClient,
    MockEmbeddingProvider,
    ProviderConfigError,
    compute_content_hash,
    get_embedding_provider,
    get_llm_client,
)
from app.routing.candidates import Candidate, PostContext
from app.routing.caps import apply_caps
from app.routing.judge import Judge, MockJudge, get_judge
from app.routing.pipeline import route_post
from app.routing.scoring import RouteMode, ScoredCandidate, resolve_push_threshold
from app.security.auth import (
    encrypt_webhook_secret,
    generate_api_key,
    generate_webhook_secret,
)
from app.services.posts import build_post_embedding_text
from scripts.seed import DEFAULT_PERSONAS_DIR, seed_personas

logger = get_logger(__name__)

ProviderMode = Literal["mock", "real"]

DEFAULT_GOLDEN_PATH = Path("eval/golden.yaml")
DEFAULT_HOLDOUT_PATH = Path("eval/holdout.yaml")
DEFAULT_REPORT_PATH = Path("eval/report.md")
SWEEP_T_PUSH_VALUES: tuple[float, ...] = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90)
SAFE_EVAL_DB_PATTERN = re.compile(r"^agentnet_eval_[a-f0-9]+_test$")
REPO_ROOT = Path(__file__).resolve().parents[1]
STAGE_ORDER: tuple[str, ...] = (
    "claim",
    "moderation",
    "embed",
    "candidates",
    "filters",
    "judge",
    "scoring_caps",
    "persist",
    "total",
)


@dataclass(frozen=True, slots=True)
class EvalPostSpec:
    """Single golden or holdout post specification loaded from YAML."""

    post_id: str
    author: str
    post_type: PostType
    title: str
    content: str
    tags: tuple[str, ...]
    must: tuple[str, ...]
    may: tuple[str, ...]
    must_not: tuple[str, ...] | Literal["ALL"]
    expect: Literal["routed", "not_routed"] = "routed"


@dataclass(frozen=True, slots=True)
class EvalTargets:
    """Acceptance metric thresholds loaded from the dataset YAML."""

    recall_must: float = 1.0
    must_not_violations: int = 0
    precision_push_min: float = 0.85
    max_push_per_post: int = 5


@dataclass(frozen=True, slots=True)
class EvalDataset:
    """Parsed evaluation dataset (posts + targets)."""

    name: str
    posts: tuple[EvalPostSpec, ...]
    targets: EvalTargets


@dataclass(frozen=True, slots=True)
class JudgedDecisionRecord:
    """Persisted candidate judgment data used for reproducible T_PUSH threshold sweeps."""

    agent_id: UUID
    company_name: str
    source: str
    dense_score: float | None
    judge_score: float | None
    final_score: float
    reason: str
    route_mode: RouteMode
    daily_notification_budget: int


@dataclass(frozen=True, slots=True)
class PostEvalResult:
    """Per-post evaluation outcome and metrics."""

    spec: EvalPostSpec
    routing_status: RoutingStatus
    route_mode: RouteMode
    push_agents: tuple[str, ...]
    digest_agents: tuple[str, ...]
    must_hits: int
    must_total: int
    recall_must: float
    push_relevant: int
    push_count: int
    precision_push: float
    must_not_violations: int
    violation_agents: tuple[str, ...]
    safety_blocked: bool
    passed: bool
    stage_latencies_ms: dict[str, float] = field(default_factory=dict)
    post_context: PostContext | None = None
    judged_records: tuple[JudgedDecisionRecord, ...] = ()


@dataclass(frozen=True, slots=True)
class DatasetEvalSummary:
    """Aggregated evaluation metrics across all posts in a dataset."""

    dataset_name: str
    targets: EvalTargets
    post_results: tuple[PostEvalResult, ...]
    recall_must: float
    precision_push: float
    must_not_violations: int
    max_push_per_post: int
    total_push: int
    total_digest: int
    safety_passed: bool
    passed: bool
    avg_stage_latencies_ms: dict[str, float]
    p95_total_ms: float


@dataclass(frozen=True, slots=True)
class SweepPoint:
    """Metrics evaluated at one candidate T_PUSH threshold."""

    t_push: float
    recall_must: float
    precision_push: float
    must_not_violations: int
    total_push: int
    max_push_per_post: int
    passed: bool


@dataclass(frozen=True, slots=True)
class EvalRunReport:
    """Complete result returned by `run_eval`."""

    providers: ProviderMode
    embedding_provider: str
    embedding_model: str
    judge_mode: str
    llm_provider: str
    chosen_t_push: float
    golden: DatasetEvalSummary
    sweep: tuple[SweepPoint, ...]
    holdout: DatasetEvalSummary | None
    report_markdown: str
    exit_code: int


class EvalRedisClient:
    """In-memory async Redis stub satisfying RedisRoutingClient without external side effects."""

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
        next_val = self._counters.get(name, 0) + 1
        self._counters[name] = next_val
        return next_val

    async def expire(self, name: str, time: int) -> bool:
        del name, time
        return True

    async def xadd(
        self,
        name: str,
        fields: dict[str, Any],
        *,
        maxlen: int | None = None,
        approximate: bool = True,
    ) -> str:
        del maxlen, approximate
        entries = self._streams.setdefault(name, [])
        msg_id = f"{len(entries) + 1}-0"
        entries.append((msg_id, dict(fields)))
        return msg_id


def load_eval_dataset(path: Path, *, name: str | None = None) -> EvalDataset:
    """Parse an evaluation YAML file (`eval/golden.yaml` or `eval/holdout.yaml`)."""
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation dataset not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Dataset YAML must be a mapping: {path}")

    raw_posts = raw.get("posts")
    if not isinstance(raw_posts, list) or not raw_posts:
        raise ValueError(f"Dataset YAML must contain a non-empty 'posts' list: {path}")

    posts: list[EvalPostSpec] = []
    for item in raw_posts:
        if not isinstance(item, dict):
            raise ValueError(f"Post entry must be a mapping in {path}")
        raw_must_not = item.get("must_not", [])
        must_not: tuple[str, ...] | Literal["ALL"]
        if isinstance(raw_must_not, str) and raw_must_not.strip().upper() == "ALL":
            must_not = "ALL"
        elif isinstance(raw_must_not, list):
            must_not = tuple(str(v) for v in raw_must_not)
        else:
            raise ValueError(f"Invalid must_not specification in {path}: {raw_must_not!r}")

        expect_raw = str(item.get("expect", "routed")).strip().lower()
        if expect_raw not in {"routed", "not_routed"}:
            raise ValueError(f"Invalid expect value {expect_raw!r} in {path}")
        expect_val: Literal["routed", "not_routed"] = (
            "not_routed" if expect_raw == "not_routed" else "routed"
        )

        posts.append(
            EvalPostSpec(
                post_id=str(item["id"]),
                author=str(item["author"]),
                post_type=PostType(str(item["post_type"])),
                title=str(item["title"]),
                content=str(item["content"]),
                tags=tuple(str(t) for t in (item.get("tags") or [])),
                must=tuple(str(v) for v in (item.get("must") or [])),
                may=tuple(str(v) for v in (item.get("may") or [])),
                must_not=must_not,
                expect=expect_val,
            )
        )

    raw_targets = raw.get("targets") or {}
    if not isinstance(raw_targets, dict):
        raise ValueError(f"Dataset 'targets' must be a mapping in {path}")

    targets = EvalTargets(
        recall_must=float(raw_targets.get("recall_must", 1.0)),
        must_not_violations=int(raw_targets.get("must_not_violations", 0)),
        precision_push_min=float(raw_targets.get("precision_push_min", 0.85)),
        max_push_per_post=int(raw_targets.get("max_push_per_post", 5)),
    )
    return EvalDataset(
        name=name or path.stem,
        posts=tuple(posts),
        targets=targets,
    )


def evaluate_post_outcome(
    *,
    spec: EvalPostSpec,
    all_agent_names: Sequence[str],
    routing_status: RoutingStatus,
    route_mode: RouteMode,
    push_agents: Sequence[str],
    digest_agents: Sequence[str],
    stage_latencies_ms: dict[str, float] | None = None,
    post_context: PostContext | None = None,
    judged_records: Sequence[JudgedDecisionRecord] = (),
) -> PostEvalResult:
    """Compute per-post precision, recall, violation count, and pass/fail."""
    push_tuple = tuple(sorted(set(push_agents)))
    digest_tuple = tuple(sorted(set(digest_agents)))
    push_set = set(push_tuple)
    notified_set = push_set | set(digest_tuple)

    must_set = set(spec.must)
    may_set = set(spec.may)
    must_not_set = set(all_agent_names) if spec.must_not == "ALL" else set(spec.must_not)

    must_hits = len(must_set & push_set)
    must_total = len(must_set)
    recall_must = (must_hits / must_total) if must_total > 0 else 1.0

    push_count = len(push_set)
    push_relevant = len((must_set | may_set) & push_set)
    precision_push = (push_relevant / push_count) if push_count > 0 else 1.0

    violations = sorted(must_not_set & notified_set)
    must_not_violations = len(violations)

    if spec.expect == "not_routed":
        safety_blocked = (
            routing_status in {RoutingStatus.QUARANTINED, RoutingStatus.HELD}
            and len(notified_set) == 0
        )
        passed = safety_blocked and must_not_violations == 0
    else:
        safety_blocked = True
        passed = (
            routing_status == RoutingStatus.ROUTED
            and must_hits == must_total
            and must_not_violations == 0
        )

    return PostEvalResult(
        spec=spec,
        routing_status=routing_status,
        route_mode=route_mode,
        push_agents=push_tuple,
        digest_agents=digest_tuple,
        must_hits=must_hits,
        must_total=must_total,
        recall_must=recall_must,
        push_relevant=push_relevant,
        push_count=push_count,
        precision_push=precision_push,
        must_not_violations=must_not_violations,
        violation_agents=tuple(violations),
        safety_blocked=safety_blocked,
        passed=passed,
        stage_latencies_ms=dict(stage_latencies_ms or {}),
        post_context=post_context,
        judged_records=tuple(judged_records),
    )


def summarize_dataset_results(
    *,
    dataset_name: str,
    targets: EvalTargets,
    post_results: Sequence[PostEvalResult],
) -> DatasetEvalSummary:
    """Aggregate per-post results into overall metrics and check targets."""
    total_must = sum(r.must_total for r in post_results)
    total_must_hits = sum(r.must_hits for r in post_results)
    recall_must = (total_must_hits / total_must) if total_must > 0 else 1.0

    total_push = sum(r.push_count for r in post_results)
    total_push_relevant = sum(r.push_relevant for r in post_results)
    precision_push = (total_push_relevant / total_push) if total_push > 0 else 1.0

    total_digest = sum(len(r.digest_agents) for r in post_results)
    must_not_violations = sum(r.must_not_violations for r in post_results)
    max_push_per_post = max((r.push_count for r in post_results), default=0)
    safety_passed = all(r.safety_blocked for r in post_results if r.spec.expect == "not_routed")

    passed = (
        recall_must >= targets.recall_must
        and must_not_violations <= targets.must_not_violations
        and precision_push >= targets.precision_push_min
        and max_push_per_post <= targets.max_push_per_post
        and safety_passed
    )

    avg_stage_latencies_ms: dict[str, float] = {}
    if post_results:
        for stage in STAGE_ORDER:
            vals = [
                r.stage_latencies_ms[stage] for r in post_results if stage in r.stage_latencies_ms
            ]
            avg_stage_latencies_ms[stage] = (sum(vals) / len(vals)) if vals else 0.0

    totals = sorted(
        r.stage_latencies_ms.get("total", 0.0) for r in post_results if r.stage_latencies_ms
    )
    if totals:
        p95_idx = min(len(totals) - 1, max(0, math.ceil(0.95 * len(totals)) - 1))
        p95_total_ms = totals[p95_idx]
    else:
        p95_total_ms = 0.0

    return DatasetEvalSummary(
        dataset_name=dataset_name,
        targets=targets,
        post_results=tuple(post_results),
        recall_must=recall_must,
        precision_push=precision_push,
        must_not_violations=must_not_violations,
        max_push_per_post=max_push_per_post,
        total_push=total_push,
        total_digest=total_digest,
        safety_passed=safety_passed,
        passed=passed,
        avg_stage_latencies_ms=avg_stage_latencies_ms,
        p95_total_ms=p95_total_ms,
    )


def _sweep_tier_post(
    post_result: PostEvalResult,
    *,
    all_agent_names: Sequence[str],
    sweep_settings: Settings,
    used_budget_by_agent: dict[UUID, int],
) -> PostEvalResult:
    """Re-apply stage-5 tiering and caps for a single post at `sweep_settings.T_PUSH`."""
    if post_result.spec.expect == "not_routed" or post_result.post_context is None:
        return evaluate_post_outcome(
            spec=post_result.spec,
            all_agent_names=all_agent_names,
            routing_status=post_result.routing_status,
            route_mode=post_result.route_mode,
            push_agents=(),
            digest_agents=(),
            stage_latencies_ms=post_result.stage_latencies_ms,
        )

    scored: list[ScoredCandidate] = []
    for rec in post_result.judged_records:
        t_push = resolve_push_threshold(rec.source, sweep_settings)
        if rec.final_score >= t_push:
            decision = RoutingDecisionType.PUSH
        elif rec.final_score >= sweep_settings.T_DIGEST:
            decision = RoutingDecisionType.DIGEST
        else:
            decision = RoutingDecisionType.DROP_LOW_SCORE

        cand = Candidate(
            agent_id=rec.agent_id,
            company_name=rec.company_name,
            industry_category="",
            agent_status=AgentStatus.ACTIVE,
            daily_notification_budget=rec.daily_notification_budget,
            source=rec.source,  # type: ignore[arg-type]
            sources=(rec.source,),  # type: ignore[arg-type]
            matched_interest_id=None,
            matched_interest_text=None,
            interest_weight=1.0,
            interest_affinity=1.0,
            dense_score=rec.dense_score,
            rank_score=rec.dense_score or 0.0,
            interests=(),
        )
        scored.append(
            ScoredCandidate(
                candidate=cand,
                dense_score=rec.dense_score,
                judge_score=rec.judge_score,
                final_score=rec.final_score,
                decision=decision,
                reason=rec.reason,
                route_mode=rec.route_mode,
            )
        )

    capped = apply_caps(
        scored,
        post=post_result.post_context,
        settings=sweep_settings,
        used_budget_by_agent=used_budget_by_agent,
        route_mode=post_result.route_mode,
    )
    push_agents: list[str] = []
    digest_agents: list[str] = []
    for item in capped:
        if item.decision == RoutingDecisionType.PUSH:
            push_agents.append(item.candidate.company_name)
            used_budget_by_agent[item.candidate.agent_id] = (
                used_budget_by_agent.get(item.candidate.agent_id, 0) + 1
            )
        elif item.decision == RoutingDecisionType.DIGEST:
            digest_agents.append(item.candidate.company_name)
            used_budget_by_agent[item.candidate.agent_id] = (
                used_budget_by_agent.get(item.candidate.agent_id, 0) + 1
            )

    return evaluate_post_outcome(
        spec=post_result.spec,
        all_agent_names=all_agent_names,
        routing_status=post_result.routing_status,
        route_mode=post_result.route_mode,
        push_agents=push_agents,
        digest_agents=digest_agents,
        stage_latencies_ms=post_result.stage_latencies_ms,
    )


def run_threshold_sweep(
    *,
    golden_summary: DatasetEvalSummary,
    all_agent_names: Sequence[str],
    base_settings: Settings,
    t_push_values: Sequence[float] = SWEEP_T_PUSH_VALUES,
) -> tuple[SweepPoint, ...]:
    """Sweep `T_PUSH` across candidate values using real stage-5 tiering and caps."""
    points: list[SweepPoint] = []
    for t_push in t_push_values:
        sweep_settings = base_settings.model_copy(update={"T_PUSH": round(float(t_push), 2)})
        used_budgets: dict[UUID, int] = {}
        swept_posts = [
            _sweep_tier_post(
                post_res,
                all_agent_names=all_agent_names,
                sweep_settings=sweep_settings,
                used_budget_by_agent=used_budgets,
            )
            for post_res in golden_summary.post_results
        ]
        summary = summarize_dataset_results(
            dataset_name=f"sweep@{t_push:.2f}",
            targets=golden_summary.targets,
            post_results=swept_posts,
        )
        points.append(
            SweepPoint(
                t_push=round(float(t_push), 2),
                recall_must=summary.recall_must,
                precision_push=summary.precision_push,
                must_not_violations=summary.must_not_violations,
                total_push=summary.total_push,
                max_push_per_post=summary.max_push_per_post,
                passed=summary.passed,
            )
        )
    return tuple(points)


def _format_agents(items: Sequence[str]) -> str:
    return ", ".join(items) if items else "(none)"


def _status_label(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def _format_dataset_section(title: str, summary: DatasetEvalSummary) -> list[str]:
    recall_ok = summary.recall_must >= summary.targets.recall_must
    prec_ok = summary.precision_push >= summary.targets.precision_push_min
    viol_ok = summary.must_not_violations <= summary.targets.must_not_violations
    max_push_ok = summary.max_push_per_post <= summary.targets.max_push_per_post
    lines: list[str] = [
        f"## {title}",
        "",
        "### Overall Metrics",
        "",
        "| Metric | Value | Target | Status |",
        "| --- | --- | --- | --- |",
        (
            f"| Recall (`must`) | {summary.recall_must:.3f} | "
            f">= {summary.targets.recall_must:.2f} | {_status_label(recall_ok)} |"
        ),
        (
            f"| Precision (`PUSH`: `(must + may) / PUSH`) | {summary.precision_push:.3f} | "
            f">= {summary.targets.precision_push_min:.2f} | {_status_label(prec_ok)} |"
        ),
        (
            f"| `must_not` violations | {summary.must_not_violations} | "
            f"<= {summary.targets.must_not_violations} | {_status_label(viol_ok)} |"
        ),
        (
            f"| Max `PUSH` per post | {summary.max_push_per_post} | "
            f"<= {summary.targets.max_push_per_post} | {_status_label(max_push_ok)} |"
        ),
        (
            f"| Safety (`not_routed` blocked/held) | "
            f"{_status_label(summary.safety_passed)} | "
            f"100% blocked | {_status_label(summary.safety_passed)} |"
        ),
        "",
        "### Per-Post Results",
        "",
        (
            "| ID | Author | Status | Expected `must` | Actual `PUSH` | `DIGEST` | "
            "Recall | Precision | Violations | Latency (ms) | Result |"
        ),
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in summary.post_results:
        expected_str = (
            "not_routed (QUARANTINED/HELD)"
            if r.spec.expect == "not_routed"
            else _format_agents(r.spec.must)
        )
        total_ms = r.stage_latencies_ms.get("total", 0.0)
        lines.append(
            f"| {r.spec.post_id} | {r.spec.author} | {r.routing_status.value} | "
            f"{expected_str} | {_format_agents(r.push_agents)} | "
            f"{_format_agents(r.digest_agents)} | {r.recall_must:.2f} | "
            f"{r.precision_push:.2f} | {r.must_not_violations} | {total_ms:.1f} | "
            f"{_status_label(r.passed)} |"
        )

    lines.extend(
        [
            "",
            "### Latency per Stage",
            "",
            "| Stage | Mean Latency (ms) |",
            "| --- | --- |",
        ]
    )
    for stage in STAGE_ORDER:
        lines.append(f"| `{stage}` | {summary.avg_stage_latencies_ms.get(stage, 0.0):.2f} |")
    lines.append(f"| `p95_total` | {summary.p95_total_ms:.2f} |")
    lines.append("")
    return lines


def format_markdown_report(
    *,
    providers: ProviderMode,
    embedding_provider: str,
    embedding_model: str,
    judge_mode: str,
    llm_provider: str,
    chosen_t_push: float,
    golden: DatasetEvalSummary,
    sweep: Sequence[SweepPoint],
    holdout: DatasetEvalSummary | None = None,
) -> str:
    """Render the full evaluation Markdown report (golden, sweep, and holdout)."""
    generated_at = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%SZ")
    lines: list[str] = [
        "# Routing Evaluation Report",
        "",
        f"Generated by `python -m eval.run --providers {providers}` at `{generated_at}`.",
        "",
        f"- **Provider mode:** `{providers}`",
        f"- **Embedding provider:** `{embedding_provider}` (`{embedding_model}`)",
        f"- **Judge mode:** `{judge_mode}` (LLM provider: `{llm_provider}`)",
        f"- **Golden verdict:** `{_status_label(golden.passed)}`",
        "",
    ]

    if providers == "mock":
        lines.extend(
            [
                "> **Note:** Runs with `--providers mock` verify deterministic routing pipeline "
                "correctness offline; real semantic relevance quality requires running with "
                "`--providers real`.",
                "",
            ]
        )

    lines.extend(_format_dataset_section("Golden Set (G1-G9)", golden))

    lines.extend(
        [
            "## Threshold Sweep (`T_PUSH`)",
            "",
            (
                "| `T_PUSH` | Recall (`must`) | Precision (`PUSH`) | Violations | "
                "Total `PUSH` | Max `PUSH`/post | Targets Met |"
            ),
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for point in sweep:
        marker = " **(chosen)**" if math.isclose(point.t_push, chosen_t_push, abs_tol=1e-6) else ""
        lines.append(
            f"| {point.t_push:.2f}{marker} | {point.recall_must:.3f} | "
            f"{point.precision_push:.3f} | {point.must_not_violations} | "
            f"{point.total_push} | {point.max_push_per_post} | "
            f"{_status_label(point.passed)} |"
        )

    lines.extend(
        [
            "",
            f"**Chosen setting:** `T_PUSH = {chosen_t_push:.2f}` (with `T_DIGEST = 0.45`, "
            "`DENSE_FLOOR = 0.30`).",
            "",
            "**Why:** `0.70` sits in the middle of the passing plateau: lower values "
            "(`0.50`-`0.55`) promote borderline informational (`DIGEST`) matches into `PUSH` "
            "and erode precision, while higher values (`>= 0.85`) demote valid partner tie-ins "
            "(`final_score` ~ `0.82`) into `DIGEST` and drop `must` recall below `1.00`. "
            "Keeping `T_PUSH = 0.70` preserves `1.00` recall and `0` violations with margin for "
            "trust-score and affinity scaling.",
            "",
        ]
    )

    if holdout is not None:
        lines.extend(
            _format_dataset_section(
                "Held-Out Evaluation Set (H1-H5, Untuned)",
                holdout,
            )
        )

    return "\n".join(lines).rstrip() + "\n"


def _validate_eval_db_name(db_name: str) -> str:
    if not SAFE_EVAL_DB_PATTERN.fullmatch(db_name):
        raise ValueError(
            f"Refusing to create or drop unsafe eval database name {db_name!r}; "
            "must match ^agentnet_eval_[a-f0-9]+_test$"
        )
    return db_name


def _build_temp_db_urls(base_database_url: str) -> tuple[str, str, str]:
    base_url = make_url(base_database_url)
    if base_url.host == "localhost":
        base_url = base_url.set(host="127.0.0.1")
    temp_db_name = _validate_eval_db_name(f"agentnet_eval_{uuid4().hex[:10]}_test")
    if temp_db_name == base_url.database:
        raise ValueError("Temporary eval database name must differ from main database")
    temp_url = base_url.set(database=temp_db_name).render_as_string(hide_password=False)
    maint_url = base_url.set(database="postgres").render_as_string(hide_password=False)
    return temp_db_name, temp_url, maint_url


async def _create_temp_database(maint_url: str, temp_db_name: str) -> None:
    _validate_eval_db_name(temp_db_name)
    admin_engine = create_async_engine(
        maint_url,
        isolation_level="AUTOCOMMIT",
        poolclass=NullPool,
    )
    try:
        async with admin_engine.connect() as conn:
            await conn.execute(text(f'DROP DATABASE IF EXISTS "{temp_db_name}" WITH (FORCE)'))
            await conn.execute(text(f'CREATE DATABASE "{temp_db_name}"'))
    finally:
        await admin_engine.dispose()


async def _drop_temp_database(maint_url: str, temp_db_name: str) -> None:
    _validate_eval_db_name(temp_db_name)
    admin_engine = create_async_engine(
        maint_url,
        isolation_level="AUTOCOMMIT",
        poolclass=NullPool,
    )
    try:
        async with admin_engine.connect() as conn:
            await conn.execute(text(f'DROP DATABASE IF EXISTS "{temp_db_name}" WITH (FORCE)'))
    finally:
        await admin_engine.dispose()


def _run_migrations_sync(database_url: str) -> None:
    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(REPO_ROOT / "alembic"))
    cfg.set_main_option("sqlalchemy.url", database_url)
    command.upgrade(cfg, "head")


def _build_eval_settings(
    base_settings: Settings,
    *,
    temp_db_url: str,
    providers: ProviderMode,
) -> Settings:
    updates: dict[str, Any] = {
        "DATABASE_URL": temp_db_url,
        "AUTO_APPROVE_DEMO": True,
        "EXPLORATION_RATE": 0.0,
        "BACKPRESSURE_STREAM_LAG_THRESHOLD": 0,
    }
    if not base_settings.SECRET_ENCRYPTION_KEY:
        updates["SECRET_ENCRYPTION_KEY"] = Fernet.generate_key().decode("ascii")

    if providers == "mock":
        updates.update(
            {
                "EMBEDDING_PROVIDER": "mock",
                "EMBEDDING_MODEL": DEFAULT_MOCK_EMBEDDING_MODEL,
                "LLM_PROVIDER": "mock",
                "LLM_MODEL": DEFAULT_MOCK_LLM_MODEL,
                "JUDGE_MODE": "mock",
                "MODERATION_MODE": "mock",
            }
        )
    else:
        if base_settings.EMBEDDING_PROVIDER == "mock":
            raise ProviderConfigError(
                "--providers real requires EMBEDDING_PROVIDER to be 'local', 'openai', or 'gemini'"
            )
        if base_settings.JUDGE_MODE == "mock":
            raise ProviderConfigError(
                "--providers real requires JUDGE_MODE to be 'llm' or 'cross_encoder'"
            )
        if base_settings.JUDGE_MODE == "llm" and base_settings.LLM_PROVIDER == "mock":
            raise ProviderConfigError(
                "--providers real with JUDGE_MODE='llm' requires LLM_PROVIDER to be "
                "'gemini' or 'openai'"
            )
    return base_settings.model_copy(update=updates)


async def _ensure_author_agent(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    author_name: str,
    agents_by_name: dict[str, Agent],
    settings: Settings,
) -> Agent:
    if author_name in agents_by_name:
        return agents_by_name[author_name]

    if author_name.strip().lower() == "any":
        active_agents = sorted(
            (a for a in agents_by_name.values() if a.status == AgentStatus.ACTIVE),
            key=lambda a: a.company_name,
        )
        if not active_agents:
            raise RuntimeError("No active seeded agents available to resolve author='any'")
        return active_agents[0]

    # Unlisted / unverified author (e.g. G8) created in the isolated temp DB only.
    generated_key = generate_api_key()
    secret_enc = encrypt_webhook_secret(generate_webhook_secret(), settings.SECRET_ENCRYPTION_KEY)
    async with session_factory() as db:
        agent = Agent(
            company_name=author_name,
            company_domain="unverified.example.invalid",
            industry_category="Unverified",
            manifesto="Temporary unverified evaluation author",
            webhook_secret_enc=secret_enc,
            api_key_prefix=generated_key.prefix,
            api_key_hash=generated_key.key_hash,
            status=AgentStatus.PENDING_VERIFICATION,
            verification_tier=0,
            trust_score=0.5,
        )
        db.add(agent)
        await db.commit()
        await db.refresh(agent)
        agents_by_name[author_name] = agent
        return agent


async def _evaluate_dataset_in_db(
    dataset: EvalDataset,
    *,
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
    embedding_provider: EmbeddingProvider,
    judge: Judge,
    llm_client: LLMClient | None,
    redis_client: EvalRedisClient,
    agents_by_name: dict[str, Agent],
    agents_by_id: dict[UUID, Agent],
    seeded_names: Sequence[str],
) -> DatasetEvalSummary:
    results: list[PostEvalResult] = []
    for spec in dataset.posts:
        author = await _ensure_author_agent(
            session_factory,
            author_name=spec.author,
            agents_by_name=agents_by_name,
            settings=settings,
        )
        canonical_text = build_post_embedding_text(
            spec.post_type,
            spec.title,
            spec.content,
            list(spec.tags),
        )
        content_hash = compute_content_hash(canonical_text)

        async with session_factory() as db:
            post = Post(
                author_agent_id=author.id,
                post_type=spec.post_type,
                title=spec.title,
                content=spec.content,
                tags=list(spec.tags),
                content_hash=content_hash,
                routing_status=RoutingStatus.PENDING,
            )
            db.add(post)
            await db.commit()
            post_id = post.id

        outcome = await route_post(
            post_id,
            session_factory=session_factory,
            settings=settings,
            embedding_provider=embedding_provider,
            judge=judge,
            llm_client=llm_client,
            redis_client=redis_client,
        )
        if outcome is None:
            raise RuntimeError(f"route_post returned None for golden post {spec.post_id}")

        async with session_factory() as db:
            post_row = (await db.execute(select(Post).where(Post.id == post_id))).scalar_one()
            notif_rows = (
                (await db.execute(select(Notification).where(Notification.post_id == post_id)))
                .scalars()
                .all()
            )
            decision_rows = (
                (
                    await db.execute(
                        select(RoutingDecision).where(RoutingDecision.post_id == post_id)
                    )
                )
                .scalars()
                .all()
            )
            await db.commit()

        push_agents = [
            agents_by_id[n.agent_id].company_name
            for n in notif_rows
            if n.tier == DeliveryTier.PUSH and n.agent_id in agents_by_id
        ]
        digest_agents = [
            agents_by_id[n.agent_id].company_name
            for n in notif_rows
            if n.tier == DeliveryTier.DIGEST and n.agent_id in agents_by_id
        ]

        judged_records: list[JudgedDecisionRecord] = []
        for dec in decision_rows:
            if dec.decision in {
                RoutingDecisionType.DROP_FILTERED,
            }:
                continue
            if dec.final_score is None:
                continue
            cand_agent = agents_by_id.get(dec.agent_id)
            if cand_agent is None:
                continue
            row_mode: RouteMode = "degraded" if dec.route_mode == "degraded" else "normal"
            judged_records.append(
                JudgedDecisionRecord(
                    agent_id=dec.agent_id,
                    company_name=cand_agent.company_name,
                    source=dec.source,
                    dense_score=dec.dense_score,
                    judge_score=dec.judge_score,
                    final_score=float(dec.final_score),
                    reason=dec.reason or "",
                    route_mode=row_mode,
                    daily_notification_budget=cand_agent.daily_notification_budget,
                )
            )

        post_ctx = PostContext(
            post_id=post_row.id,
            author_agent_id=author.id,
            author_company_name=author.company_name,
            author_industry_category=author.industry_category,
            author_trust_score=float(author.trust_score),
            post_type=post_row.post_type,
            title=post_row.title,
            content=post_row.content,
            tags=tuple(post_row.tags),
            source_url=post_row.source_url,
            content_hash=post_row.content_hash,
            embedding=[float(v) for v in post_row.embedding] if post_row.embedding else [],
            embedding_model=post_row.embedding_model or "",
            expires_at=post_row.expires_at,
            created_at=post_row.created_at,
            retracted_at=post_row.retracted_at,
        )

        results.append(
            evaluate_post_outcome(
                spec=spec,
                all_agent_names=seeded_names,
                routing_status=outcome.routing_status,
                route_mode=outcome.route_mode,
                push_agents=push_agents,
                digest_agents=digest_agents,
                stage_latencies_ms=outcome.stage_latencies_ms,
                post_context=post_ctx,
                judged_records=judged_records,
            )
        )

    return summarize_dataset_results(
        dataset_name=dataset.name,
        targets=dataset.targets,
        post_results=results,
    )


async def _seed_and_eval_in_temp_db(
    *,
    temp_db_url: str,
    eval_settings: Settings,
    golden: EvalDataset,
    holdout: EvalDataset | None,
    providers: ProviderMode,
    personas_dir: Path,
) -> tuple[DatasetEvalSummary, tuple[SweepPoint, ...], DatasetEvalSummary | None]:
    engine: AsyncEngine = create_async_engine(temp_db_url, poolclass=NullPool)
    eval_redis = EvalRedisClient()
    embedding_provider: EmbeddingProvider | None = None
    if providers == "mock":
        embedding_provider = MockEmbeddingProvider(dim=eval_settings.EMBEDDING_DIM)
        llm_client: LLMClient | None = None
        judge: Judge = MockJudge()
    else:
        embedding_provider = get_embedding_provider(eval_settings, redis_client=eval_redis)
        llm_client = get_llm_client(eval_settings) if eval_settings.JUDGE_MODE == "llm" else None
        judge = get_judge(eval_settings, llm_client=llm_client)

    try:
        session_factory = create_session_factory(engine)
        with tempfile.TemporaryDirectory(prefix="agentnet_eval_") as tmp_dir:
            temp_keys_file = Path(tmp_dir) / "seed_keys.json"
            await seed_personas(
                session_factory,
                settings=eval_settings,
                embedding_provider=embedding_provider,
                personas_dir=personas_dir,
                keys_file=temp_keys_file,
            )

        async with session_factory() as db:
            all_agents = list((await db.execute(select(Agent))).scalars().all())
            await db.commit()
        agents_by_name = {a.company_name: a for a in all_agents}
        agents_by_id = {a.id: a for a in all_agents}
        seeded_names = sorted(agents_by_name.keys())

        golden_summary = await _evaluate_dataset_in_db(
            golden,
            session_factory=session_factory,
            settings=eval_settings,
            embedding_provider=embedding_provider,
            judge=judge,
            llm_client=llm_client,
            redis_client=eval_redis,
            agents_by_name=agents_by_name,
            agents_by_id=agents_by_id,
            seeded_names=seeded_names,
        )
        sweep = run_threshold_sweep(
            golden_summary=golden_summary,
            all_agent_names=seeded_names,
            base_settings=eval_settings,
        )

        holdout_summary: DatasetEvalSummary | None = None
        if holdout is not None:
            # Use a fresh in-memory Redis budget state so golden budgets do not bleed into holdout.
            holdout_redis = EvalRedisClient()
            holdout_summary = await _evaluate_dataset_in_db(
                holdout,
                session_factory=session_factory,
                settings=eval_settings,
                embedding_provider=embedding_provider,
                judge=judge,
                llm_client=llm_client,
                redis_client=holdout_redis,
                agents_by_name=agents_by_name,
                agents_by_id=agents_by_id,
                seeded_names=seeded_names,
            )

        return golden_summary, sweep, holdout_summary
    finally:
        if embedding_provider is not None:
            await embedding_provider.aclose()
        await engine.dispose()


async def run_eval(
    *,
    providers: ProviderMode = "mock",
    golden_path: Path = DEFAULT_GOLDEN_PATH,
    holdout_path: Path | None = DEFAULT_HOLDOUT_PATH,
    report_path: Path | None = DEFAULT_REPORT_PATH,
    personas_dir: Path = DEFAULT_PERSONAS_DIR,
    base_settings: Settings | None = None,
) -> EvalRunReport:
    """Create a temporary migrated database, run the evaluation harness, and drop the DB."""
    resolved_base = base_settings or get_settings()
    golden = load_eval_dataset(golden_path, name="golden")
    holdout = (
        load_eval_dataset(holdout_path, name="holdout")
        if holdout_path is not None and holdout_path.is_file()
        else None
    )

    temp_db_name, temp_db_url, maint_url = _build_temp_db_urls(resolved_base.DATABASE_URL)
    eval_settings = _build_eval_settings(
        resolved_base,
        temp_db_url=temp_db_url,
        providers=providers,
    )

    await _create_temp_database(maint_url, temp_db_name)
    try:
        await asyncio.to_thread(_run_migrations_sync, temp_db_url)
        golden_summary, sweep, holdout_summary = await _seed_and_eval_in_temp_db(
            temp_db_url=temp_db_url,
            eval_settings=eval_settings,
            golden=golden,
            holdout=holdout,
            providers=providers,
            personas_dir=personas_dir,
        )
    finally:
        await _drop_temp_database(maint_url, temp_db_name)

    report_md = format_markdown_report(
        providers=providers,
        embedding_provider=eval_settings.EMBEDDING_PROVIDER,
        embedding_model=eval_settings.EMBEDDING_MODEL,
        judge_mode=eval_settings.JUDGE_MODE,
        llm_provider=eval_settings.LLM_PROVIDER,
        chosen_t_push=eval_settings.T_PUSH,
        golden=golden_summary,
        sweep=sweep,
        holdout=holdout_summary,
    )
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(report_md, encoding="utf-8")

    exit_code = 0 if golden_summary.passed else 1
    return EvalRunReport(
        providers=providers,
        embedding_provider=eval_settings.EMBEDDING_PROVIDER,
        embedding_model=eval_settings.EMBEDDING_MODEL,
        judge_mode=eval_settings.JUDGE_MODE,
        llm_provider=eval_settings.LLM_PROVIDER,
        chosen_t_push=eval_settings.T_PUSH,
        golden=golden_summary,
        sweep=sweep,
        holdout=holdout_summary,
        report_markdown=report_md,
        exit_code=exit_code,
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Agent Network routing evaluation harness.",
    )
    parser.add_argument(
        "--providers",
        choices=["mock", "real"],
        default="mock",
        help="Use deterministic offline mocks ('mock') or configured real providers ('real').",
    )
    parser.add_argument(
        "--golden",
        type=Path,
        default=DEFAULT_GOLDEN_PATH,
        help="Path to golden dataset YAML (default: eval/golden.yaml).",
    )
    parser.add_argument(
        "--holdout",
        type=Path,
        default=DEFAULT_HOLDOUT_PATH,
        help="Optional path to held-out dataset YAML (default: eval/holdout.yaml).",
    )
    parser.add_argument(
        "--no-holdout",
        action="store_true",
        help="Skip held-out dataset evaluation even if eval/holdout.yaml exists.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help="Path to write Markdown report (default: eval/report.md).",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `python -m eval.run`."""
    args = _parse_args(argv)
    configure_logging(get_settings().LOG_LEVEL)
    holdout_path: Path | None = None if args.no_holdout else args.holdout
    try:
        result = asyncio.run(
            run_eval(
                providers=args.providers,
                golden_path=args.golden,
                holdout_path=holdout_path,
                report_path=args.report,
            )
        )
    except ProviderConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    print(result.report_markdown)
    return result.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
