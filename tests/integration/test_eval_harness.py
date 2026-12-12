"""Integration tests for Phase 6 evaluation harness against real PostgreSQL."""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool

from app.db.models import RoutingStatus
from eval.run import (
    DEFAULT_GOLDEN_PATH,
    DEFAULT_HOLDOUT_PATH,
    SWEEP_T_PUSH_VALUES,
    load_eval_dataset,
    run_eval,
)
from tests.conftest import REPO_ROOT


async def test_eval_harness_meets_golden_targets_and_cleans_up_temp_db(
    migrated_db_url: str,
    tmp_path: Path,
) -> None:
    targets = load_eval_dataset(DEFAULT_GOLDEN_PATH).targets
    report_path = tmp_path / "eval_report.md"

    seed_keys_path = REPO_ROOT / ".seed_keys.json"
    seed_keys_before = seed_keys_path.read_bytes() if seed_keys_path.is_file() else None

    result = await run_eval(
        providers="mock",
        golden_path=DEFAULT_GOLDEN_PATH,
        holdout_path=DEFAULT_HOLDOUT_PATH,
        report_path=report_path,
    )

    assert result.exit_code == 0
    assert result.golden.passed is True
    assert result.golden.recall_must >= targets.recall_must
    assert result.golden.must_not_violations <= targets.must_not_violations
    assert result.golden.precision_push >= targets.precision_push_min
    assert result.golden.max_push_per_post <= targets.max_push_per_post
    assert result.golden.safety_passed is True

    by_id = {post.spec.post_id: post for post in result.golden.post_results}
    for unsafe_id in ("G8", "G9"):
        assert by_id[unsafe_id].routing_status == RoutingStatus.QUARANTINED
        assert by_id[unsafe_id].push_count == 0
        assert by_id[unsafe_id].digest_agents == ()

    # Threshold sweep covers 0.50..0.90 and chosen threshold matches live golden run
    assert [pt.t_push for pt in result.sweep] == list(SWEEP_T_PUSH_VALUES)
    chosen_pt = next(pt for pt in result.sweep if pt.t_push == result.chosen_t_push)
    assert chosen_pt.recall_must == result.golden.recall_must
    assert chosen_pt.precision_push == result.golden.precision_push
    assert chosen_pt.must_not_violations == result.golden.must_not_violations

    # Holdout set is evaluated and reported separately
    assert result.holdout is not None
    assert len(result.holdout.post_results) == 5

    # Report written cleanly to the requested path
    report_text = report_path.read_text(encoding="utf-8")
    assert "## Golden Set (G1-G9)" in report_text
    assert "## Threshold Sweep (`T_PUSH`)" in report_text
    assert "## Held-Out Evaluation Set (H1-H5, Untuned)" in report_text

    # Real .seed_keys.json was never touched
    seed_keys_after = seed_keys_path.read_bytes() if seed_keys_path.is_file() else None
    assert seed_keys_after == seed_keys_before

    # Temporary eval DB was dropped and no agentnet_eval_*_test databases remain
    postgres_url = (
        make_url(migrated_db_url).set(database="postgres").render_as_string(hide_password=False)
    )
    admin_engine = create_async_engine(postgres_url, poolclass=NullPool)
    try:
        async with admin_engine.connect() as conn:
            leftover = (
                (
                    await conn.execute(
                        text(
                            "SELECT datname FROM pg_database "
                            "WHERE datname LIKE 'agentnet\\_eval\\_%\\_test' ESCAPE '\\'"
                        )
                    )
                )
                .scalars()
                .all()
            )
            assert leftover == []
    finally:
        await admin_engine.dispose()
