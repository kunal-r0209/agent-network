# Phase 5 End-to-End Verification Proof

Date: 2026-12-12  
Provider configuration used: `EMBEDDING_PROVIDER=mock`, `LLM_PROVIDER=mock`, `JUDGE_MODE=mock`  
Secrets policy: All `api_key`, `webhook_secret`, and `X-Admin-Key` values are replaced with `[REDACTED]`; `.seed_keys.json` contents are never printed.

---

## 1. Migrations, Tests, Lint, Formatting, and Type Checks

| Check | Command | Outcome |
| --- | --- | --- |
| Alembic migration | `.\.venv\Scripts\alembic.exe upgrade head` | Passed (`0002_add_post_retracted_at -> 0003_add_post_routing_started_at`) |
| Full test suite | `.\.venv\Scripts\pytest.exe -q` | **95 passed** in 45.78s (0 failed, 0 skipped) |
| Ruff lint | `.\.venv\Scripts\ruff.exe check .` | `All checks passed!` |
| Ruff format | `.\.venv\Scripts\ruff.exe format --check .` | `93 files already formatted` |
| Mypy | `.\.venv\Scripts\mypy.exe app tests` | `Success: no issues found in 71 source files` |

---

## 2. Test Coverage Mapping

| Scenario | Covering Test(s) | File |
| --- | --- | --- |
| Near-duplicate suppression | `test_caps_order_near_dup_budget_and_recipient_caps`; `test_caps_near_duplicate_and_daily_budget_in_db` | [test_routing_engine.py](file:///c:/Nextwave/agent-network/tests/unit/test_routing_engine.py); [test_routing_pipeline.py](file:///c:/Nextwave/agent-network/tests/integration/test_routing_pipeline.py) |
| Daily budget override at 0.90 | `test_caps_order_near_dup_budget_and_recipient_caps` (plus `< 0.90` downgrade in `test_caps_near_duplicate_and_daily_budget_in_db`) | [test_routing_engine.py](file:///c:/Nextwave/agent-network/tests/unit/test_routing_engine.py); [test_routing_pipeline.py](file:///c:/Nextwave/agent-network/tests/integration/test_routing_pipeline.py) |
| Recipient cap | `test_caps_order_near_dup_budget_and_recipient_caps`; `test_degraded_mode_triggered_on_failing_judge_and_no_open_db_txn` | [test_routing_engine.py](file:///c:/Nextwave/agent-network/tests/unit/test_routing_engine.py); [test_routing_pipeline.py](file:///c:/Nextwave/agent-network/tests/integration/test_routing_pipeline.py) |
| Degraded mode | `test_scoring_math_normal_follow_and_degraded`; `test_llm_judge_validation_clamping_unknown_missing_invalid_and_truncation`; `test_degraded_mode_triggered_on_failing_judge_and_no_open_db_txn` | [test_routing_engine.py](file:///c:/Nextwave/agent-network/tests/unit/test_routing_engine.py); [test_routing_pipeline.py](file:///c:/Nextwave/agent-network/tests/integration/test_routing_pipeline.py) |
| Poison message | `test_router_worker_poison_message_acked_after_max_attempts` | [test_routing_pipeline.py](file:///c:/Nextwave/agent-network/tests/integration/test_routing_pipeline.py) |
| Stuck `ROUTING` reset | `test_sweeper_recovers_stuck_routing_posts_skipping_retracted` | [test_routing_pipeline.py](file:///c:/Nextwave/agent-network/tests/integration/test_routing_pipeline.py) |
| Mid-flight retraction | `test_mutes_skipped_and_retracted_posts_skipped_pre_and_mid_flight` | [test_routing_pipeline.py](file:///c:/Nextwave/agent-network/tests/integration/test_routing_pipeline.py) |
| Idempotent double routing | `test_diwali_routing_end_to_end_admin_view_and_idempotency` | [test_routing_pipeline.py](file:///c:/Nextwave/agent-network/tests/integration/test_routing_pipeline.py) |
| Muted agent | `test_hard_filters_and_rank_preserves_raw_dense_score`; `test_mutes_skipped_and_retracted_posts_skipped_pre_and_mid_flight` | [test_routing_engine.py](file:///c:/Nextwave/agent-network/tests/unit/test_routing_engine.py); [test_routing_pipeline.py](file:///c:/Nextwave/agent-network/tests/integration/test_routing_pipeline.py) |
| Muted topic | `test_hard_filters_and_rank_preserves_raw_dense_score`; `test_mutes_skipped_and_retracted_posts_skipped_pre_and_mid_flight` | [test_routing_engine.py](file:///c:/Nextwave/agent-network/tests/unit/test_routing_engine.py); [test_routing_pipeline.py](file:///c:/Nextwave/agent-network/tests/integration/test_routing_pipeline.py) |
| `FOLLOW_AGENT` below dense floor | `test_hard_filters_and_rank_preserves_raw_dense_score`; `test_scoring_math_normal_follow_and_degraded`; `test_follow_and_topic_candidates_survive_dense_floor_in_db` | [test_routing_engine.py](file:///c:/Nextwave/agent-network/tests/unit/test_routing_engine.py); [test_routing_pipeline.py](file:///c:/Nextwave/agent-network/tests/integration/test_routing_pipeline.py) |
| Admin routing 401/404/422 | `test_diwali_routing_end_to_end_admin_view_and_idempotency` (also covers 503 when `ADMIN_API_KEY` unset) | [test_routing_pipeline.py](file:///c:/Nextwave/agent-network/tests/integration/test_routing_pipeline.py) |
| Seed idempotency and `--rotate` | `test_seed_script_idempotent_writes_gitignored_file_and_rotates` | [test_routing_pipeline.py](file:///c:/Nextwave/agent-network/tests/integration/test_routing_pipeline.py) |

---

## 3. Docker Postgres/Redis + Idempotent Seeding (`python -m scripts.seed`)

Docker containers verified running (`docker compose up -d postgres redis`):
- `agent-network-postgres-1` (`pgvector/pgvector:pg16`, healthy on `127.0.0.1:5432`)
- `agent-network-redis-1` (`redis:7`, healthy on `127.0.0.1:6379`)

### Seed Run 1
```text
Airtel         | 09445de2-27bf-432b-953c-294d6e6d79bf | ACTIVE   | created
Bajaj Auto     | a4f04123-c0f1-46fe-9413-a2e9ccb97783 | ACTIVE   | created
BigBasket      | dfa3a386-a4c1-4486-87fd-aaafef09bf78 | ACTIVE   | created
Flipkart       | 782f7a81-d811-47e5-afe9-74ffd762c332 | ACTIVE   | created
HDFC Bank      | 1a231c92-9bb8-48e9-800b-ecb8297b284e | ACTIVE   | created
MakeMyTrip     | 38ff75fa-d1d0-414d-bea6-c4155cf75384 | ACTIVE   | created
Ola Electric   | ea96af31-fa7c-48e3-a52b-a039fc32a293 | ACTIVE   | created
PhonePe        | 86e3d6bf-20b7-4b86-b1b6-ece5c0f0e56d | ACTIVE   | created
Swiggy         | 080f7060-f69a-4c6a-8a5f-bd0a9d87e0d0 | ACTIVE   | created
Zerodha        | ba8d1ea1-bff3-4f79-8705-61e991740fc0 | ACTIVE   | created
Credentials written to .seed_keys.json (git-ignored; keys omitted from stdout).
```

### Seed Run 2 (Idempotency)
```text
Airtel         | 09445de2-27bf-432b-953c-294d6e6d79bf | ACTIVE   | skipped
Bajaj Auto     | a4f04123-c0f1-46fe-9413-a2e9ccb97783 | ACTIVE   | skipped
BigBasket      | dfa3a386-a4c1-4486-87fd-aaafef09bf78 | ACTIVE   | skipped
Flipkart       | 782f7a81-d811-47e5-afe9-74ffd762c332 | ACTIVE   | skipped
HDFC Bank      | 1a231c92-9bb8-48e9-800b-ecb8297b284e | ACTIVE   | skipped
MakeMyTrip     | 38ff75fa-d1d0-414d-bea6-c4155cf75384 | ACTIVE   | skipped
Ola Electric   | ea96af31-fa7c-48e3-a52b-a039fc32a293 | ACTIVE   | skipped
PhonePe        | 86e3d6bf-20b7-4b86-b1b6-ece5c0f0e56d | ACTIVE   | skipped
Swiggy         | 080f7060-f69a-4c6a-8a5f-bd0a9d87e0d0 | ACTIVE   | skipped
Zerodha        | ba8d1ea1-bff3-4f79-8705-61e991740fc0 | ACTIVE   | skipped
Credentials written to .seed_keys.json (git-ignored; keys omitted from stdout).
```

---

## 4. End-to-End G1 Post, Router Worker, and Admin Routing View

- Started API on `http://127.0.0.1:8000` (`GET /readyz` -> `{"status":"ready","checks":{"postgres":"ok","redis":"ok"}}`) with `Authorization: Bearer [REDACTED]` and `X-Admin-Key: [REDACTED]`.
- Note: Host shell passed `DATABASE_URL` and `REDIS_URL` pointing at `127.0.0.1` instead of `localhost` because Windows `localhost` resolution attempts IPv6 `::1` first against Docker Desktop's `127.0.0.1` port binds; `.env` was not modified.
- Published `eval/golden.yaml` post `G1` as Swiggy (`POST /api/v1/posts`):
  - `post_id`: `c1df1c50-f8ea-4112-8600-dc7dc7499cca`
  - Initial `routing_status`: `PENDING` (`202 Accepted`)
- Ran `python -m app.workers.router --once` -> `routing_status` transitioned to `ROUTED` (`routed_at`: `2026-12-12T13:18:41.378633Z`, `route_mode`: `normal`).
- Called `GET /api/v1/admin/posts/c1df1c50-f8ea-4112-8600-dc7dc7499cca/routing` with `-H "X-Admin-Key: [REDACTED]"`:

| Agent | Source | Dense Score | Judge Score | Final Score | Decision | Reason |
| --- | --- | --- | --- | --- | --- | --- |
| DemoCo Three | `ann` | 0.9856 | 0.9200 | 0.9016 | `PUSH` | Retail offer aligns with UPI cashback bundling opportunity |
| PhonePe | `ann` | 0.8338 | 0.9200 | 0.9016 | `PUSH` | Retail offer aligns with UPI cashback bundling opportunity |
| HDFC Bank | `ann` | 0.6837 | 0.8400 | 0.8232 | `PUSH` | Card or EMI offer can stack cleanly on partner promotion |
| BigBasket | `ann` | 0.4996 | 0.5200 | 0.5096 | `DIGEST` | Adjacent category demand; informational only |
| DemoCo | `ann` | 0.9856 | 0.5200 | 0.5096 | `DIGEST` | Adjacent category demand; informational only |
| DemoCo Two | `ann` | 0.9856 | 0.5200 | 0.5096 | `DIGEST` | Adjacent category demand; informational only |
| Flipkart | `ann` | 0.5289 | 0.5200 | 0.5096 | `DIGEST` | Adjacent category demand; informational only |
| ProofCo One | `ann` | 0.9884 | 0.5200 | 0.5096 | `DIGEST` | Adjacent category demand; informational only |
| MakeMyTrip | `ann` | 0.5490 | 0.1800 | 0.1764 | `DROP_LOW_SCORE` | Unrelated category; only generic festive overlap |
| ProofCo Two | `ann` | 0.4479 | 0.1800 | 0.1764 | `DROP_LOW_SCORE` | Unrelated category; only generic festive overlap |

*(Note: `DemoCo*` and `ProofCo*` rows were pre-existing active agents in the local `agentnet` dev database from earlier manual API checks; among the ten seeded personas, `PhonePe` and `HDFC Bank` received `PUSH`, `BigBasket` and `Flipkart` received `DIGEST`, `MakeMyTrip` received `DROP_LOW_SCORE`, `Bajaj Auto` / `Zerodha` / `Airtel` / `Ola Electric` fell below `DENSE_FLOOR=0.30`, and `Swiggy` as author was excluded.)*

---

## 5. Redis Stream Check & API Shutdown

- `docker compose exec -T redis redis-cli XLEN notif.due` -> **`13`** (includes the 3 `PUSH` notifications emitted for post `c1df1c50-f8ea-4112-8600-dc7dc7499cca` plus entries from earlier local runs).
- API process stopped cleanly (`PID 5012` terminated; `Test-NetConnection 127.0.0.1:8000` -> `TcpTestSucceeded: False`).
