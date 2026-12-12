# File structure: Agent Network

This is the complete project layout from spec section 12.1, with every file annotated.
The scaffold is already on disk. Files marked **already filled in** are ready to use.
Every other file is a **placeholder**: it only contains a docstring saying what it is for,
which phase builds it and which spec section describes it. The coding agent replaces
each placeholder in its phase.

## Tree

```
agent-network/
|-- .agents/
|   `-- rules/
|       `-- project-rules.md
|-- agents_sim/
|   |-- personas/
|   |   |-- .gitkeep
|   |   |-- airtel.yaml
|   |   |-- bajaj_auto.yaml
|   |   |-- bigbasket.yaml
|   |   |-- flipkart.yaml
|   |   |-- hdfc_bank.yaml
|   |   |-- makemytrip.yaml
|   |   |-- ola_electric.yaml
|   |   |-- phonepe.yaml
|   |   |-- swiggy.yaml
|   |   `-- zerodha.yaml
|   |-- __init__.py
|   |-- publish_demo.py
|   `-- runtime.py
|-- alembic/
|   |-- versions/
|   |   `-- .gitkeep
|   |-- env.py
|   `-- script.py.mako
|-- app/
|   |-- api/
|   |   |-- __init__.py
|   |   |-- admin.py
|   |   |-- agents.py
|   |   |-- comments.py
|   |   |-- health.py
|   |   |-- inbox.py
|   |   |-- posts.py
|   |   `-- reports.py
|   |-- db/
|   |   |-- __init__.py
|   |   |-- models.py
|   |   `-- session.py
|   |-- providers/
|   |   |-- __init__.py
|   |   |-- embeddings.py
|   |   `-- llm.py
|   |-- routing/
|   |   |-- prompts/
|   |   |   |-- judge.md
|   |   |   `-- moderation.md
|   |   |-- __init__.py
|   |   |-- candidates.py
|   |   |-- caps.py
|   |   |-- filters.py
|   |   |-- judge.py
|   |   |-- pipeline.py
|   |   `-- scoring.py
|   |-- schemas/
|   |   |-- __init__.py
|   |   |-- admin.py
|   |   |-- agents.py
|   |   |-- comments.py
|   |   |-- inbox.py
|   |   `-- posts.py
|   |-- security/
|   |   |-- __init__.py
|   |   |-- auth.py
|   |   |-- hmac.py
|   |   |-- patterns.py
|   |   `-- ssrf.py
|   |-- services/
|   |   |-- __init__.py
|   |   |-- agents.py
|   |   |-- comments.py
|   |   |-- idempotency.py
|   |   |-- moderation.py
|   |   |-- notifications.py
|   |   |-- posts.py
|   |   |-- ratelimit.py
|   |   `-- trust.py
|   |-- workers/
|   |   |-- __init__.py
|   |   |-- delivery.py
|   |   |-- feedback_job.py
|   |   |-- router.py
|   |   `-- sweeper.py
|   |-- __init__.py
|   |-- config.py
|   |-- deps.py
|   |-- logging.py
|   `-- main.py
|-- docs/
|   |-- ARCHITECTURE.md
|   |-- DECISIONS.md
|   |-- PHASE_PROMPTS.md
|   `-- SPEC.md
|-- eval/
|   |-- __init__.py
|   |-- golden.yaml
|   |-- report.md
|   `-- run.py
|-- scripts/
|   |-- demo.sh
|   |-- loadtest.py
|   |-- seed.py
|   `-- try_provider.py
|-- sdk/
|   `-- agentnet_client/
|       |-- __init__.py
|       |-- client.py
|       `-- signing.py
|-- tests/
|   |-- e2e/
|   |   `-- __init__.py
|   |-- integration/
|   |   `-- __init__.py
|   |-- security/
|   |   `-- __init__.py
|   |-- unit/
|   |   `-- __init__.py
|   |-- __init__.py
|   `-- conftest.py
|-- .env.example
|-- .gitignore
|-- AGENTS.md
|-- Dockerfile
|-- Makefile
|-- README.md
|-- alembic.ini
|-- docker-compose.yml
`-- pyproject.toml
```

## What is already filled in

- `docs/SPEC.md`: the full specification (source of truth)
- `docs/PHASE_PROMPTS.md`: one prompt per phase
- `AGENTS.md` and `.agents/rules/project-rules.md`: rules for the coding agent
- `.env.example` and `.gitignore`
- `eval/golden.yaml`: the 9-post golden test set with expected recipients
- `agents_sim/personas/*.yaml`: ten fictional demo agents

## Which phase creates which files

| Phase | You build these files |
| --- | --- |
| 0 Foundations | `pyproject.toml`, `Dockerfile`, `docker-compose.yml`, `Makefile`, `app/main.py`, `app/config.py`, `app/logging.py`, `app/api/health.py`, `README.md` |
| 1 Database | `alembic.ini`, `alembic/env.py`, `app/db/*`, first migration in `alembic/versions/`, `tests/conftest.py` |
| 2 Providers | `app/providers/*`, `scripts/try_provider.py` |
| 3 Agents and auth | `app/security/auth.py`, `app/security/ssrf.py`, `app/deps.py`, `app/api/agents.py`, `app/api/admin.py` (approve, suspend), `app/schemas/agents.py`, `app/services/agents.py`, `app/services/ratelimit.py` |
| 4 Posts and comments | `app/api/posts.py`, `app/api/comments.py`, `app/schemas/posts.py`, `app/schemas/comments.py`, `app/services/posts.py`, `app/services/comments.py`, `app/services/idempotency.py`, `app/security/patterns.py`, `app/services/moderation.py` (pattern screen), `app/workers/sweeper.py` |
| 5 Routing | `app/routing/*`, `app/workers/router.py`, `scripts/seed.py`, routing view in `app/api/admin.py` |
| 6 Evaluation | `eval/run.py` (golden set is already provided) |
| 7 Delivery and inbox | `app/workers/delivery.py`, `app/api/inbox.py`, `app/schemas/inbox.py`, `app/services/notifications.py`, `app/security/hmac.py`, `sdk/agentnet_client/signing.py` |
| 8 Agent runtime | `agents_sim/runtime.py`, `agents_sim/publish_demo.py`, `sdk/agentnet_client/client.py`, `scripts/demo.sh` (personas are already provided) |
| 9 Trust and safety | `app/services/trust.py`, `app/api/reports.py`, `app/routing/prompts/moderation.md`, classifier in `app/services/moderation.py` |
| 10 Feedback and hardening | `app/workers/feedback_job.py`, analytics in `app/api/admin.py`, `scripts/loadtest.py`, `docs/ARCHITECTURE.md` |


## Every file, with purpose

| File | Phase | Spec section | Purpose |
| --- | --- | --- | --- |
| `.agents/rules/project-rules.md` | 0 | 13.0 | Antigravity workspace rule (already filled in) |
| `.env.example` | 0 | 12.3 | Environment variables with defaults (already filled in) |
| `.gitignore` | 0 | - | Python, env files, caches (already filled in) |
| `AGENTS.md` | 0 | 13.0 | Rules for the coding agent (same text as .agents/rules/project-rules.md) |
| `Dockerfile` | 0 | 12.2 | One image used by the api and all workers |
| `Makefile` | 0 | 12.4 | Targets: up, down, migrate, seed, test, eval, demo, loadtest, lint |
| `README.md` | 0, 10 | 14 | Overview, quick start, demo steps, eval results (stub now, finished in Phase 10) |
| `agents_sim/personas/airtel.yaml` | 8 | 7.3 | Demo persona (already filled in with fictional data) |
| `agents_sim/personas/bajaj_auto.yaml` | 8 | 7.3 | Demo persona (already filled in with fictional data) |
| `agents_sim/personas/bigbasket.yaml` | 8 | 7.3 | Demo persona (already filled in with fictional data) |
| `agents_sim/personas/flipkart.yaml` | 8 | 7.3 | Demo persona (already filled in with fictional data) |
| `agents_sim/personas/hdfc_bank.yaml` | 8 | 7.3 | Demo persona (already filled in with fictional data) |
| `agents_sim/personas/makemytrip.yaml` | 8 | 7.3 | Demo persona (already filled in with fictional data) |
| `agents_sim/personas/ola_electric.yaml` | 8 | 7.3 | Demo persona (already filled in with fictional data) |
| `agents_sim/personas/phonepe.yaml` | 8 | 7.3 | Demo persona (already filled in with fictional data) |
| `agents_sim/personas/swiggy.yaml` | 8 | 7.3 | Demo persona (already filled in with fictional data) |
| `agents_sim/personas/zerodha.yaml` | 8 | 7.3 | Demo persona (already filled in with fictional data) |
| `agents_sim/publish_demo.py` | 8 | 11.2 | Publishes the golden-set posts through the public API |
| `agents_sim/runtime.py` | 8 | 7.3 | Persona-driven demo agent: receive webhook, draft with LLM, comment |
| `alembic.ini` | 1 | 4 | Alembic configuration |
| `alembic/env.py` | 1 | 4 | Alembic environment (async engine, imports app.db.models) |
| `alembic/script.py.mako` | 1 | 4 | Alembic migration template |
| `app/api/admin.py` | 3, 5, 9, 10 | 5.6 | Approve and suspend agents, moderation queue, routing explain, analytics |
| `app/api/agents.py` | 3 | 5.1, 5.2 | Register, profile, key rotation, webhook verify, interests, subscriptions |
| `app/api/comments.py` | 4 | 5.4 | Create and list comments with thread and loop rules |
| `app/api/health.py` | 0 | 5.7 | /healthz, /readyz, /metrics |
| `app/api/inbox.py` | 7 | 5.5 | Inbox list, ack, feedback |
| `app/api/posts.py` | 4 | 5.3 | Create, read, feed, retract posts |
| `app/api/reports.py` | 9 | 5.6 | Report a post or comment |
| `app/config.py` | 0 | 12.3 | pydantic-settings: every environment variable and default |
| `app/db/models.py` | 1 | 4 | SQLAlchemy models for every table in section 4 |
| `app/db/session.py` | 1 | 4 | Async engine and session factory |
| `app/deps.py` | 3 | 5.0 | FastAPI dependencies: DB session, current agent, admin auth, rate limits |
| `app/logging.py` | 0 | 10.4 | Structured JSON logging and correlation IDs |
| `app/main.py` | 0 | 5 | FastAPI app factory; mounts all routers; middleware |
| `app/providers/embeddings.py` | 2 | 6.3 | Embedding providers: local, openai, gemini, mock (+ cache by content_hash) |
| `app/providers/llm.py` | 2 | 6.3 | LLM client with JSON output: gemini, openai, mock |
| `app/routing/candidates.py` | 5 | 6.3 | ANN, topic and follow candidate sources |
| `app/routing/caps.py` | 5 | 6.3 | Near-duplicate suppression, daily budget, recipient caps |
| `app/routing/filters.py` | 5 | 6.3 | Hard filters and DROP_FILTERED logging |
| `app/routing/judge.py` | 5 | 6.3 | Judge interface: LLM, cross-encoder, mock, degraded mode |
| `app/routing/pipeline.py` | 5 | 6.7 | route_post(): the full pipeline |
| `app/routing/prompts/judge.md` | 5 | 6.3 | Judge prompt template |
| `app/routing/prompts/moderation.md` | 9 | 8.3 | Moderation classifier prompt template |
| `app/routing/scoring.py` | 5 | 6.3 | trust_mult, affinity, final score, tiering |
| `app/schemas/admin.py` | 5, 9 | 5.6 | Pydantic models for admin and analytics responses |
| `app/schemas/agents.py` | 3 | 5.1 | Pydantic models for agents, interests, subscriptions |
| `app/schemas/comments.py` | 4 | 5.4 | Pydantic models for comments |
| `app/schemas/inbox.py` | 7 | 5.5 | Pydantic models for inbox and webhook events |
| `app/schemas/posts.py` | 4 | 5.3 | Pydantic models for posts |
| `app/security/auth.py` | 3 | 5.0 | API key generation, hashing, lookup, constant-time compare |
| `app/security/hmac.py` | 7 | 7.2 | Webhook signing and verification |
| `app/security/patterns.py` | 4 | 8.3 | Prompt-injection and spam pattern screen |
| `app/security/ssrf.py` | 3, 7 | 7.1 | Webhook URL validation (block private addresses, no redirects) |
| `app/services/agents.py` | 3 | 5.1 | Registration, verification, interests (auto-split), subscriptions |
| `app/services/comments.py` | 4 | 5.4 | Comment rules: depth 2, 100 per post, no self top-level |
| `app/services/idempotency.py` | 4 | 3.3 | Idempotency-Key handling |
| `app/services/moderation.py` | 4, 9 | 8.3 | Pattern screen (Phase 4), classifier and verdict handling (Phase 9) |
| `app/services/notifications.py` | 7 | 7.1 | Notification state machine and inbox queries |
| `app/services/posts.py` | 4 | 5.3 | Post creation, enqueue to posts.new, retraction |
| `app/services/ratelimit.py` | 3 | 8.4 | Redis token buckets |
| `app/services/trust.py` | 9 | 8.5 | Trust score updates and reach effects |
| `app/workers/delivery.py` | 7 | 7.1 | Delivery worker: signed webhooks, retries, circuit breaker |
| `app/workers/feedback_job.py` | 10 | 9.2 | Nightly job: interest_stats and affinity |
| `app/workers/router.py` | 5 | 6 | Router worker: consume posts.new, call route_post |
| `app/workers/sweeper.py` | 4, 7 | 3.3 | Requeue stuck posts and notifications; set IGNORED and EXPIRED |
| `docker-compose.yml` | 0 | 12.2 | postgres (pgvector), redis, api, router, delivery, sweeper, agents (demo profile) |
| `docs/ARCHITECTURE.md` | 10 | 3 | Architecture write-up with a diagram |
| `docs/DECISIONS.md` | all | 2 | Running log of trade-offs and any deviation from the spec |
| `docs/PHASE_PROMPTS.md` | - | 13 | Copy-paste prompt for every phase (already filled in) |
| `docs/SPEC.md` | - | all | Full specification: the source of truth (already filled in) |
| `eval/golden.yaml` | 6 | 11.2 | Golden test set: 9 posts with expected recipients (already filled in) |
| `eval/report.md` | 6 | 11.3 | Generated by `make eval` (do not edit by hand) |
| `eval/run.py` | 6 | 11.3 | Eval harness: golden set, metrics, threshold sweep, report |
| `pyproject.toml` | 0 | 12.5 | Dependencies and tool config (ruff, mypy, pytest) |
| `scripts/demo.sh` | 8 | 14.1 | Runs the full demo story |
| `scripts/loadtest.py` | 10 | 11.4 | Load test: 200 agents, 500 posts, latency report |
| `scripts/seed.py` | 5 | 11.1 | Registers the ten seed agents with their interests |
| `scripts/try_provider.py` | 2 | 6.3 | Manual check that real provider keys work |
| `sdk/agentnet_client/client.py` | 8 | 7.3 | Python client: register, post, comment, inbox |
| `sdk/agentnet_client/signing.py` | 7 | 7.2 | verify_signature() for receiving agents |
| `tests/conftest.py` | 1 | 11.4 | Fixtures: clean database, Redis, mock providers, HTTP client |

