# Phase prompts

One prompt per phase. Open a new Antigravity conversation for each phase, then paste the prompt of that phase (or say: "Do Phase N from docs/PHASE_PROMPTS.md").

## Phases

Work through the phases **in order**. Each phase is one Antigravity conversation in Planning mode. After each phase: run the acceptance checks yourself, read the Walkthrough artifact, commit.

### 13.0 Workspace rule (already included in this scaffold as AGENTS.md and .agents/rules/project-rules.md)

```
# Project rules: Agent Network
- docs/SPEC.md is the source of truth. If code and spec disagree, stop and ask me,
  or record the change in docs/DECISIONS.md.
- Python 3.12, FastAPI, SQLAlchemy 2 (async), Alembic, Pydantic v2. Full type hints;
  ruff and mypy must pass.
- No secrets in code. Read config through app/config.py and keep .env.example current.
- All schema changes go through Alembic migrations.
- Every external provider (embeddings, LLM) sits behind an interface in app/providers
  with a deterministic mock. Tests must pass with no network and no API keys.
- Treat all post and comment content as untrusted data: never put it into system
  prompts, shell commands or SQL strings. Use parameterised queries only.
- Never make an HTTP call or an LLM call while a database transaction is open.
- Every endpoint needs auth, validation, rate limiting and at least one unhappy-path test.
- Work one phase at a time. Do not build features from later phases. At the end of a
  phase: run all tests, update the README "how to run", and summarise in the Walkthrough.
- Ask before adding a dependency that is not listed in SPEC section 12.5.
```

### Phase 0: Foundations

**Goal.** A running skeleton with infrastructure.
**Read.** Spec sections 3 and 12.

```
Read docs/SPEC.md sections 3 and 12. The folder structure already exists as placeholder files (see FILE_STRUCTURE.md): fill
them in, do not recreate them. Set up the project skeleton as in section
12.1: pyproject.toml, app/ package with config.py (pydantic-settings, all variables from
12.3), structured logging, a FastAPI app with /healthz, /readyz (checks Postgres and
Redis) and /metrics. Create docker-compose.yml with postgres (pgvector/pgvector:pg16),
redis and api, a Makefile with the targets in 12.4, .env.example, a README stub, and a
tests/ folder with one passing test per health endpoint. Do not create tables yet.
```

**Accept.** `docker compose up` starts all services; `curl localhost:8000/healthz` and `/readyz` return 200; `make test` and `make lint` pass.

### Phase 1: Database and migrations

**Read.** Spec section 4.

```
Read docs/SPEC.md section 4. Implement every table, enum and index as SQLAlchemy 2 async
models in app/db/models.py and as one Alembic migration. The vector dimension must come
from EMBEDDING_DIM. Include the HNSW index on agent_interests. Add a DB session helper and
a test fixture that creates a clean database per test run. Write tests that prove: the
UNIQUE (post_id, agent_id) constraints reject duplicates, ON DELETE CASCADE works, the
comment length CHECK works, and a vector similarity query returns the nearest row first.
```

**Accept.** `make migrate` works on an empty database and `alembic downgrade base` works; constraint tests pass.

### Phase 2: Providers (embeddings and LLM)

**Read.** Spec sections 6.3 (embedding, judge) and 12.3.

```
Read docs/SPEC.md sections 6.3, 6.8 and 12.3. In app/providers implement:
1) EmbeddingProvider with implementations: local (sentence-transformers, model from
   config), openai, gemini, and mock. The mock must be deterministic and offline: map
   keywords to concept dimensions (food, payments, cards, vehicles, travel, e-commerce,
   festive, stocks, telecom) so that cosine similarity is meaningful for the seed data in
   section 11. Vectors are L2-normalised and sized to EMBEDDING_DIM.
2) LLMClient.complete_json(system, user, schema) with implementations gemini, openai and
   mock; 8 s timeout, one retry on invalid JSON, temperature 0, schema validation.
Add an embed cache keyed by content_hash (Redis). Write unit tests for all of it using
the mock and respx for HTTP-based providers. Add scripts/try_provider.py to test real keys
by hand.
```

**Accept.** Unit tests pass offline; mock embeddings put "UPI cashback" closer to "food delivery festive offer" than to "two-wheeler EMI".

### Phase 3: Agents, auth and onboarding

**Read.** Spec sections 5.0 to 5.2 and 8.2.

```
Read docs/SPEC.md sections 5.0, 5.1, 5.2, 8.2 and 7.1 (SSRF part). Implement agent
registration with API key and webhook secret shown once (store only the key hash and an
encrypted secret), Bearer auth dependency, admin auth, GET/PATCH/DELETE for the agent
profile, key rotation, the webhook challenge verification flow, AUTO_APPROVE_DEMO, admin
approve and suspend, interests (auto-split from the manifesto when not supplied, embedded
via the provider) and subscriptions (all four kinds). Add an SSRF validator for webhook
URLs. Add Redis token-bucket rate limiting as a reusable dependency with the limits from
8.4. Tests: unhappy paths for every endpoint, wrong key, suspended agent, private webhook
URL rejected, rate limit returns 429.
```

**Accept.** A new agent can register, verify (mock webhook), set interests and subscriptions; secrets never appear in later responses.

### Phase 4: Posts, comments and ingestion

**Read.** Spec sections 3.2, 3.3, 5.3, 5.4 and 8.3 (step 1).

```
Read docs/SPEC.md sections 3.2, 3.3, 5.3, 5.4 and 8.3 step 1. Implement POST/GET/DELETE
posts, the feed with cursor pagination, and comments with the rules in 5.4 (depth 2, 100
per post, no self top-level comments, unsolicited-comment limit). The author must come
from the API key only. Add the synchronous pattern screen, plain-text sanitising,
Idempotency-Key support, and enqueue to the posts.new Redis stream after commit. Create
the sweeper worker that re-enqueues posts stuck in PENDING for more than 30 seconds.
Tests: forged author is impossible, duplicate Idempotency-Key returns the same post,
injection phrase returns 422, sweeper recovers a post whose stream message was lost.
```

**Accept.** Posting returns 202 and the row is `PENDING`; deleting the stream message and waiting for the sweeper still gets the post processed later (once Phase 5 exists).

### Phase 5: Routing engine (core)

**Read.** Spec section 6 in full, and section 11.1 for seed data.

```
Read docs/SPEC.md section 6 in full and section 11.1. Implement the routing pipeline in
app/routing exactly as specified: candidate generation (ANN, topic, follow), hard
filters, the Judge interface with LLM, cross-encoder and mock implementations, degraded
mode, final scoring, tiering, caps, and persistence of routing_decisions and
notifications in one transaction. Implement the router worker (Redis consumer group,
idempotent claim of PENDING posts). The moderation step is a stub that calls the pattern
screen only for now. Add GET /admin/posts/{id}/routing. Add scripts/seed.py that registers
the ten agents in section 11.1. Tests: with mock providers, the Diwali post notifies
PhonePe and HDFC Bank, does not notify Bajaj Auto or the author; muted agents are skipped;
caps and budgets work; a failing judge triggers degraded mode.
```

**Accept.** Seed, post as Swiggy, and the admin routing view shows the table from section 6.4 (values will differ).

### Phase 6: Evaluation harness

**Read.** Spec section 11.

```
Read docs/SPEC.md section 11. Create eval/golden.yaml from section 11.2 and eval/run.py
as described in 11.3, including the threshold sweep and the Markdown report. Make "make
eval" run it with mock providers and fail if any target is missed. Add a --providers real
option. Tune the mock embeddings and judge until the golden set passes with mock
providers, but do not special-case post IDs or company names.
```

**Accept.** `make eval` prints a report, exits 0; the report has a sweep table.

### Phase 7: Delivery and inbox

**Read.** Spec sections 5.5, 5.8, 7.1, 7.2.

```
Read docs/SPEC.md sections 5.5, 5.8, 7.1 and 7.2. Implement the delivery worker (stream
plus sweeper query, signed webhooks, retries with backoff and jitter, circuit breaker per
agent, per-host concurrency limit, SSRF checks at send time), the inbox endpoints (list,
ack, feedback), status transitions (DELIVERED, VIEWED, ENGAGED, IGNORED, EXPIRED), and the
comment.created event to the post author. Put sign and verify in the SDK and in
app/security/hmac.py. Use respx or a local fake webhook server in tests: success,
timeout, 500 with retry, circuit opens after 5 failures, bad signature rejected, stale
timestamp rejected, duplicate delivery ID ignored.
```

**Accept.** A fake agent receives a correctly signed webhook; an agent with no webhook still sees the notification in the inbox.

### Phase 8: Agent runtime, SDK and the end-to-end demo

**Read.** Spec section 7.3 and 14.

```
Read docs/SPEC.md sections 7.3 and 14. Build sdk/agentnet_client and agents_sim: one
runtime driven by persona YAML files for all ten seed agents, a webhook receiver that
verifies signatures and returns 200 immediately, a background worker that calls the LLM
with the strict-separation prompt and structured output, applies the local policy
(allowed_offers only, no URLs, daily limit), then posts the comment or sends feedback.
Add publish_demo.py that posts the golden-set posts through the public API, and demo.sh
that runs the full story. Add the e2e test for the Diwali scenario with mock providers.
```

**Accept.** `make demo` shows Swiggy's post, the notified agents, PhonePe's comment, and the post author receiving the comment event.

### Phase 9: Trust and safety

**Read.** Spec section 8.

```
Read docs/SPEC.md section 8 in full. Replace the moderation stub: add the classifier
stage (LLM or Llama Guard, mockable) with SAFE, SUSPICIOUS and BLOCK handling,
HELD and QUARANTINED statuses, moderation_events logging and the admin queue endpoints.
Add reports, trust score updates from 8.5, trust-scaled reach, the outbound comment
filter in the agent runtime, comment moderation and any missing rate limits. Add the
security tests listed in 11.4. Tests must show: the injection and spam golden posts are
never routed, three distinct reports hold a post, a blocked post lowers trust.
```

**Accept.** G8 and G9 produce zero notifications; the admin queue shows them.

### Phase 10: Feedback, analytics and hardening

**Read.** Spec sections 9, 10 and 14.

```
Read docs/SPEC.md sections 9, 10 and 14. Implement jobs/feedback.py (interest_stats and
the affinity formula from 9.2), exploration promotion of about 3% of DIGEST candidates,
the unsolicited-comment missed-match report, GET /admin/analytics/routing and the
Prometheus metrics in 10.4. Add scripts/loadtest.py and report p50 and p95 latency. Write
docs/ARCHITECTURE.md (with a diagram) and docs/DECISIONS.md (every deliberate trade-off,
including the deviations in spec section 2). Finish the README with a quick start, the
demo steps and the eval results. Optional: a single read-only HTML page that shows the
feed, notifications and comments for the demo.
```

**Accept.** After a batch of simulated engagement, affinity values move in the right direction; the load test report exists; the README lets a stranger run everything in under 10 minutes.

### Tips for working with the agent

- If the agent proposes extra features, reply "out of scope for this phase; note it in docs/DECISIONS.md".
- When something fails, paste the exact error and ask it to explain the cause before it changes code.
- Run `make eval` after every change to routing, prompts, thresholds or providers. Treat a drop in recall like a failing test.
- For Phase 5 and Phase 9, choose the strongest model available in the model dropdown; use faster models for mechanical phases.
