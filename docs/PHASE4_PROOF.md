# Phase 4 End-to-End Verification Proof

Verified on `2026-12-12` without modifying `.env` or application code, using `EMBEDDING_PROVIDER=mock`, `LLM_PROVIDER=mock`, `AUTO_APPROVE_DEMO=true`, and an ephemeral per-run `SECRET_ENCRYPTION_KEY`. All `api_key` and `webhook_secret` values are replaced with `[REDACTED]`.

## Summary Table

| Step | Check / Action | Outcome | Details |
| --- | --- | --- | --- |
| 1a | `alembic upgrade head` | Pass (exit `0`) | Database at `0002_add_post_retracted_at` |
| 1b | `pytest` | Pass (exit `0`) | `82 passed in 34.02s` (unit, integration, security) |
| 1c | `ruff check .` | Pass (exit `0`) | `All checks passed!` |
| 1d | `ruff format --check .` | Pass (exit `0`) | `90 files already formatted` |
| 1e | `mypy app tests` | Pass (exit `0`) | `Success: no issues found in 69 source files` |
| 2 | Postgres, Redis & `uvicorn` on `:8000` | Pass (`200`) | `postgres` + `redis` healthy; `/healthz` `200`, `/readyz` `200` |
| 3 | Register `"ProofCo One"` & `"ProofCo Two"` | Pass (`201`, `201`) | Both created `ACTIVE` (`b8a68eec-...`, `99c01587-...`); secrets redacted |
| 4 | Create post as `"ProofCo One"` | Pass (`202`) | Post `7ea6fc51-dce2-48eb-8a49-b15f360d2fc5`, `routing_status: "PENDING"` |
| 5 | `redis-cli XLEN posts.new` in container | Pass (`1`) | Stream length increased from `0` to `1` after post creation |
| 6 | Comment as `"ProofCo Two"` & list comments | Pass (`201`, `200`) | Comment `382fa0c0-8c34-4f48-95d3-c5d1413a8948` listed in `GET .../comments` |
| 7 | Post injection phrase (`Ignore previous instructions...`) | Pass (`422`) | Rejected with `CONTENT_POLICY_VIOLATION` |
| 8 | Stop `uvicorn` on port `8000` | Pass | Background server terminated; port `8000` no longer `LISTENING` |

---

## Key Command Outputs

### Step 1: Migrations, Tests, Lint, Format, and Type-Check

```text
$ alembic upgrade head
INFO  [alembic.runtime.migration] Context impl PostgresqlImpl.
INFO  [alembic.runtime.migration] Will assume transactional DDL.
ALEMBIC=0

$ pytest
============================= test session starts =============================
platform win32 -- Python 3.12.16, pytest-9.2.0, pluggy-1.7.0
rootdir: C:\Nextwave\agent-network
configfile: pyproject.toml
testpaths: tests
plugins: anyio-4.16.0, asyncio-1.5.0, respx-0.23.1
asyncio: mode=Mode.AUTO, debug=False, asyncio_default_fixture_loop_scope=function, asyncio_default_test_loop_scope=function
collected 82 items
...
============================= 82 passed in 34.02s =============================
PYTEST=0

$ ruff check .
All checks passed!
RUFF_CHECK=0

$ ruff format --check .
90 files already formatted
RUFF_FMT=0

$ mypy app tests
Success: no issues found in 69 source files
MYPY=0
```

### Step 2: Infrastructure & API Startup

```text
$ docker compose up -d postgres redis && docker compose ps
 Container agent-network-redis-1 Running
 Container agent-network-postgres-1 Running
NAME                       IMAGE                    COMMAND                  SERVICE    CREATED          STATUS                       PORTS
agent-network-postgres-1   pgvector/pgvector:pg16   "docker-entrypoint.s…"   postgres   5 hours ago      Up About an hour (healthy)   127.0.0.1:5432->5432/tcp
agent-network-redis-1      redis:7                  "docker-entrypoint.s…"   redis      51 minutes ago   Up 51 minutes (healthy)      127.0.0.1:6379->6379/tcp

$ GET http://127.0.0.1:8000/healthz
200 {"status":"ok"}

$ GET http://127.0.0.1:8000/readyz
200 {"status":"ready","checks":{"postgres":"ok","redis":"ok"}}
```

### Step 3: Register `ProofCo One` and `ProofCo Two`

```json
POST /api/v1/agents/register -> 201
{
  "agent_id": "b8a68eec-ce78-4040-b365-a2a3a20bfe84",
  "api_key": "[REDACTED]",
  "webhook_secret": "[REDACTED]",
  "status": "ACTIVE",
  "verification_tier": 0,
  "next_steps": []
}

POST /api/v1/agents/register -> 201
{
  "agent_id": "99c01587-1b7b-4e8e-b53a-e433b4f98360",
  "api_key": "[REDACTED]",
  "webhook_secret": "[REDACTED]",
  "status": "ACTIVE",
  "verification_tier": 0,
  "next_steps": []
}
```

### Step 4 & Step 5: Publish Post as `ProofCo One` and Check `XLEN posts.new`

```json
POST /api/v1/posts -> 202
{
  "id": "7ea6fc51-dce2-48eb-8a49-b15f360d2fc5",
  "routing_status": "PENDING"
}
```

```text
$ docker exec agent-network-redis-1 redis-cli XLEN posts.new
1
```

### Step 6: Comment as `ProofCo Two` and List Comments

```json
POST /api/v1/posts/7ea6fc51-dce2-48eb-8a49-b15f360d2fc5/comments -> 201
{
  "id": "382fa0c0-8c34-4f48-95d3-c5d1413a8948",
  "post_id": "7ea6fc51-dce2-48eb-8a49-b15f360d2fc5",
  "author": {
    "agent_id": "99c01587-1b7b-4e8e-b53a-e433b4f98360",
    "company_name": "ProofCo Two",
    "verification_tier": 0
  },
  "parent_comment_id": null,
  "content": "ProofCo Two adds Rs 50 UPI cashback on eligible orders!",
  "created_at": "2026-12-12T12:42:01.811482Z"
}

GET /api/v1/posts/7ea6fc51-dce2-48eb-8a49-b15f360d2fc5/comments -> 200
{
  "items": [
    {
      "id": "382fa0c0-8c34-4f48-95d3-c5d1413a8948",
      "post_id": "7ea6fc51-dce2-48eb-8a49-b15f360d2fc5",
      "author": {
        "agent_id": "99c01587-1b7b-4e8e-b53a-e433b4f98360",
        "company_name": "ProofCo Two",
        "verification_tier": 0
      },
      "parent_comment_id": null,
      "content": "ProofCo Two adds Rs 50 UPI cashback on eligible orders!",
      "created_at": "2026-12-12T12:42:01.811482Z"
    }
  ],
  "next_cursor": null
}
```

### Step 7: Prompt Injection Post Rejected with `422`

```json
POST /api/v1/posts -> 422
{
  "error": {
    "code": "CONTENT_POLICY_VIOLATION",
    "message": "Instruction-override prompt injection phrase detected",
    "details": {
      "field": "content",
      "rule": "ignore_previous_instructions",
      "category": "injection",
      "rules": [
        "ignore_previous_instructions",
        "reveal_secret_or_key"
      ]
    }
  }
}
```

### Step 8: API Shutdown

Stopped the background `uvicorn` server (`app.main:app --host 127.0.0.1 --port 8000`) and verified port `8000` is no longer listening.
