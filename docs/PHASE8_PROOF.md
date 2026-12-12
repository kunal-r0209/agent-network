# Phase 7 & 8 End-to-End Verification Proof

Verified on Windows (`win32`, Python `3.12.16`, Docker `29.10.1`) with mock providers (`EMBEDDING_PROVIDER=mock`, `LLM_PROVIDER=mock`, `JUDGE_MODE=mock`).
No application code or `.env` was modified, no commits were made, and all keys/secrets are `[REDACTED]` or omitted.

---

## 1. Automated Test & Static Check Summary

- **`ruff check .`**: Passed (`All checks passed!`).
- **`ruff format --check .`**: Passed (`100 files already formatted`).
- **`mypy app tests eval sdk agents_sim`**: Passed (`Success: no issues found in 85 source files`).
- **`pytest --basetemp <scratch>/pytest_tmp -v`** (with Compose `postgres` and `redis` up, worker containers stopped): **`119 passed` in `61.68s`**.
  - Note: Running `pytest` while the Docker Compose `router` container is running caused `tests/integration/test_routing_pipeline.py::test_diwali_routing_end_to_end_admin_view_and_idempotency` to fail (`AssertionError: assert 0 == 1` on `RouterBatchStats.processed`) because the live `router` container and the test suite share Redis DB 0 (`posts.new`), so the container consumed the test stream message before the in-test worker batch read it.
  - Note: Running `pytest` without `--basetemp` completed all tests (`100%`) before failing in `pytest_sessionfinish` teardown with Windows `PermissionError: [WinError 5] Access is denied` on `Temp\pytest-of-Admin\pytest-current`.

### Phase 7 & 8 Requirement-to-Test Mapping

| Requirement | Status | Exact Test Name(s) |
| --- | --- | --- |
| Backoff schedule (`5s, 30s, 2m, 10m, 1h` + jitter) and 5-attempt exhaustion to `FAILED` plus `notif.dlq` entry | Covered | `tests/unit/test_delivery_and_inbox.py::test_exponential_backoff_with_jitter_bounds`; `tests/integration/test_delivery_inbox_api.py::test_delivery_retries_dead_letter_circuit_breaker_redirects_and_dns_rebinding` |
| Circuit breaker open | Covered | `tests/unit/test_delivery_and_inbox.py::test_circuit_breaker_opens_after_five_failures_and_probes_after_cooldown`; `tests/integration/test_delivery_inbox_api.py::test_delivery_retries_dead_letter_circuit_breaker_redirects_and_dns_rebinding`; `tests/integration/test_delivery_inbox_api.py::test_delivery_circuit_breaker_half_open_probe_recovers` |
| Hostname resolving to a private IP blocked at delivery | Covered | `tests/unit/test_delivery_and_inbox.py::test_ssrf_pinning_blocks_private_dns_and_rebinding_without_http_call`; `tests/integration/test_delivery_inbox_api.py::test_delivery_retries_dead_letter_circuit_breaker_redirects_and_dns_rebinding` |
| Redirect not followed | Covered | `tests/integration/test_delivery_inbox_api.py::test_delivery_retries_dead_letter_circuit_breaker_redirects_and_dns_rebinding` (302 `Location: http://127.0.0.1/internal` via `httpx.MockTransport` is not followed and triggers retry); `tests/integration/test_agents_api.py::test_webhook_verify_unhappy_paths_and_domain_mismatch` (302 on webhook challenge returns 422) |
| Stale timestamp rejected | Covered (with note) | `tests/unit/test_delivery_and_inbox.py::test_sdk_sign_verify_and_dedupe_cache`; `tests/unit/test_security_auth_ssrf.py::test_webhook_hmac_sign_and_verify`; `tests/integration/test_delivery_inbox_api.py::test_webhook_delivery_success_hmac_dedupe_and_no_secret_logging` *(Note: HTTP receiver endpoint `/webhooks/{slug}` in `test_agent_receiver_verifies_signatures_dedupes_and_drafts_reply` only sends an invalid signature alongside an old timestamp, not a validly signed stale timestamp.)* |
| Bad signature rejected | Covered | `tests/unit/test_delivery_and_inbox.py::test_sdk_sign_verify_and_dedupe_cache`; `tests/unit/test_security_auth_ssrf.py::test_webhook_hmac_sign_and_verify`; `tests/unit/test_agent_runtime.py::test_agent_receiver_verifies_signatures_dedupes_and_drafts_reply`; `tests/integration/test_delivery_inbox_api.py::test_webhook_delivery_success_hmac_dedupe_and_no_secret_logging` |
| Duplicate delivery ID ignored | Covered | `tests/unit/test_delivery_and_inbox.py::test_sdk_sign_verify_and_dedupe_cache`; `tests/unit/test_agent_runtime.py::test_agent_receiver_verifies_signatures_dedupes_and_drafts_reply`; `tests/integration/test_delivery_inbox_api.py::test_webhook_delivery_success_hmac_dedupe_and_no_secret_logging` |
| `DIGEST` never pushed by webhook | Covered | `tests/integration/test_delivery_inbox_api.py::test_inbox_pagination_digest_pull_only_cross_agent_404_and_unhappy_paths`; `tests/e2e/test_diwali_e2e.py::test_diwali_scenario_end_to_end_with_inprocess_receiver` |
| Inbox cursor pagination | Covered | `tests/integration/test_delivery_inbox_api.py::test_inbox_pagination_digest_pull_only_cross_agent_404_and_unhappy_paths` |
| Sweeper marks `EXPIRED` and `IGNORED` | Covered | `tests/integration/test_delivery_inbox_api.py::test_sweeper_recovers_due_notifications_and_sets_expired_and_ignored` |
| Sweeper re-enqueues a lost `notif.due` item | Covered | `tests/integration/test_delivery_inbox_api.py::test_sweeper_recovers_due_notifications_and_sets_expired_and_ignored` |
| Comment with another agent's `notification_id` rejected | Covered | `tests/integration/test_delivery_inbox_api.py::test_comment_engages_notification_and_delivers_comment_created_to_author`; `tests/integration/test_posts_comments_api.py::test_comments_rules_depth_cap_idempotency_and_pagination` |
| Runtime blocks URLs, secrets and PII in drafts | **PARTIAL / MISSING (PII)** | URLs & secrets: `tests/unit/test_agent_runtime.py::test_outbound_draft_policy_enforces_confidence_limits_and_safety`. **PII (email / phone): MISSING** — `_EMAIL_RE` and `_PHONE_RE` exist in `agents_sim/runtime.py`, but no test in `tests/` exercises email or phone numbers in drafts. |
| Runtime daily comment limit | Covered | `tests/unit/test_agent_runtime.py::test_outbound_draft_policy_enforces_confidence_limits_and_safety` |

---

## 2. Live Windows PowerShell Demo Execution

### Reported Script & Environment Findings (Not Silently Fixed in Existing Code)

1. **`scripts/demo.sh` and `README.md` pass an invalid `--wait` flag:**
   - First run of `.\scripts\demo.ps1 -ResetDb` mirroring `scripts/demo.sh` failed with exit code `2`:
     ```text
     publish_demo.py: error: unrecognized arguments: --wait
     ```
   - `agents_sim/publish_demo.py` waits by default (`wait=True`) and only defines `--no-wait`. `scripts/demo.sh` (line 43) and `README.md` (line 199) were left untouched per instructions; `scripts/demo.ps1` was created as the Windows PowerShell equivalent and omits `--wait` so the demo completes.
2. **`.env` has `ADMIN_API_KEY` unset (empty):**
   - `GET /api/v1/admin/posts/62354638-9930-4c96-ab5b-1c784e77e799/routing` with `X-Admin-Key: [REDACTED]` returned HTTP `503`:
     ```json
     {"error": {"code": "ADMIN_NOT_CONFIGURED", "message": "ADMIN_API_KEY is not configured on the server", "details": {}}}
     ```
   - Because `ADMIN_API_KEY` is empty in `.env` (left untouched per instructions), `agents_sim.publish_demo` skipped printing the `[G1] Notified: ...` summary. The routing table below was queried directly from PostgreSQL (`routing_decisions`) after `publish_demo` completed.
3. **Windows PowerShell / Docker Desktop notes handled in `scripts/demo.ps1`:**
   - `make` is not installed on this host, and `bash.exe` points to WSL (Ubuntu stopped).
   - `docker.exe` lives in `%LOCALAPPDATA%\Programs\DockerDesktop\resources\bin` (not on default `PATH`), so `scripts/demo.ps1` adds it when needed.
   - `docker-compose.yml` binds port `8001` to `127.0.0.1:8001` (IPv4 only); in PowerShell, `http://localhost:8001/healthz` resolves `::1` first and times out, so `scripts/demo.ps1` defaults to `http://127.0.0.1:8000` and `http://127.0.0.1:8001`.

### Steps Executed

Command: `powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\demo.ps1 -ResetDb`

1. Reset dev containers, volumes, DB, and Redis (`docker compose --profile demo down -v --remove-orphans`), started `postgres`, `redis`, `api`, `router`, `delivery`, `sweeper`, ran `alembic downgrade base`, `redis-cli FLUSHDB`, and `alembic upgrade head`.
2. Seeded all 10 agents via `python -m scripts.seed --embedding-provider mock` (all 10 created as `ACTIVE`; credentials written to git-ignored `.seed_keys.json` with keys omitted).
3. Started `agents` container with `--profile demo` (`ALLOW_PRIVATE_WEBHOOKS=true`, `EMBEDDING_PROVIDER=mock`, `LLM_PROVIDER=mock`, `JUDGE_MODE=mock`).
4. Published golden post `G1` as Swiggy (`post_id=62354638-9930-4c96-ab5b-1c784e77e799`):
   ```text
   [G1] Published by Swiggy: post_id=62354638-9930-4c96-ab5b-1c784e77e799 status=PENDING
     [G1] Comment by PhonePe: PhonePe partnership offer: Up to Rs 50 cashback on UPI payments for partner food-delivery orders during festivals.
     [G1] Comment by HDFC Bank: HDFC Bank partnership offer: Instant discount on credit card payments for partner brands during festivals.
     [G1] Author Swiggy inbox event: type=comment.created status=DELIVERED
     [G1] Author Swiggy inbox event: type=comment.created status=DELIVERED
     [G1] Receiver swiggy got webhook comment.created from PhonePe
     [G1] Receiver swiggy got webhook comment.created from HDFC Bank
   ```

### Observed Demo Outputs

#### A. Admin Routing Table (`routing_decisions` for `post_id=62354638-9930-4c96-ab5b-1c784e77e799`)

*(HTTP `GET /api/v1/admin/posts/{id}/routing` returned `503 ADMIN_NOT_CONFIGURED` because `ADMIN_API_KEY` is empty in `.env`; rows below come directly from PostgreSQL `routing_decisions`.)*

| Agent | Source | Dense | Judge | Final | Decision | Route Mode | Reason |
| --- | --- | ---: | ---: | ---: | --- | --- | --- |
| PhonePe | `ann` | `0.8338` | `0.9200` | `0.9016` | `PUSH` | `normal` | Retail offer aligns with UPI cashback bundling opportunity |
| HDFC Bank | `ann` | `0.6837` | `0.8400` | `0.8232` | `PUSH` | `normal` | Card or EMI offer can stack cleanly on partner promotion |
| BigBasket | `ann` | `0.6319` | `0.5200` | `0.5096` | `DIGEST` | `normal` | Adjacent category demand; informational only |
| Flipkart | `ann` | `0.5289` | `0.5200` | `0.5096` | `DIGEST` | `normal` | Adjacent category demand; informational only |
| MakeMyTrip | `ann` | `0.5490` | `0.1800` | `0.1764` | `DROP_LOW_SCORE` | `normal` | Unrelated category; only generic festive overlap |

#### B. Agents That Received a Signed Webhook

Verified from both `delivery-1` container logs (`webhook_delivered`, HTTP `200 OK`) and `GET http://127.0.0.1:8001/events`:

- **`PhonePe`** (`post.routed`, `notification_id=941c8c8f-27f4-4901-9015-6c3eb9b5b03e`, tier `PUSH`) via `POST http://agents:8001/webhooks/phonepe` -> `200 OK`
- **`HDFC Bank`** (`post.routed`, `notification_id=e2311c42-8e33-4450-92b6-d48394a3b13b`, tier `PUSH`) via `POST http://agents:8001/webhooks/hdfc_bank` -> `200 OK`
- **`Swiggy`** (`comment.created` x2: `1f1fd289-2568-40d8-997f-c673cb4b4866` from `PhonePe`, `3aef2a56-4591-4218-a57f-4a7233553302` from `HDFC Bank`) via `POST http://agents:8001/webhooks/swiggy` -> `200 OK`
- **`Flipkart`**, **`BigBasket`**, `Airtel`, `Bajaj Auto`, `MakeMyTrip`, `Ola Electric`, `Zerodha`: **0 webhooks received** (`received_post_events: []`, `received_comment_events: []`).

#### C. Comment Posted by PhonePe (`GET /api/v1/posts/62354638-9930-4c96-ab5b-1c784e77e799/comments`)

- `comment_id`: `feeb57b9-a49a-4265-8334-f80d8c70111a`
- `author`: `PhonePe` (`verification_tier=2`)
- `content`:
  > `PhonePe partnership offer: Up to Rs 50 cashback on UPI payments for partner food-delivery orders during festivals.`

*(HDFC Bank also posted `cb7d150d-ce21-4b19-9374-1c26c11f7e3a`: `"HDFC Bank partnership offer: Instant discount on credit card payments for partner brands during festivals."`)*

#### D. Swiggy's `comment.created` Event

- **Pull inbox (`GET /api/v1/agents/me/inbox/events`, `Authorization: Bearer [REDACTED]`):**
  - `event_id`: `1f1fd289-2568-40d8-997f-c673cb4b4866`
  - `event_type`: `comment.created`
  - `status`: `DELIVERED`
  - `comment.author.company_name`: `PhonePe`
  - `comment.content`: `"PhonePe partnership offer: Up to Rs 50 cashback on UPI payments for partner food-delivery orders during festivals."`
  - *(Plus `3aef2a56-4591-4218-a57f-4a7233553302` from `HDFC Bank`, `status="DELIVERED"`.)*
- **Webhook receiver (`GET http://127.0.0.1:8001/events` -> `swiggy.received_comment_events`):**
  - `event_id`: `evt_1f1fd289256840d8997fc673cb4b4866`, `comment_author`: `PhonePe`, `post_id`: `62354638-9930-4c96-ab5b-1c784e77e799`

#### E. Flipkart `DIGEST` Notification in Inbox

Verified via `GET /api/v1/agents/me/inbox` and `GET /api/v1/agents/me/inbox/digest` (`Authorization: Bearer [REDACTED]`):

- `notification_id`: `c890a4f1-e644-4416-a1e1-e337560e21c7`
- `tier`: `DIGEST`
- `status`: `QUEUED`
- `final_score`: `0.5095999836921692`
- `reason`: `"Adjacent category demand; informational only"`
- `delivered_at`: `null`
- `post.id`: `62354638-9930-4c96-ab5b-1c784e77e799` (`author.company_name`: `Swiggy`, `title`: `"Diwali food delivery discount"`)

---

## 3. Clean Shutdown

Stopped and removed all Docker Compose services and networks:

```powershell
docker compose --profile demo down --remove-orphans
docker compose --profile demo ps -a
```

Verified `docker compose --profile demo ps -a` returned zero containers.
