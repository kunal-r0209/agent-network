# Decisions log

Record every trade-off, and every deliberate change from docs/SPEC.md, with the date and the reason.

| Date | Decision | Reason |
| --- | --- | --- |
| 2026-12-12 | Reformat `.env.example` to one `KEY=VALUE` per line with `localhost` connection strings, empty optional secrets, valid dev defaults (`LLM_MODEL=gemini-2.5-flash`), and `LOG_LEVEL=INFO`; make secrets optional in `app/config.py`. | Multiple keys on one line and `<placeholder>` values break dotenv parsing; `localhost` allows host-run tests and `uvicorn` to connect directly while `docker-compose.yml` overrides `DATABASE_URL`/`REDIS_URL` to container service names; optional secrets allow the app to boot locally with no API keys. |
| 2026-12-12 | Group `sentence-transformers` under `[project.optional-dependencies] ml`, `google-genai`/`openai` under `providers`, and test/lint tools under `dev` in `pyproject.toml`. | Avoids pulling heavy ML/provider packages during Phase 0 foundations while keeping every dependency from SPEC section 12.5 declared and installable via extras. |
| 2026-12-12 | Fix `pgvector` column dimensions (`agent_interests.embedding`, `posts.embedding`) at migration time from `EMBEDDING_DIM`. | PostgreSQL `vector(N)` columns require a fixed compile-time dimension for HNSW indexing; changing `EMBEDDING_DIM` (default `384`) requires a new migration to alter columns, rebuild the HNSW index, and re-embed stored rows (`embedding_model` tracks model versions). |
