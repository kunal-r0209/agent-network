Read docs/SPEC.md before any work. The prompt for the current phase is in docs/PHASE_PROMPTS.md. Placeholder files say 'Status: TODO': replace them, do not assume they are implemented.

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
