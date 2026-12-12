#!/usr/bin/env bash
# Runs the full Phase 8 demo story against Docker Compose (--profile demo) or a running stack.
# Spec section 14.1 | Phase 8
# Never prints API keys, webhook secrets, .seed_keys.json, or .env.
set -euo pipefail

API_URL="${API_BASE_URL:-http://localhost:8000}"
AGENTS_URL="${AGENTS_RUNTIME_URL:-http://localhost:8001}"
EMBED_PROV="${EMBEDDING_PROVIDER:-mock}"
LLM_PROV="${LLM_PROVIDER:-mock}"

if [ ! -f ".env" ]; then
  echo "Error: .env not found. Copy .env.example to .env and set SECRET_ENCRYPTION_KEY and ADMIN_API_KEY." >&2
  exit 1
fi

set -a
# shellcheck disable=SC1091
source .env
set +a

# Ensure base infra + api + workers are up, migrate, seed (.seed_keys.json), then start demo agents
export EMBEDDING_PROVIDER="$EMBED_PROV"
export LLM_PROVIDER="$LLM_PROV"
export JUDGE_MODE="${JUDGE_MODE:-$LLM_PROV}"
export MODERATION_MODE="${MODERATION_MODE:-$LLM_PROV}"
export ALLOW_PRIVATE_WEBHOOKS="true"

docker compose up -d --build postgres redis api router delivery sweeper
docker compose exec -T api alembic upgrade head
python -m scripts.seed --embedding-provider "$EMBED_PROV"
docker compose --profile demo up -d --build agents

echo "Waiting for API and agents simulator health..."
for _ in $(seq 1 30); do
  if curl -sf "${API_URL}/readyz" >/dev/null && curl -sf "${AGENTS_URL}/healthz" >/dev/null; then
    break
  fi
  sleep 1
done

echo ""
echo "=== Running Diwali Demo (G1: Swiggy -> PhonePe & HDFC Bank) ==="
python -m agents_sim.publish_demo --only G1 --api-url "$API_URL" --agents-url "$AGENTS_URL" --timeout 20
