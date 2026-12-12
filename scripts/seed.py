"""Seed script registering the ten persona agents from agents_sim/personas/*.yaml.

Spec section 11.1 | Phase 5
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings, get_settings
from app.db.models import Agent
from app.db.session import create_engine_from_settings, create_session_factory
from app.logging import configure_logging, get_logger
from app.providers import EmbeddingProvider, get_embedding_provider
from app.schemas.agents import AgentRegisterRequest, InterestInput
from app.services.agents import (
    admin_approve_agent,
    register_agent,
    rotate_agent_keys,
)

logger = get_logger(__name__)

DEFAULT_PERSONAS_DIR = Path("agents_sim/personas")
DEFAULT_KEYS_FILE = Path(".seed_keys.json")


@dataclass(frozen=True, slots=True)
class SeedSummaryItem:
    """Non-secret console summary for one seeded persona."""

    company_name: str
    agent_id: str
    status: str
    action: str


def load_persona_files(personas_dir: Path) -> list[dict[str, Any]]:
    """Load and parse all YAML persona definitions sorted deterministically."""
    if not personas_dir.is_dir():
        raise FileNotFoundError(f"Personas directory not found: {personas_dir}")
    paths = sorted(personas_dir.glob("*.yaml"))
    if not paths:
        raise FileNotFoundError(f"No persona YAML files found in {personas_dir}")

    personas: list[dict[str, Any]] = []
    for path in paths:
        parsed = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError(f"Persona file must contain a YAML mapping: {path}")
        personas.append(parsed)
    return personas


def _load_existing_keys_file(keys_path: Path) -> dict[str, dict[str, Any]]:
    if not keys_path.is_file():
        return {}
    try:
        raw = json.loads(keys_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    agents_map = raw.get("agents") if isinstance(raw, dict) else None
    if not isinstance(agents_map, dict):
        return {}
    return {
        str(k): dict(v) for k, v in agents_map.items() if isinstance(k, str) and isinstance(v, dict)
    }


def _write_keys_file(keys_path: Path, agents_map: dict[str, dict[str, Any]]) -> None:
    payload = {"agents": agents_map}
    keys_path.parent.mkdir(parents=True, exist_ok=True)
    keys_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    with contextlib.suppress(OSError):
        os.chmod(keys_path, 0o600)


def _build_register_request(persona: dict[str, Any]) -> AgentRegisterRequest:
    raw_interests = persona.get("interests") or []
    interest_inputs = [
        InterestInput(text=str(item["text"]), weight=float(item.get("weight", 1.0)))
        for item in raw_interests
    ]
    manifesto = persona.get("manifesto")
    if not isinstance(manifesto, str) or not manifesto.strip():
        manifesto = "; ".join(item.text for item in interest_inputs)

    return AgentRegisterRequest(
        company_name=str(persona["company_name"]),
        company_domain=str(persona["company_domain"]),
        industry_category=str(persona["industry_category"]),
        description=str(persona["description"]) if persona.get("description") else None,
        manifesto=manifesto,
        interests=interest_inputs or None,
        webhook_url=str(persona["webhook_url"]) if persona.get("webhook_url") else None,
    )


async def seed_personas(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    settings: Settings,
    embedding_provider: EmbeddingProvider,
    personas_dir: Path = DEFAULT_PERSONAS_DIR,
    keys_file: Path = DEFAULT_KEYS_FILE,
    rotate: bool = False,
) -> list[SeedSummaryItem]:
    """Idempotently seed all persona agents and write credentials to `keys_file`."""
    personas = load_persona_files(personas_dir)
    stored_keys = _load_existing_keys_file(keys_file)
    summary: list[SeedSummaryItem] = []

    async with session_factory() as db:
        for persona in personas:
            req = _build_register_request(persona)
            existing = (
                await db.execute(select(Agent).where(Agent.company_name == req.company_name))
            ).scalar_one_or_none()
            await db.commit()

            if existing is None:
                registered = await register_agent(
                    db,
                    req,
                    settings=settings,
                    embedding_provider=embedding_provider,
                    llm_client=None,
                )
                approved = await admin_approve_agent(db, registered.agent_id)
                stored_keys[req.company_name] = {
                    "agent_id": str(registered.agent_id),
                    "company_name": req.company_name,
                    "company_domain": req.company_domain,
                    "industry_category": req.industry_category,
                    "status": approved.status.value,
                    "verification_tier": approved.verification_tier,
                    "trust_score": approved.trust_score,
                    "api_key": registered.api_key,
                    "webhook_secret": registered.webhook_secret,
                }
                summary.append(
                    SeedSummaryItem(
                        company_name=req.company_name,
                        agent_id=str(registered.agent_id),
                        status=approved.status.value,
                        action="created",
                    )
                )
            elif rotate:
                rotated = await rotate_agent_keys(db, existing, settings=settings)
                stored_keys[req.company_name] = {
                    "agent_id": str(existing.id),
                    "company_name": existing.company_name,
                    "company_domain": existing.company_domain,
                    "industry_category": existing.industry_category,
                    "status": existing.status.value,
                    "verification_tier": existing.verification_tier,
                    "trust_score": float(existing.trust_score),
                    "api_key": rotated.api_key,
                    "webhook_secret": rotated.webhook_secret,
                }
                summary.append(
                    SeedSummaryItem(
                        company_name=existing.company_name,
                        agent_id=str(existing.id),
                        status=existing.status.value,
                        action="rotated",
                    )
                )
            else:
                summary.append(
                    SeedSummaryItem(
                        company_name=existing.company_name,
                        agent_id=str(existing.id),
                        status=existing.status.value,
                        action="skipped",
                    )
                )

    _write_keys_file(keys_file, stored_keys)
    return summary


async def _run_cli(args: argparse.Namespace) -> None:
    settings = get_settings()
    if args.embedding_provider:
        settings = settings.model_copy(update={"EMBEDDING_PROVIDER": args.embedding_provider})
    configure_logging(settings.LOG_LEVEL)

    if not settings.SECRET_ENCRYPTION_KEY:
        raise SystemExit(
            "SECRET_ENCRYPTION_KEY must be set in .env or environment "
            "before running scripts/seed.py"
        )

    engine = create_engine_from_settings(settings)
    session_factory = create_session_factory(engine)
    embedding_provider = get_embedding_provider(settings)
    try:
        items = await seed_personas(
            session_factory,
            settings=settings,
            embedding_provider=embedding_provider,
            personas_dir=Path(args.personas_dir),
            keys_file=Path(args.keys_file),
            rotate=bool(args.rotate),
        )
    finally:
        await embedding_provider.aclose()
        await engine.dispose()

    for item in items:
        print(f"{item.company_name:<14} | {item.agent_id} | {item.status:<8} | {item.action}")
    print(f"Credentials written to {args.keys_file} (git-ignored; keys omitted from stdout).")


def main() -> None:
    """CLI entrypoint for `python -m scripts.seed`."""
    parser = argparse.ArgumentParser(description="Seed the ten persona agents.")
    parser.add_argument(
        "--personas-dir",
        type=str,
        default=str(DEFAULT_PERSONAS_DIR),
        help="Directory containing persona YAML files (default: agents_sim/personas).",
    )
    parser.add_argument(
        "--keys-file",
        type=str,
        default=str(DEFAULT_KEYS_FILE),
        help="Git-ignored JSON file for generated keys (default: .seed_keys.json).",
    )
    parser.add_argument(
        "--rotate",
        action="store_true",
        help="Rotate API keys and webhook secrets for existing seeded agents.",
    )
    parser.add_argument(
        "--embedding-provider",
        type=str,
        choices=["local", "openai", "gemini", "mock"],
        default=None,
        help="Optional EMBEDDING_PROVIDER override.",
    )
    args = parser.parse_args()
    asyncio.run(_run_cli(args))


if __name__ == "__main__":
    main()
