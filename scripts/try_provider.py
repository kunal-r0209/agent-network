"""Manual verification script to test configured or selected embedding and LLM providers.

Spec section 6.3 | Phase 2
"""

from __future__ import annotations

import argparse
import asyncio
import math
import sys
import time
from collections.abc import Sequence
from typing import Literal, cast

from pydantic import BaseModel

from app.config import Settings, get_settings
from app.providers import (
    DEFAULT_GEMINI_EMBEDDING_MODEL,
    DEFAULT_GEMINI_LLM_MODEL,
    DEFAULT_LOCAL_EMBEDDING_MODEL,
    DEFAULT_MOCK_EMBEDDING_MODEL,
    DEFAULT_MOCK_LLM_MODEL,
    DEFAULT_OPENAI_EMBEDDING_MODEL,
    DEFAULT_OPENAI_LLM_MODEL,
    ProviderError,
    cosine_similarity,
    get_embedding_provider,
    get_llm_client,
)

EmbeddingProviderName = Literal["local", "openai", "gemini", "mock"]
LLMProviderName = Literal["gemini", "openai", "mock"]

_DEFAULT_EMBEDDING_MODELS: dict[EmbeddingProviderName, str] = {
    "local": DEFAULT_LOCAL_EMBEDDING_MODEL,
    "openai": DEFAULT_OPENAI_EMBEDDING_MODEL,
    "gemini": DEFAULT_GEMINI_EMBEDDING_MODEL,
    "mock": DEFAULT_MOCK_EMBEDDING_MODEL,
}

_DEFAULT_LLM_MODELS: dict[LLMProviderName, str] = {
    "gemini": DEFAULT_GEMINI_LLM_MODEL,
    "openai": DEFAULT_OPENAI_LLM_MODEL,
    "mock": DEFAULT_MOCK_LLM_MODEL,
}


class ProviderProbeResult(BaseModel):
    """Flat Pydantic schema used to smoke-test LLM structured JSON output."""

    topic: str
    relevant: bool
    summary: str


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for scripts.try_provider."""
    parser = argparse.ArgumentParser(
        description="Verify embedding and LLM providers with configured .env settings or flags.",
    )
    parser.add_argument(
        "--embedding-provider",
        choices=("local", "openai", "gemini", "mock"),
        default=None,
        help="Override EMBEDDING_PROVIDER from settings.",
    )
    parser.add_argument(
        "--embedding-model",
        default=None,
        help="Override EMBEDDING_MODEL from settings.",
    )
    parser.add_argument(
        "--llm-provider",
        choices=("gemini", "openai", "mock"),
        default=None,
        help="Override LLM_PROVIDER from settings.",
    )
    parser.add_argument(
        "--llm-model",
        default=None,
        help="Override LLM_MODEL from settings.",
    )
    parser.add_argument(
        "--skip-embedding",
        action="store_true",
        help="Skip embedding provider check.",
    )
    parser.add_argument(
        "--skip-llm",
        action="store_true",
        help="Skip LLM provider check.",
    )
    parser.add_argument(
        "--text",
        default="UPI cashback",
        help="Anchor phrase to embed and compare against sample concepts.",
    )
    return parser


def _resolve_settings_for_cli(args: argparse.Namespace, base: Settings) -> Settings:
    emb_provider = cast(
        EmbeddingProviderName,
        args.embedding_provider or base.EMBEDDING_PROVIDER,
    )
    if args.embedding_model is not None:
        emb_model = str(args.embedding_model)
    elif args.embedding_provider is not None and args.embedding_provider != base.EMBEDDING_PROVIDER:
        emb_model = _DEFAULT_EMBEDDING_MODELS[emb_provider]
    else:
        emb_model = base.EMBEDDING_MODEL

    llm_provider = cast(LLMProviderName, args.llm_provider or base.LLM_PROVIDER)
    if args.llm_model is not None:
        llm_model = str(args.llm_model)
    elif args.llm_provider is not None and args.llm_provider != base.LLM_PROVIDER:
        llm_model = _DEFAULT_LLM_MODELS[llm_provider]
    else:
        llm_model = base.LLM_MODEL

    return base.model_copy(
        update={
            "EMBEDDING_PROVIDER": emb_provider,
            "EMBEDDING_MODEL": emb_model,
            "LLM_PROVIDER": llm_provider,
            "LLM_MODEL": llm_model,
        }
    )


async def _run_checks(args: argparse.Namespace, settings: Settings) -> None:
    if not args.skip_embedding:
        embedder = get_embedding_provider(settings)
        started = time.perf_counter()
        vectors = await embedder.embed_batch(
            [args.text, "food delivery festive offer", "two-wheeler EMI"]
        )
        elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
        norm = math.sqrt(sum(v * v for v in vectors[0]))
        sim_food = cosine_similarity(vectors[0], vectors[1])
        sim_vehicle = cosine_similarity(vectors[0], vectors[2])
        print(
            f"[embedding] provider={embedder.provider_name} model={embedder.model_name} "
            f"dim={len(vectors[0])} norm={norm:.6f} latency_ms={elapsed_ms}"
        )
        print(
            f"  cos({args.text!r}, 'food delivery festive offer')={sim_food:.4f} | "
            f"cos({args.text!r}, 'two-wheeler EMI')={sim_vehicle:.4f}"
        )

    if not args.skip_llm:
        llm = get_llm_client(settings)
        started = time.perf_counter()
        result = await llm.complete_json(
            system=(
                "You classify short business offer descriptions for a B2B agent network. "
                "Respond with JSON only."
            ),
            user=f"Classify this offer text: {args.text}",
            schema=ProviderProbeResult,
        )
        elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
        print(
            f"[llm] provider={llm.provider_name} model={llm.model_name} "
            f"latency_ms={elapsed_ms} output={result.model_dump_json()}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    """Run provider smoke checks and return process exit code."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.skip_embedding and args.skip_llm:
        print("Nothing to test: both --skip-embedding and --skip-llm were set.", file=sys.stderr)
        return 2

    base_settings = get_settings()
    resolved_settings = _resolve_settings_for_cli(args, base_settings)

    try:
        asyncio.run(_run_checks(args, resolved_settings))
    except ProviderError as exc:
        print(f"Provider check failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
