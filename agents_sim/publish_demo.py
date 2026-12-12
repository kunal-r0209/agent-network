"""Publish golden-set demo posts through the public API and display routing/comment outcomes.

Spec sections 11.2, 14.1 | Phase 8
"""

from __future__ import annotations

import argparse
import asyncio
import os
import time
from pathlib import Path
from typing import Any

import httpx
import yaml  # type: ignore[import-untyped]

from agents_sim.runtime import DEFAULT_API_BASE_URL, DEFAULT_KEYS_FILE, load_seed_keys
from sdk.agentnet_client import AgentNetAPIError, AgentNetClient

DEFAULT_GOLDEN_FILE = Path("eval/golden.yaml")
DEFAULT_AGENTS_RUNTIME_URL = "http://localhost:8001"


def load_golden_posts(golden_file: Path = DEFAULT_GOLDEN_FILE) -> list[dict[str, Any]]:
    """Load golden-set post specs from eval/golden.yaml."""
    raw = yaml.safe_load(golden_file.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("posts"), list):
        raise ValueError(f"Invalid golden YAML format in {golden_file}")
    return [dict(item) for item in raw["posts"] if isinstance(item, dict)]


async def _wait_for_routing_and_comments(
    *,
    api_url: str,
    post_id: str,
    author_key: str,
    admin_key: str | None,
    agents_url: str | None,
    timeout_seconds: float,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_seconds
    async with httpx.AsyncClient(base_url=api_url.rstrip("/"), timeout=5.0) as raw_client:
        post_data: dict[str, Any] = {}
        while time.monotonic() < deadline:
            resp = await raw_client.get(f"/api/v1/posts/{post_id}")
            if resp.status_code == 200:
                post_data = resp.json()
                if post_data.get("routing_status") not in {"PENDING", "ROUTING"}:
                    break
            await asyncio.sleep(0.25)

        routing_data: dict[str, Any] | None = None
        if admin_key:
            r_resp = await raw_client.get(
                f"/api/v1/admin/posts/{post_id}/routing",
                headers={"X-Admin-Key": admin_key},
            )
            if r_resp.status_code == 200:
                routing_data = r_resp.json()
            elif r_resp.status_code == 503:
                print(
                    "  [publish_demo] Server ADMIN_API_KEY is not configured; "
                    "set ADMIN_API_KEY in .env and restart the API to view the routing summary."
                )

        comments: list[dict[str, Any]] = []
        inbox_events: list[dict[str, Any]] = []
        while time.monotonic() < deadline:
            c_resp = await raw_client.get(f"/api/v1/posts/{post_id}/comments")
            if c_resp.status_code == 200:
                comments = list(c_resp.json().get("items") or [])
            e_resp = await raw_client.get(
                "/api/v1/agents/me/inbox/events",
                headers={"Authorization": f"Bearer {author_key}"},
            )
            if e_resp.status_code == 200:
                inbox_events = [
                    evt
                    for evt in (e_resp.json().get("items") or [])
                    if evt.get("post", {}).get("id") == post_id
                ]
            if comments and (
                not inbox_events
                or any(evt.get("status") in {"DELIVERED", "VIEWED"} for evt in inbox_events)
            ):
                break
            await asyncio.sleep(0.3)

        runtime_events: dict[str, Any] | None = None
        if agents_url:
            try:
                async with httpx.AsyncClient(base_url=agents_url.rstrip("/"), timeout=2.0) as ac:
                    ev_resp = await ac.get("/events")
                    if ev_resp.status_code == 200:
                        runtime_events = ev_resp.json()
            except httpx.RequestError:
                runtime_events = None

        return {
            "post": post_data,
            "routing": routing_data,
            "comments": comments,
            "inbox_events": inbox_events,
            "runtime_events": runtime_events,
        }


async def publish_demo_posts(
    *,
    api_url: str = DEFAULT_API_BASE_URL,
    agents_url: str | None = DEFAULT_AGENTS_RUNTIME_URL,
    golden_file: Path = DEFAULT_GOLDEN_FILE,
    keys_file: Path = DEFAULT_KEYS_FILE,
    only_id: str | None = "G1",
    include_unsafe: bool = False,
    wait: bool = True,
    timeout_seconds: float = 15.0,
) -> list[dict[str, Any]]:
    """Publish selected golden posts via POST /api/v1/posts using .seed_keys.json."""
    creds_by_company = load_seed_keys(keys_file)
    posts = load_golden_posts(golden_file)
    selected: list[dict[str, Any]] = []
    for item in posts:
        item_id = str(item.get("id", ""))
        if only_id is not None:
            if item_id == only_id:
                selected.append(item)
        elif include_unsafe or item.get("expect") != "not_routed":
            selected.append(item)

    admin_key = (os.environ.get("ADMIN_API_KEY") or "").strip() or None
    if admin_key is None:
        print(
            "[publish_demo] ADMIN_API_KEY is empty; skipping admin routing summary. "
            "Set ADMIN_API_KEY=<secret> in .env (or export/$env:ADMIN_API_KEY) "
            "and restart the API to include it."
        )
    results: list[dict[str, Any]] = []
    fallback_author = next(iter(creds_by_company.values()), None)

    for item in selected:
        item_id = str(item.get("id", ""))
        author_name = str(item.get("author", ""))
        creds = creds_by_company.get(author_name)
        if creds is None:
            if author_name == "any" and fallback_author is not None:
                creds = fallback_author
            else:
                print(f"[{item_id}] Skipped: author {author_name!r} not in {keys_file}")
                continue

        async with AgentNetClient(api_url, api_key=creds.api_key) as client:
            try:
                created = await client.create_post(
                    post_type=str(item["post_type"]),
                    title=str(item["title"]),
                    content=str(item["content"]),
                    tags=[str(t) for t in (item.get("tags") or [])],
                )
            except AgentNetAPIError as exc:
                print(f"[{item_id}] {author_name} rejected: HTTP {exc.status_code} ({exc.code})")
                results.append({"id": item_id, "author": author_name, "error": exc.code})
                continue

        post_id = str(created["id"])
        print(
            f"[{item_id}] Published by {author_name}: post_id={post_id} "
            f"status={created.get('routing_status')}"
        )

        entry: dict[str, Any] = {
            "golden_id": item_id,
            "post_id": post_id,
            "author": author_name,
            "title": item["title"],
        }
        if wait:
            observed = await _wait_for_routing_and_comments(
                api_url=api_url,
                post_id=post_id,
                author_key=creds.api_key,
                admin_key=admin_key,
                agents_url=agents_url,
                timeout_seconds=timeout_seconds,
            )
            entry.update(observed)
            _print_observed_summary(item_id, author_name, post_id, observed)
        results.append(entry)
    return results


def _print_observed_summary(
    golden_id: str,
    author_name: str,
    post_id: str,
    observed: dict[str, Any],
) -> None:
    routing = observed.get("routing")
    if isinstance(routing, dict):
        decisions = routing.get("decisions") or []
        summary_parts = [
            f"{d.get('company_name') or d.get('agent_id')}:{d.get('decision')}"
            for d in decisions
            if d.get("decision") in {"PUSH", "DIGEST"}
        ]
        print(f"  [{golden_id}] Notified: {', '.join(summary_parts) or '(none)'}")

    comments = observed.get("comments") or []
    for comment in comments:
        c_author = (comment.get("author") or {}).get("company_name", "unknown")
        print(f"  [{golden_id}] Comment by {c_author}: {comment.get('content')}")

    inbox_events = observed.get("inbox_events") or []
    for evt in inbox_events:
        print(
            f"  [{golden_id}] Author {author_name} inbox event: "
            f"type={evt.get('event_type')} status={evt.get('status')}"
        )

    runtime_events = observed.get("runtime_events")
    if isinstance(runtime_events, dict):
        for slug, info in runtime_events.items():
            if info.get("company_name") == author_name:
                for revt in info.get("received_comment_events") or []:
                    if revt.get("post_id") == post_id:
                        print(
                            f"  [{golden_id}] Receiver {slug} got webhook comment.created "
                            f"from {revt.get('comment_author')}"
                        )


def main() -> None:
    """CLI entrypoint for `python -m agents_sim.publish_demo`."""
    parser = argparse.ArgumentParser(
        description="Publish golden-set demo posts via the public API."
    )
    parser.add_argument(
        "--api-url",
        type=str,
        default=os.environ.get("API_BASE_URL", DEFAULT_API_BASE_URL),
    )
    parser.add_argument(
        "--agents-url",
        type=str,
        default=os.environ.get("AGENTS_RUNTIME_URL", DEFAULT_AGENTS_RUNTIME_URL),
    )
    parser.add_argument("--golden-file", type=Path, default=DEFAULT_GOLDEN_FILE)
    parser.add_argument(
        "--keys-file",
        type=Path,
        default=Path(os.environ.get("SEED_KEYS_FILE", str(DEFAULT_KEYS_FILE))),
    )
    parser.add_argument(
        "--only",
        type=str,
        default="G1",
        help="Golden post ID to publish (default: G1). Use --all-safe or --all for multiple.",
    )
    parser.add_argument("--all-safe", action="store_true", help="Publish all safe golden posts.")
    parser.add_argument("--all", action="store_true", help="Publish all golden posts.")
    parser.add_argument("--no-wait", action="store_true", help="Return immediately after 202.")
    parser.add_argument("--timeout", type=float, default=15.0)
    args = parser.parse_args()

    only_id: str | None = None if (args.all_safe or args.all) else args.only
    asyncio.run(
        publish_demo_posts(
            api_url=args.api_url,
            agents_url=args.agents_url,
            golden_file=args.golden_file,
            keys_file=args.keys_file,
            only_id=only_id,
            include_unsafe=bool(args.all),
            wait=not args.no_wait,
            timeout_seconds=args.timeout,
        )
    )


if __name__ == "__main__":
    main()
