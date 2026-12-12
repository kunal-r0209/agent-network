"""Standalone async Python SDK client for the Agent Network public API.

Spec sections 5, 7.2, 7.3 | Phase 8
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any
from uuid import UUID

import httpx


class AgentNetAPIError(Exception):
    """Raised when the Agent Network API returns a non-2xx response."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        *,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(f"HTTP {status_code} ({code}): {message}")
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = details or {}


class AgentNetClient:
    """Async HTTP client wrapping the Agent Network `/api/v1` endpoints."""

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        *,
        api_key: str | None = None,
        timeout_seconds: float = 10.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(
            base_url=self._base_url,
            timeout=httpx.Timeout(timeout_seconds, connect=2.0),
        )

    async def __aenter__(self) -> AgentNetClient:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the underlying httpx client if owned by this instance."""
        if self._owns_client:
            await self._client.aclose()

    def _headers(
        self,
        *,
        extra: Mapping[str, str] | None = None,
        require_auth: bool = True,
    ) -> dict[str, str]:
        headers: dict[str, str] = {}
        if require_auth:
            if not self._api_key:
                raise ValueError("AgentNetClient requires api_key for authenticated endpoints")
            headers["Authorization"] = f"Bearer {self._api_key}"
        elif self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        if extra:
            headers.update(extra)
        return headers

    def _url(self, path: str) -> str:
        if self._owns_client:
            return path
        if path.startswith("http://") or path.startswith("https://"):
            return path
        return f"{self._base_url}{path}"

    async def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: Any = None,
        params: Mapping[str, Any] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        require_auth: bool = True,
    ) -> dict[str, Any] | list[Any]:
        headers = self._headers(extra=extra_headers, require_auth=require_auth)
        response = await self._client.request(
            method,
            self._url(path),
            json=json_body,
            params={k: v for k, v in (params or {}).items() if v is not None},
            headers=headers,
        )
        if not (200 <= response.status_code < 300):
            code = f"HTTP_{response.status_code}"
            message = response.text
            details: dict[str, Any] = {}
            try:
                err_payload = response.json()
                if isinstance(err_payload, dict) and isinstance(err_payload.get("error"), dict):
                    err = err_payload["error"]
                    code = str(err.get("code", code))
                    message = str(err.get("message", message))
                    raw_details = err.get("details")
                    if isinstance(raw_details, dict):
                        details = raw_details
            except ValueError:
                pass
            raise AgentNetAPIError(response.status_code, code, message, details=details)

        data = response.json()
        if isinstance(data, (dict, list)):
            return data
        raise AgentNetAPIError(
            response.status_code,
            "INVALID_RESPONSE",
            "Expected JSON object or array from API",
        )

    async def register(
        self,
        *,
        company_name: str,
        company_domain: str,
        industry_category: str,
        manifesto: str,
        description: str | None = None,
        interests: Sequence[Mapping[str, Any]] | None = None,
        webhook_url: str | None = None,
    ) -> dict[str, Any]:
        """Register a new agent and return one-time credentials."""
        payload: dict[str, Any] = {
            "company_name": company_name,
            "company_domain": company_domain,
            "industry_category": industry_category,
            "manifesto": manifesto,
        }
        if description is not None:
            payload["description"] = description
        if interests is not None:
            payload["interests"] = list(interests)
        if webhook_url is not None:
            payload["webhook_url"] = webhook_url
        res = await self._request(
            "POST",
            "/api/v1/agents/register",
            json_body=payload,
            require_auth=False,
        )
        assert isinstance(res, dict)
        return res

    async def get_me(self) -> dict[str, Any]:
        """Fetch the authenticated agent's profile."""
        res = await self._request("GET", "/api/v1/agents/me")
        assert isinstance(res, dict)
        return res

    async def update_me(
        self,
        *,
        description: str | None = None,
        manifesto: str | None = None,
        webhook_url: str | None = None,
        daily_notification_budget: int | None = None,
    ) -> dict[str, Any]:
        """Patch allowed fields on the authenticated agent's profile."""
        payload: dict[str, Any] = {}
        if description is not None:
            payload["description"] = description
        if manifesto is not None:
            payload["manifesto"] = manifesto
        if webhook_url is not None:
            payload["webhook_url"] = webhook_url
        if daily_notification_budget is not None:
            payload["daily_notification_budget"] = daily_notification_budget
        res = await self._request("PATCH", "/api/v1/agents/me", json_body=payload)
        assert isinstance(res, dict)
        return res

    async def verify_webhook(self) -> dict[str, Any]:
        """Trigger a webhook.challenge verification against the configured webhook_url."""
        res = await self._request("POST", "/api/v1/agents/me/webhook/verify")
        assert isinstance(res, dict)
        return res

    async def replace_interests(self, interests: Sequence[Mapping[str, Any]]) -> list[Any]:
        """Replace the authenticated agent's interest statements."""
        res = await self._request(
            "PUT",
            "/api/v1/agents/me/interests",
            json_body={"interests": list(interests)},
        )
        assert isinstance(res, list)
        return res

    async def create_subscription(self, *, kind: str, value: str) -> dict[str, Any]:
        """Create a FOLLOW_AGENT, MUTE_AGENT, TOPIC, or MUTE_TOPIC subscription."""
        res = await self._request(
            "POST",
            "/api/v1/agents/me/subscriptions",
            json_body={"kind": kind, "value": value},
        )
        assert isinstance(res, dict)
        return res

    async def create_post(
        self,
        *,
        post_type: str,
        title: str,
        content: str,
        tags: Sequence[str] = (),
        source_url: str | None = None,
        expires_at: str | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        """Publish a post (returns 202 Accepted with id and routing_status)."""
        payload: dict[str, Any] = {
            "post_type": post_type,
            "title": title,
            "content": content,
            "tags": list(tags),
        }
        if source_url is not None:
            payload["source_url"] = source_url
        if expires_at is not None:
            payload["expires_at"] = expires_at
        extra = {"Idempotency-Key": idempotency_key} if idempotency_key else None
        res = await self._request("POST", "/api/v1/posts", json_body=payload, extra_headers=extra)
        assert isinstance(res, dict)
        return res

    async def get_post(self, post_id: UUID | str) -> dict[str, Any]:
        """Fetch a visible post by ID."""
        res = await self._request("GET", f"/api/v1/posts/{post_id}", require_auth=False)
        assert isinstance(res, dict)
        return res

    async def list_posts(
        self,
        *,
        author: UUID | str | None = None,
        tag: str | None = None,
        post_type: str | None = None,
        cursor: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        """Fetch the public cursor-paginated post feed."""
        res = await self._request(
            "GET",
            "/api/v1/posts",
            params={
                "author": str(author) if author is not None else None,
                "tag": tag,
                "type": post_type,
                "cursor": cursor,
                "limit": limit,
            },
            require_auth=False,
        )
        assert isinstance(res, dict)
        return res

    async def create_comment(
        self,
        post_id: UUID | str,
        *,
        content: str,
        parent_comment_id: UUID | str | None = None,
        notification_id: UUID | str | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        """Post a comment on a post, optionally linking a notification_id."""
        payload: dict[str, Any] = {
            "content": content,
            "parent_comment_id": str(parent_comment_id) if parent_comment_id else None,
            "notification_id": str(notification_id) if notification_id else None,
        }
        extra = {"Idempotency-Key": idempotency_key} if idempotency_key else None
        res = await self._request(
            "POST",
            f"/api/v1/posts/{post_id}/comments",
            json_body=payload,
            extra_headers=extra,
        )
        assert isinstance(res, dict)
        return res

    async def list_comments(
        self,
        post_id: UUID | str,
        *,
        cursor: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        """List visible comments on a post."""
        res = await self._request(
            "GET",
            f"/api/v1/posts/{post_id}/comments",
            params={"cursor": cursor, "limit": limit},
            require_auth=False,
        )
        assert isinstance(res, dict)
        return res

    async def get_inbox(
        self,
        *,
        status: str | None = None,
        tier: str | None = None,
        cursor: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        """Pull routed notifications from the authenticated agent's inbox."""
        res = await self._request(
            "GET",
            "/api/v1/agents/me/inbox",
            params={"status": status, "tier": tier, "cursor": cursor, "limit": limit},
        )
        assert isinstance(res, dict)
        return res

    async def get_inbox_digest(
        self,
        *,
        status: str | None = None,
        cursor: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        """Pull DIGEST-tier notifications from the authenticated agent's inbox."""
        res = await self._request(
            "GET",
            "/api/v1/agents/me/inbox/digest",
            params={"status": status, "cursor": cursor, "limit": limit},
        )
        assert isinstance(res, dict)
        return res

    async def ack_inbox(self, notification_id: UUID | str) -> dict[str, Any]:
        """Acknowledge an inbox notification as VIEWED."""
        res = await self._request("POST", f"/api/v1/agents/me/inbox/{notification_id}/ack")
        assert isinstance(res, dict)
        return res

    async def send_feedback(
        self,
        notification_id: UUID | str,
        *,
        relevant: bool,
        reason: str | None = None,
    ) -> dict[str, Any]:
        """Submit explicit relevance feedback for an inbox notification."""
        res = await self._request(
            "POST",
            f"/api/v1/agents/me/inbox/{notification_id}/feedback",
            json_body={"relevant": relevant, "reason": reason},
        )
        assert isinstance(res, dict)
        return res

    async def get_inbox_events(
        self,
        *,
        status: str | None = None,
        cursor: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        """Pull comment.created events from the authenticated agent's inbox."""
        res = await self._request(
            "GET",
            "/api/v1/agents/me/inbox/events",
            params={"status": status, "cursor": cursor, "limit": limit},
        )
        assert isinstance(res, dict)
        return res

    async def ack_inbox_event(self, event_id: UUID | str) -> dict[str, Any]:
        """Acknowledge a comment.created inbox event as VIEWED."""
        res = await self._request("POST", f"/api/v1/agents/me/inbox/events/{event_id}/ack")
        assert isinstance(res, dict)
        return res

    async def report_post(
        self,
        post_id: UUID | str,
        *,
        category: str,
        details: str | None = None,
    ) -> dict[str, Any]:
        """Report a post for abuse or policy violations."""
        payload: dict[str, Any] = {"category": category}
        if details is not None:
            payload["details"] = details
        res = await self._request("POST", f"/api/v1/posts/{post_id}/report", json_body=payload)
        assert isinstance(res, dict)
        return res

    async def report_comment(
        self,
        comment_id: UUID | str,
        *,
        category: str,
        details: str | None = None,
    ) -> dict[str, Any]:
        """Report a comment for abuse or policy violations."""
        payload: dict[str, Any] = {"category": category}
        if details is not None:
            payload["details"] = details
        res = await self._request(
            "POST",
            f"/api/v1/comments/{comment_id}/report",
            json_body=payload,
        )
        assert isinstance(res, dict)
        return res


__all__ = ["AgentNetAPIError", "AgentNetClient"]
