"""Webhook URL SSRF validation, delivery-time DNS pinning, and domain matching.

Spec sections 5.1, 7.1 | Phase 3, 7
"""

from __future__ import annotations

import asyncio
import ipaddress
import socket
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from urllib.parse import urlsplit, urlunsplit

import httpx

IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address
ResolverFn = Callable[[str, int], Awaitable[Sequence[IPAddress]]]

_CGNAT_NETWORK = ipaddress.IPv4Network("100.64.0.0/10")
_BLOCKED_HOST_SUFFIXES = (".localhost", ".local", ".internal")
MAX_WEBHOOK_URL_LENGTH = 2048


class SSRFValidationError(ValueError):
    """Raised when a webhook URL fails syntactic or SSRF safety validation."""


@dataclass(frozen=True, slots=True)
class PinnedWebhookTarget:
    """Validated webhook request target with resolved IP pinning metadata."""

    original_url: str
    pinned_url: str
    host_header: str
    sni_hostname: str | None
    pinned_ip: str | None
    is_https: bool


def is_blocked_ip(ip: IPAddress) -> bool:
    """Return True if an IP address is loopback, private, link-local, or non-global."""
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None and is_blocked_ip(ip.ipv4_mapped):
            return True
        if ip.sixtofour is not None and is_blocked_ip(ip.sixtofour):
            return True
    if isinstance(ip, ipaddress.IPv4Address) and ip in _CGNAT_NETWORK:
        return True
    return bool(
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
        or not ip.is_global
    )


async def default_resolve_host(host: str, port: int) -> list[IPAddress]:
    """Resolve a hostname to IPv4/IPv6 addresses using the event loop resolver."""
    loop = asyncio.get_running_loop()
    infos = await loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    addresses: list[IPAddress] = []
    for info in infos:
        raw_ip = str(info[4][0]).split("%", maxsplit=1)[0]
        addresses.append(ipaddress.ip_address(raw_ip))
    return addresses


def _parse_and_validate_syntax(url: str) -> tuple[str, str, str, int | None, str, str]:
    cleaned = url.strip()
    if not cleaned or len(cleaned) > MAX_WEBHOOK_URL_LENGTH:
        raise SSRFValidationError(
            f"Webhook URL must be between 1 and {MAX_WEBHOOK_URL_LENGTH} characters"
        )
    if any(ch.isspace() or ord(ch) < 32 for ch in cleaned):
        raise SSRFValidationError("Webhook URL must not contain whitespace or control characters")

    parsed = urlsplit(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        raise SSRFValidationError("Webhook URL scheme must be http or https")
    if parsed.username is not None or parsed.password is not None:
        raise SSRFValidationError("Webhook URL must not contain embedded credentials")
    if parsed.fragment:
        raise SSRFValidationError("Webhook URL must not contain a fragment")

    hostname = parsed.hostname
    if not hostname:
        raise SSRFValidationError("Webhook URL must include a hostname")
    if "%" in hostname:
        raise SSRFValidationError("Webhook URL hostname must not contain zone identifiers")

    try:
        port = parsed.port
    except ValueError as exc:
        raise SSRFValidationError("Webhook URL contains an invalid port") from exc

    if port is not None and not (1 <= port <= 65535):
        raise SSRFValidationError("Webhook URL port must be between 1 and 65535")

    return (
        cleaned,
        scheme,
        hostname,
        port,
        parsed.netloc,
        urlunsplit((scheme, parsed.netloc, parsed.path, parsed.query, "")),
    )


def _format_pinned_netloc(ip: IPAddress, port: int | None) -> str:
    host_part = f"[{ip}]" if isinstance(ip, ipaddress.IPv6Address) else str(ip)
    return f"{host_part}:{port}" if port is not None else host_part


async def resolve_and_pin_webhook_url(
    url: str,
    *,
    allow_private: bool = False,
    resolver: ResolverFn | None = None,
) -> PinnedWebhookTarget:
    """Validate webhook URL, resolve DNS at send time, check all IPs, and pin connect target."""
    cleaned, scheme, hostname, port, netloc, normalized_url = _parse_and_validate_syntax(url)
    is_https = scheme == "https"

    if allow_private:
        return PinnedWebhookTarget(
            original_url=cleaned,
            pinned_url=normalized_url,
            host_header=netloc,
            sni_hostname=hostname if is_https else None,
            pinned_ip=None,
            is_https=is_https,
        )

    norm_host = hostname.rstrip(".").lower()
    if not norm_host or norm_host == "localhost" or norm_host.endswith(_BLOCKED_HOST_SUFFIXES):
        raise SSRFValidationError("Webhook URL host points to a blocked local hostname")

    try:
        literal_ip = ipaddress.ip_address(norm_host)
    except ValueError:
        literal_ip = None

    if literal_ip is not None:
        if is_blocked_ip(literal_ip):
            raise SSRFValidationError(
                "Webhook URL must not target private, loopback, or link-local IP addresses"
            )
        return PinnedWebhookTarget(
            original_url=cleaned,
            pinned_url=normalized_url,
            host_header=netloc,
            sni_hostname=None,
            pinned_ip=str(literal_ip),
            is_https=is_https,
        )

    resolve_fn = resolver or default_resolve_host
    target_port = port if port is not None else (443 if is_https else 80)
    try:
        resolved_ips = await resolve_fn(norm_host, target_port)
    except OSError as exc:
        raise SSRFValidationError("Webhook URL hostname could not be resolved") from exc

    if not resolved_ips:
        raise SSRFValidationError("Webhook URL hostname resolved to no IP addresses")

    for ip in resolved_ips:
        if is_blocked_ip(ip):
            raise SSRFValidationError(
                "Webhook URL hostname resolves to a blocked private or non-global IP address"
            )

    chosen_ip = next(
        (ip for ip in resolved_ips if isinstance(ip, ipaddress.IPv4Address)),
        resolved_ips[0],
    )
    parsed = urlsplit(normalized_url)
    pinned_netloc = _format_pinned_netloc(chosen_ip, port)
    pinned_url = urlunsplit((scheme, pinned_netloc, parsed.path, parsed.query, ""))
    return PinnedWebhookTarget(
        original_url=cleaned,
        pinned_url=pinned_url,
        host_header=netloc,
        sni_hostname=norm_host if is_https else None,
        pinned_ip=str(chosen_ip),
        is_https=is_https,
    )


async def validate_webhook_url(
    url: str,
    *,
    allow_private: bool = False,
    resolver: ResolverFn | None = None,
) -> str:
    """Validate webhook URL structure and block private/loopback/link-local destinations."""
    target = await resolve_and_pin_webhook_url(
        url,
        allow_private=allow_private,
        resolver=resolver,
    )
    return target.original_url


async def send_pinned_webhook(
    url: str,
    *,
    content: bytes,
    headers: Mapping[str, str],
    timeout: httpx.Timeout,
    allow_private: bool = False,
    resolver: ResolverFn | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> httpx.Response:
    """Resolve and validate webhook DNS at send time, then POST to the pinned IP."""
    target = await resolve_and_pin_webhook_url(
        url,
        allow_private=allow_private,
        resolver=resolver,
    )
    request_headers = dict(headers)
    if target.pinned_url != target.original_url:
        request_headers["Host"] = target.host_header

    extensions: dict[str, object] | None = None
    if target.is_https and target.sni_hostname and target.pinned_url != target.original_url:
        extensions = {"sni_hostname": target.sni_hostname}

    if http_client is not None:
        return await http_client.post(
            target.pinned_url,
            content=content,
            headers=request_headers,
            timeout=timeout,
            follow_redirects=False,
            extensions=extensions,
        )

    async with httpx.AsyncClient(timeout=timeout, follow_redirects=False) as client:
        return await client.post(
            target.pinned_url,
            content=content,
            headers=request_headers,
            extensions=extensions,
        )


def webhook_host_matches_domain(webhook_url: str, company_domain: str) -> bool:
    """Return True if webhook URL host equals or is a strict subdomain of company_domain."""
    parsed = urlsplit(webhook_url.strip())
    if not parsed.hostname:
        return False
    host = parsed.hostname.rstrip(".").lower()
    domain = company_domain.strip().rstrip(".").lower()
    if not host or not domain:
        return False
    try:
        ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        return False
    return host == domain or host.endswith(f".{domain}")
