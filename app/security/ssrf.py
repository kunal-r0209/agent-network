"""Webhook URL SSRF validation and domain matching.

Spec sections 5.1, 7.1 | Phase 3, 7
"""

from __future__ import annotations

import asyncio
import ipaddress
import socket
from collections.abc import Awaitable, Callable, Sequence
from urllib.parse import urlsplit

IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address
ResolverFn = Callable[[str, int], Awaitable[Sequence[IPAddress]]]

_CGNAT_NETWORK = ipaddress.IPv4Network("100.64.0.0/10")
_BLOCKED_HOST_SUFFIXES = (".localhost", ".local", ".internal")
MAX_WEBHOOK_URL_LENGTH = 2048


class SSRFValidationError(ValueError):
    """Raised when a webhook URL fails syntactic or SSRF safety validation."""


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


async def validate_webhook_url(
    url: str,
    *,
    allow_private: bool = False,
    resolver: ResolverFn | None = None,
) -> str:
    """Validate webhook URL structure and block private/loopback/link-local destinations."""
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

    if allow_private:
        return cleaned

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
        return cleaned

    resolve_fn = resolver or default_resolve_host
    target_port = port if port is not None else (443 if scheme == "https" else 80)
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

    return cleaned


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
