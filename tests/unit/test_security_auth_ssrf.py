"""Offline unit tests for API keys, Fernet encryption, HMAC, SSRF, caps, and log redaction."""

from __future__ import annotations

import base64
import hashlib
import ipaddress
import os
import re
from typing import Any

import pytest
from cryptography.fernet import Fernet
from pydantic_settings import SettingsConfigDict

from app.config import Settings
from app.logging import redact_sensitive_data, sanitize_validation_errors
from app.providers import MockLLMClient, ProviderTimeoutError
from app.security.auth import (
    SecretEncryptionError,
    decrypt_webhook_secret,
    encrypt_webhook_secret,
    generate_api_key,
    generate_webhook_secret,
    hash_api_key,
    parse_api_key,
    verify_admin_key,
    verify_api_key,
)
from app.security.hmac import InvalidSignature, sign_webhook, verify_webhook
from app.security.ssrf import (
    IPAddress,
    SSRFValidationError,
    validate_webhook_url,
    webhook_host_matches_domain,
)
from app.services.agents import split_manifesto_fallback, split_manifesto_to_interests


class _IsolatedSettings(Settings):
    model_config = SettingsConfigDict(env_file=None, extra="ignore")


def test_config_defaults_are_secure_by_default() -> None:
    settings = _IsolatedSettings()
    assert settings.ALLOW_PRIVATE_WEBHOOKS is False
    assert settings.AUTO_APPROVE_DEMO is False
    assert settings.ADMIN_API_KEY is None
    assert settings.SECRET_ENCRYPTION_KEY is None


def test_api_key_generation_hashing_and_maxsplit_parsing() -> None:
    generated = generate_api_key()
    assert generated.full_key.startswith("an_live_")
    assert 1 <= len(generated.prefix) <= 12
    assert generated.key_hash == hashlib.sha256(generated.full_key.encode("utf-8")).hexdigest()
    assert re.fullmatch(r"[0-9a-f]{64}", generated.key_hash)

    parsed = parse_api_key(generated.full_key)
    assert parsed is not None
    assert parsed.prefix == generated.prefix
    assert len(parsed.secret) >= 43  # >= 32 bytes base64url randomness

    assert verify_api_key(generated.full_key, generated.key_hash) is True
    assert verify_api_key(generated.full_key + "x", generated.key_hash) is False

    # Secret containing underscores must parse cleanly using maxsplit=3
    underscore_key = "an_live_abc123def4_part_one_part_two_secret_with_underscores"
    parsed_underscore = parse_api_key(underscore_key)
    assert parsed_underscore is not None
    assert parsed_underscore.prefix == "abc123def4"
    assert parsed_underscore.secret == "part_one_part_two_secret_with_underscores"
    assert verify_api_key(underscore_key, hash_api_key(underscore_key)) is True

    # Invalid formats
    assert parse_api_key("an_test_abc123_secret") is None
    assert parse_api_key("an_live_toolongprefix123_secret") is None
    assert parse_api_key("an_live_abc123_") is None
    assert parse_api_key("not_a_key") is None

    assert verify_admin_key("admin-secret", "admin-secret") is True
    assert verify_admin_key("wrong", "admin-secret") is False


def test_webhook_secret_fernet_encryption_and_missing_key_errors() -> None:
    secret = generate_webhook_secret()
    assert secret.startswith("whsec_")
    assert len(secret) >= 49

    # Valid Fernet key
    fernet_key = Fernet.generate_key().decode()
    encrypted = encrypt_webhook_secret(secret, fernet_key)
    assert isinstance(encrypted, bytes)
    assert secret.encode("utf-8") not in encrypted
    assert decrypt_webhook_secret(encrypted, fernet_key) == secret

    # Valid standard base64 32-byte key (e.g., openssl rand -base64 32)
    std_key = base64.b64encode(os.urandom(32)).decode()
    encrypted_std = encrypt_webhook_secret(secret, std_key)
    assert decrypt_webhook_secret(encrypted_std, std_key) == secret

    # Missing or malformed SECRET_ENCRYPTION_KEY fails clearly at use time
    for bad_key in (None, "", "   ", "not-base64!", base64.b64encode(b"short").decode()):
        with pytest.raises(SecretEncryptionError, match="SECRET_ENCRYPTION_KEY"):
            encrypt_webhook_secret(secret, bad_key)
        with pytest.raises(SecretEncryptionError, match="SECRET_ENCRYPTION_KEY"):
            decrypt_webhook_secret(encrypted, bad_key)

    # Wrong key fails decryption
    other_key = Fernet.generate_key().decode()
    with pytest.raises(SecretEncryptionError, match="Failed to decrypt"):
        decrypt_webhook_secret(encrypted, other_key)


def test_webhook_hmac_sign_and_verify() -> None:
    secret = "whsec_test_secret_123"
    body = b'{"event_id":"evt_1","type":"webhook.challenge","challenge":"abc"}'
    headers = sign_webhook(secret, body, delivery_id="dlv_1", timestamp=1_700_000_000)

    # Case-insensitive header lookup
    lower_headers = {k.lower(): v for k, v in headers.items()}
    delivery = verify_webhook(secret, lower_headers, body, now=1_700_000_050)
    assert delivery == "dlv_1"

    with pytest.raises(InvalidSignature, match="stale timestamp"):
        verify_webhook(secret, headers, body, now=1_700_000_400, max_age=300)

    bad_headers = {**headers, "X-AgentNet-Signature": "v1=" + ("0" * 64)}
    with pytest.raises(InvalidSignature, match="bad signature"):
        verify_webhook(secret, bad_headers, body, now=1_700_000_050)

    with pytest.raises(InvalidSignature, match="missing"):
        verify_webhook(secret, {}, body, now=1_700_000_050)


async def test_ssrf_validator_blocks_private_and_allows_public_or_demo() -> None:
    async def _public_resolver(_host: str, _port: int) -> list[IPAddress]:
        return [ipaddress.ip_address("93.184.216.34")]

    async def _private_resolver(_host: str, _port: int) -> list[IPAddress]:
        return [ipaddress.ip_address("10.0.0.5")]

    async def _failing_resolver(_host: str, _port: int) -> list[IPAddress]:
        raise OSError("DNS lookup failed")

    # Public hostname and public IP succeed
    assert (
        await validate_webhook_url(
            "https://agent.phonepe.com/v1/events",
            allow_private=False,
            resolver=_public_resolver,
        )
        == "https://agent.phonepe.com/v1/events"
    )
    assert (
        await validate_webhook_url("https://93.184.216.34/webhook", allow_private=False)
        == "https://93.184.216.34/webhook"
    )

    blocked_urls = [
        "ftp://example.com/hook",
        "file:///etc/passwd",
        "https://user:pass@example.com/hook",
        "https://example.com/hook#frag",
        "http://localhost:8000/hook",
        "https://api.localhost/hook",
        "https://svc.local/hook",
        "https://meta.internal/hook",
        "http://127.0.0.1:9000/hook",
        "http://[::1]:9000/hook",
        "http://10.1.2.3/hook",
        "http://172.16.0.10/hook",
        "http://192.168.1.50/hook",
        "http://169.254.169.254/latest/meta-data",
        "http://100.64.0.1/hook",
        "http://0.0.0.0/hook",
        "http://[::ffff:127.0.0.1]/hook",
    ]
    for bad_url in blocked_urls:
        with pytest.raises(SSRFValidationError):
            await validate_webhook_url(bad_url, allow_private=False, resolver=_public_resolver)

    with pytest.raises(SSRFValidationError, match="blocked private"):
        await validate_webhook_url(
            "https://rebind.attacker.com/hook",
            allow_private=False,
            resolver=_private_resolver,
        )
    with pytest.raises(SSRFValidationError, match="could not be resolved"):
        await validate_webhook_url(
            "https://missing.example.invalid/hook",
            allow_private=False,
            resolver=_failing_resolver,
        )

    # Local demo mode permits loopback/private HTTP(S) but still rejects non-HTTP(S) & creds
    assert (
        await validate_webhook_url("http://127.0.0.1:9000/hook", allow_private=True)
        == "http://127.0.0.1:9000/hook"
    )
    with pytest.raises(SSRFValidationError):
        await validate_webhook_url("ftp://127.0.0.1/hook", allow_private=True)
    with pytest.raises(SSRFValidationError):
        await validate_webhook_url("http://user:pw@127.0.0.1/hook", allow_private=True)


def test_webhook_host_matches_domain() -> None:
    assert webhook_host_matches_domain("https://phonepe.com/hook", "phonepe.com") is True
    assert webhook_host_matches_domain("https://agent.phonepe.com/hook", "phonepe.com") is True
    assert webhook_host_matches_domain("https://a.b.phonepe.com/hook", "phonepe.com") is True
    assert webhook_host_matches_domain("https://evilphonepe.com/hook", "phonepe.com") is False
    assert webhook_host_matches_domain("https://phonepe.com.evil.com/hook", "phonepe.com") is False
    assert webhook_host_matches_domain("https://127.0.0.1/hook", "phonepe.com") is False


async def test_manifesto_splitting_caps_and_untrusted_separation() -> None:
    manifesto = (
        "We look for festive offers from food delivery, e-commerce and travel brands "
        "that we can attach UPI cashback to, and for bank and credit card tie-ups."
    )
    fallback = split_manifesto_fallback(manifesto)
    assert 3 <= len(fallback) <= 6
    assert all(len(item) <= 300 for item in fallback)

    # Unscripted MockLLMClient falls back cleanly and never injects manifesto into system prompt
    unscripted = MockLLMClient()
    res_unscripted = await split_manifesto_to_interests(manifesto, unscripted)
    assert len(res_unscripted) >= 3
    assert len(unscripted.calls) == 1
    assert manifesto not in unscripted.calls[0].system
    assert manifesto in unscripted.calls[0].user

    # Scripted LLM returning > 10 items and > 300 chars gets clamped to <= 10 and <= 300
    long_item = " ".join(["cashback"] * 80)
    oversized = [f"Interest {i}" for i in range(12)]
    oversized[0] = long_item
    scripted = MockLLMClient(responses=[{"interests": oversized}])
    res_clamped = await split_manifesto_to_interests(manifesto, scripted)
    assert len(res_clamped) == 10
    assert all(len(item) <= 300 for item in res_clamped)

    # Timeout falls back deterministically
    failing = MockLLMClient(responses=[ProviderTimeoutError("timed out")])
    res_timeout = await split_manifesto_to_interests(manifesto, failing)
    assert res_timeout == fallback


def test_secret_redaction_for_logs_and_validation_errors() -> None:
    payload = {
        "Authorization": "Bearer an_live_abc123_mysecret",
        "x-admin-key": "top-admin-secret",
        "nested": {
            "api_key": "an_live_def456_othersecret",
            "webhook_secret": "whsec_secret999",
            "note": "raw token an_live_abc123_leak and whsec_leak2 here",
        },
    }
    redacted = redact_sensitive_data(payload)
    serialized = repr(redacted)
    assert "mysecret" not in serialized
    assert "top-admin-secret" not in serialized
    assert "othersecret" not in serialized
    assert "secret999" not in serialized
    assert "an_live_abc123_leak" not in serialized
    assert "whsec_leak2" not in serialized

    errors: list[dict[str, Any]] = [
        {
            "type": "value_error",
            "loc": ("body",),
            "msg": "Extra inputs are not permitted",
            "input": {"api_key": "an_live_p1_s1", "webhook_secret": "whsec_s2"},
        },
        {
            "type": "missing",
            "loc": ("header", "Authorization"),
            "msg": "Invalid",
            "input": "Bearer an_live_p1_s1",
        },
        {
            "type": "json_invalid",
            "loc": ("body", 10),
            "msg": "JSON decode error",
            "input": '{"api_key": "raw-secret-1", "webhook_secret": "raw-secret-2", ',
        },
    ]
    sanitized = sanitize_validation_errors(errors)
    dumped = repr(sanitized)
    assert "an_live_p1_s1" not in dumped
    assert "whsec_s2" not in dumped
    assert "raw-secret-1" not in dumped
    assert "raw-secret-2" not in dumped
