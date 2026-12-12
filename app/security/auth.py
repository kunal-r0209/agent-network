"""API key generation, SHA-256 hashing, constant-time compare, and webhook secret encryption.

Spec sections 5.0, 5.1 | Phase 3
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import secrets
from dataclasses import dataclass

from cryptography.fernet import Fernet, InvalidToken

API_KEY_LIVE_PREFIX = "an_live_"
API_KEY_PREFIX_BYTES = 5  # 10 lowercase hex chars; fits VARCHAR(12)
API_KEY_SECRET_BYTES = 32  # >= 32 bytes (256 bits) of randomness
WEBHOOK_SECRET_PREFIX = "whsec_"
WEBHOOK_SECRET_BYTES = 32

DEV_ENCRYPTION_KEY_COMMAND = (
    'python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"'
)

_DUMMY_SHA256_HASH = "0" * 64


class SecretEncryptionError(Exception):
    """Raised when SECRET_ENCRYPTION_KEY is missing, malformed, or fails decryption."""


@dataclass(frozen=True, slots=True)
class GeneratedAPIKey:
    """Newly generated API key material (full_key is shown once and never stored)."""

    full_key: str
    prefix: str
    key_hash: str


@dataclass(frozen=True, slots=True)
class ParsedAPIKey:
    """Parsed components of an incoming `an_live_<prefix>_<secret>` API key."""

    prefix: str
    secret: str


def hash_api_key(api_key: str) -> str:
    """Return the SHA-256 hex digest of an API key."""
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


def generate_api_key() -> GeneratedAPIKey:
    """Generate a new API key (`an_live_<prefix>_<secret>`) with >= 32 bytes entropy."""
    prefix = secrets.token_hex(API_KEY_PREFIX_BYTES)
    secret = secrets.token_urlsafe(API_KEY_SECRET_BYTES)
    full_key = f"{API_KEY_LIVE_PREFIX}{prefix}_{secret}"
    return GeneratedAPIKey(
        full_key=full_key,
        prefix=prefix,
        key_hash=hash_api_key(full_key),
    )


def parse_api_key(token: str) -> ParsedAPIKey | None:
    """Parse `an_live_<prefix>_<secret>` using maxsplit=3 so secrets may contain underscores."""
    cleaned = token.strip()
    parts = cleaned.split("_", maxsplit=3)
    if len(parts) != 4:
        return None
    env_ns, env_kind, prefix, secret = parts
    if env_ns != "an" or env_kind != "live":
        return None
    if not (1 <= len(prefix) <= 12) or not prefix.isascii() or not prefix.isalnum():
        return None
    if not secret or not secret.isascii() or any(ch.isspace() for ch in secret):
        return None
    return ParsedAPIKey(prefix=prefix, secret=secret)


def verify_api_key(candidate_key: str, stored_hash: str) -> bool:
    """Verify an API key against its stored SHA-256 hex digest in constant time."""
    candidate_hash = hash_api_key(candidate_key)
    return hmac.compare_digest(candidate_hash.encode("ascii"), stored_hash.encode("ascii"))


def dummy_verify_api_key(candidate_key: str) -> None:
    """Perform a dummy constant-time hash comparison when prefix lookup finds no match."""
    candidate_hash = hash_api_key(candidate_key)
    hmac.compare_digest(candidate_hash.encode("ascii"), _DUMMY_SHA256_HASH.encode("ascii"))


def verify_admin_key(candidate_key: str, configured_key: str) -> bool:
    """Compare X-Admin-Key against configured ADMIN_API_KEY in constant time."""
    return hmac.compare_digest(candidate_key.encode("utf-8"), configured_key.encode("utf-8"))


def generate_webhook_secret() -> str:
    """Generate a new webhook signing secret with >= 32 bytes of randomness."""
    return f"{WEBHOOK_SECRET_PREFIX}{secrets.token_urlsafe(WEBHOOK_SECRET_BYTES)}"


def _build_fernet(secret_encryption_key: str | None) -> Fernet:
    if secret_encryption_key is None or not secret_encryption_key.strip():
        raise SecretEncryptionError(
            "SECRET_ENCRYPTION_KEY is not configured. Generate a valid dev key with: "
            f"{DEV_ENCRYPTION_KEY_COMMAND}"
        )

    cleaned = secret_encryption_key.strip()
    has_std_chars = "+" in cleaned or "/" in cleaned
    has_url_chars = "-" in cleaned or "_" in cleaned
    if has_std_chars and has_url_chars:
        raise SecretEncryptionError(
            "SECRET_ENCRYPTION_KEY mixes standard and URL-safe base64 characters. "
            f"Generate a valid key with: {DEV_ENCRYPTION_KEY_COMMAND}"
        )

    normalized_std = cleaned.replace("-", "+").replace("_", "/")
    try:
        raw_key = base64.b64decode(normalized_std, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise SecretEncryptionError(
            "SECRET_ENCRYPTION_KEY is not valid base64. "
            f"Generate a valid 32-byte base64 key with: {DEV_ENCRYPTION_KEY_COMMAND}"
        ) from exc

    if len(raw_key) != 32:
        raise SecretEncryptionError(
            f"SECRET_ENCRYPTION_KEY must decode to 32 bytes (got {len(raw_key)} bytes). "
            f"Generate a valid key with: {DEV_ENCRYPTION_KEY_COMMAND}"
        )

    return Fernet(base64.urlsafe_b64encode(raw_key))


def encrypt_webhook_secret(plaintext: str, secret_encryption_key: str | None) -> bytes:
    """Encrypt a plaintext webhook secret for BYTEA storage using Fernet."""
    fernet = _build_fernet(secret_encryption_key)
    return fernet.encrypt(plaintext.encode("utf-8"))


def decrypt_webhook_secret(ciphertext: bytes, secret_encryption_key: str | None) -> str:
    """Decrypt stored BYTEA webhook secret using Fernet."""
    fernet = _build_fernet(secret_encryption_key)
    try:
        return fernet.decrypt(ciphertext).decode("utf-8")
    except InvalidToken as exc:
        raise SecretEncryptionError(
            "Failed to decrypt stored webhook secret with configured SECRET_ENCRYPTION_KEY"
        ) from exc
