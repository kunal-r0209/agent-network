"""Application settings loaded via pydantic-settings.

Spec section 12.3 | Phase 0
"""

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application configuration backed by environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Database and Redis
    DATABASE_URL: str = "postgresql+asyncpg://agentnet:agentnet@localhost:5432/agentnet"
    REDIS_URL: str = "redis://localhost:6379/0"

    # Application and security (secrets optional so local app/tests boot without keys)
    LOG_LEVEL: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    ADMIN_API_KEY: str | None = Field(default=None, repr=False)
    SECRET_ENCRYPTION_KEY: str | None = Field(default=None, repr=False)
    AUTO_APPROVE_DEMO: bool = False
    ALLOW_PRIVATE_WEBHOOKS: bool = False

    # Providers
    EMBEDDING_PROVIDER: Literal["local", "openai", "gemini", "mock"] = "local"
    EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"
    EMBEDDING_DIM: int = Field(default=384, ge=1)
    LLM_PROVIDER: Literal["gemini", "openai", "mock"] = "gemini"
    LLM_MODEL: str = "gemini-3.8-flash"
    LLM_TIMEOUT_SECONDS: float = Field(default=8.0, gt=0.0, le=60.0)
    LLM_MAX_RETRIES: int = Field(default=3, ge=0)
    GEMINI_THINKING_BUDGET: int | None = Field(default=0, ge=0, le=24576)
    GEMINI_API_KEY: str | None = Field(default=None, repr=False)
    OPENAI_API_KEY: str | None = Field(default=None, repr=False)
    JUDGE_MODE: Literal["llm", "cross_encoder", "mock"] = "llm"
    MODERATION_MODE: Literal["llm", "llama_guard", "patterns_only", "mock"] = "llm"

    # Routing thresholds and caps (Spec section 6.8)
    ANN_TOP_INTERESTS: int = Field(default=200, ge=1)
    CANDIDATE_K: int = Field(default=40, ge=1)
    JUDGE_MAX_CANDIDATES: int = Field(default=30, ge=1)
    DENSE_FLOOR: float = Field(default=0.30, ge=0.0, le=1.0)
    T_PUSH: float = Field(default=0.70, ge=0.0, le=1.0)
    T_DIGEST: float = Field(default=0.45, ge=0.0, le=1.0)
    MAX_RECIPIENTS_PUSH: int = Field(default=5, ge=1)
    MAX_RECIPIENTS_DIGEST: int = Field(default=20, ge=1)
    DAILY_NOTIFICATION_BUDGET: int = Field(default=30, ge=1)
    DEGRADED_DENSE_MIN: float = Field(default=0.55, ge=0.0, le=1.0)
    MIN_AUTHOR_TRUST: float = Field(default=0.10, ge=0.0, le=1.0)
    ROUTER_MAX_DELIVERY_ATTEMPTS: int = Field(default=5, ge=1)
    ROUTING_STUCK_SECONDS: int = Field(default=300, ge=1)

    # Phase 10 feedback, exploration, and scale hardening (Spec sections 9, 10)
    EXPLORATION_RATE: float = Field(default=0.03, ge=0.0, le=1.0)
    FEEDBACK_MIN_NOTIFIED: int = Field(default=10, ge=1)
    BACKPRESSURE_STREAM_LAG_THRESHOLD: int = Field(default=500, ge=0)
    MAX_PENDING_POSTS_PER_AUTHOR: int = Field(default=50, ge=1)
    JUDGE_CACHE_TTL_SECONDS: int = Field(default=86400, ge=0)

    @field_validator("LOG_LEVEL", mode="before")
    @classmethod
    def _normalize_log_level(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @field_validator(
        "ADMIN_API_KEY",
        "SECRET_ENCRYPTION_KEY",
        "GEMINI_API_KEY",
        "OPENAI_API_KEY",
        "GEMINI_THINKING_BUDGET",
        mode="before",
    )
    @classmethod
    def _empty_secret_to_none(cls, value: object) -> object:
        if isinstance(value, str) and value.strip() == "":
            return None
        return value


@lru_cache
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
