"""
src/utils/config.py
--------------------
Pydantic Settings — all configuration loaded from environment variables.
"""

from __future__ import annotations

from functools import lru_cache
from typing import List

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file="config/.env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # Application
    app_version: str = "1.0.0"
    env: str = Field(default="development", pattern=r"^(development|staging|production)$")
    log_level: str = "INFO"
    json_logs: bool = False

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    allowed_origins: List[str] = ["http://localhost:7860", "http://localhost:3000"]
    rate_limit_rpm: int = 60

    # Security
    jwt_secret_key: str = Field(default="CHANGE-ME-IN-PRODUCTION")
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 480

    # Ollama
    ollama_base_url: str = "http://localhost:11434"
    llm_model: str = "qwen2.5:7b"
    embed_model: str = "nomic-embed-text"

    # ChromaDB
    chroma_host: str = "localhost"
    chroma_port: int = 8200

    # MySQL
    mysql_host: str = "localhost"
    mysql_port: int = 3306
    mysql_database: str = "ecommerce"
    mysql_user: str = "supportiq_ro"       # Read-only user
    mysql_password: str = Field(default="CHANGE-ME")
    mysql_ssl_ca: str | None = None

    # Web search
    tavily_api_key: str | None = None      # Optional; falls back to DuckDuckGo
    company_domain: str = ""               # e.g. "shop.example.com" to restrict web search

    # Escalation
    zendesk_base_url: str | None = None
    zendesk_api_token: str | None = None
    escalation_confidence_threshold: float = 0.70
    auto_resolve_confidence_threshold: float = 0.85

    @field_validator("jwt_secret_key")
    @classmethod
    def validate_jwt_secret(cls, v: str) -> str:
        import os
        if v == "CHANGE-ME-IN-PRODUCTION" and os.getenv("ENV", "development") == "production":
            raise ValueError("JWT_SECRET_KEY must be set to a secure value in production.")
        return v

    @property
    def is_production(self) -> bool:
        return self.env == "production"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
