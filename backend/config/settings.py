import os
from typing import Literal
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Enterprise settings management for AI-KOS.
    Uses pydantic-settings to load variables from environment and validating them.
    """
    # Configuration dict to allow reading from dotenv file
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    # --- Core Application Settings ---
    APP_NAME: str = Field(default="AI-KOS")
    APP_ENV: Literal["development", "staging", "production", "test"] = Field(default="development")
    APP_HOST: str = Field(default="0.0.0.0")
    APP_PORT: int = Field(default=8000)
    LOG_LEVEL: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(default="INFO")

    # --- Supabase & Authentication Settings ---
    SUPABASE_URL: str = Field(default="https://placeholder-project-id.supabase.co")
    SUPABASE_ANON_KEY: str = Field(default="placeholder-anon-key")
    SUPABASE_SERVICE_ROLE_KEY: str = Field(default="placeholder-service-role-key")
    SUPABASE_JWT_SECRET: str = Field(default="placeholder-jwt-secret-minimum-32-characters")

    # --- Database Settings ---
    DATABASE_URL: str = Field(default="sqlite:///./ai_kos.db")

    # --- Vector Database Settings ---
    CHROMADB_HOST: str = Field(default="localhost")
    CHROMADB_PORT: int = Field(default=8000)
    CHROMADB_COLLECTION_NAME: str = Field(default="ai_kos_knowledge_base")

    # --- Upstash Redis & Rate Limiting Settings ---
    REDIS_HOST: str = Field(default="localhost")
    REDIS_PORT: int = Field(default=6379)
    REDIS_PASSWORD: str = Field(default="")
    REDIS_SSL: bool = Field(default=False)
    REDIS_DEFAULT_TTL_SECONDS: int = Field(default=3600)

    # --- Security Configuration ---
    RATE_LIMIT_PER_MINUTE: int = Field(default=60)
    SECURITY_SECRET_KEY: str = Field(default="placeholder-security-secret-key-32-bytes-long")

    # --- External AI Providers & Web Search Fallback API Keys ---
    OPENAI_API_KEY: str = Field(default="placeholder-openai-api-key")
    GROQ_API_KEY: str = Field(default="placeholder-groq-api-key")
    TAVILY_API_KEY: str = Field(default="placeholder-tavily-api-key")


# Note: We expose the settings class for type hinting, but configure instantiation
# in the config.py module to ensure settings are loaded as a singleton.
