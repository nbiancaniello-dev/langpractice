from datetime import date
from functools import lru_cache

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """App settings, read from environment variables (or a local .env file)."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    google_api_key: str = ""
    gemini_chat_model: str = "gemini-3.6-flash"
    gemini_embedding_model: str = "gemini-embedding-001"
    # Used automatically when a call to the main model fails (e.g. "503 UNAVAILABLE:
    # high demand"). Leave empty to disable the fallback.
    gemini_fallback_model: str = "gemini-3.5-flash-lite"
    # gemini-embedding-001 returns 3072 dimensions by default; 768 is one of the
    # sizes Google recommends and keeps the vectors small. Changing it requires
    # re-ingesting the documents.
    gemini_embedding_dimensions: int = 768
    # Fail fast instead of hanging: each Gemini call gives up after this many
    # seconds, and is retried at most this many times in total (1 = no retries).
    # A turn makes up to 3 Gemini calls (classify, tool call, answer), so keep
    # 3 x timeout x retries under the 180 s proxy timeout in web/nginx.conf.
    gemini_timeout_seconds: float = 25
    gemini_max_retries: int = 2

    database_url: str = "postgresql://tienda:tienda@localhost:5432/tienda"
    docs_dir: str = "../data/docs"

    # Optional fixed "today" (ISO date) for the owner's sales tools. The seed data
    # ends on 2026-11-30, so pinning the date keeps "last 30 days" meaningful in demos.
    store_reference_date: date | None = None

    @field_validator("store_reference_date", mode="before")
    @classmethod
    def _empty_date_is_none(cls, value: object) -> object:
        return None if value == "" else value

    @property
    def gemini_configured(self) -> bool:
        return bool(self.google_api_key)


@lru_cache
def get_settings() -> Settings:
    return Settings()
