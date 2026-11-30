from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """App settings, read from environment variables (or a local .env file)."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    google_api_key: str = ""
    gemini_chat_model: str = "gemini-3.6-flash"
    gemini_embedding_model: str = "gemini-embedding-001"
    # gemini-embedding-001 returns 3072 dimensions by default; 768 is one of the
    # sizes Google recommends and keeps the vectors small. Changing it requires
    # re-ingesting the documents.
    gemini_embedding_dimensions: int = 768

    database_url: str = "postgresql://tienda:tienda@localhost:5432/tienda"
    docs_dir: str = "../data/docs"

    @property
    def gemini_configured(self) -> bool:
        return bool(self.google_api_key)


@lru_cache
def get_settings() -> Settings:
    return Settings()
