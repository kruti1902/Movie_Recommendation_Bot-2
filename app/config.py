
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


# =========================================================
# PROJECT ROOT
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent


# =========================================================
# APPLICATION SETTINGS
# =========================================================

class Settings(BaseSettings):

    # Application
    APP_NAME: str = "FeelFlix"
    DEBUG: bool = False

    # Gemini API
    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-3.5-flash-lite"

    # TMDB API
    TMDB_API_KEY: str = ""

    # Watchmode API
    WATCHMODE_API_KEY: str = ""

    # Streaming availability region (ISO 3166-1 alpha-2)
    WATCH_PROVIDER_REGION: str = "IN"

    # PostgreSQL
    DATABASE_URL: str
    REDIS_URL: str = "redis://localhost:6379/0"

    # Sentence Transformer
    EMBEDDING_MODEL: str = (
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    # Embedding dimensions for all-MiniLM-L6-v2
    EMBEDDING_DIMENSION: int = 384

    # Movie recommendation settings
    DEFAULT_RECOMMENDATION_COUNT: int = 10
    MAX_RECOMMENDATION_COUNT: int = 20

    # Environment file configuration
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )


# =========================================================
# SETTINGS INSTANCE
# =========================================================

settings = Settings()
