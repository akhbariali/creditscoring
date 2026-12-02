"""Application configuration with environment-variable overrides."""
from dataclasses import dataclass
import os
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    app_env: str = "development"
    log_level: str = "INFO"
    database_path: Path = Path("data/credit_scoring.db")


def get_settings() -> Settings:
    database_url = os.getenv("DATABASE_URL", "sqlite:///data/credit_scoring.db")
    prefix = "sqlite:///"
    if not database_url.startswith(prefix):
        raise ValueError("This foundation currently supports SQLite DATABASE_URL only.")
    db_path = Path(database_url[len(prefix):])
    return Settings(
        app_env=os.getenv("APP_ENV", "development"),
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
        database_path=db_path,
    )
