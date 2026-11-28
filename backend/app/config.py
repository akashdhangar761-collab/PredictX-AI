from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    app_name: str = "PredictX AI"
    app_version: str = "1.0.0"
    debug: bool = True

    # Storage paths
    upload_dir: Path = BASE_DIR / "data" / "uploads"
    model_dir: Path = BASE_DIR / "models"

    # Upload limits
    max_upload_mb: int = 10
    allowed_extensions: tuple = (".csv",)

    # Training defaults
    test_size: float = 0.2
    random_state: int = 42

    # CORS (frontend origins allowed to call the API)
    cors_origins: list[str] = ["*"]

    model_config = SettingsConfigDict(
        env_file=BASE_DIR.parent / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()

# Make sure storage folders exist
settings.upload_dir.mkdir(parents=True, exist_ok=True)
settings.model_dir.mkdir(parents=True, exist_ok=True)