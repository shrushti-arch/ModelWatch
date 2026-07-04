"""
Centralized configuration. All environment-dependent values live here —
nothing else in the codebase should read os.environ directly. This is what
lets the same code run against SQLite locally and Postgres in docker-compose
just by changing DATABASE_URL.
"""
from functools import lru_cache
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    app_name: str = "ModelWatch"
    environment: str = "development"  # development | production | test
    log_level: str = "INFO"

    # sqlite for local dev, e.g. postgresql+psycopg2://user:pass@db:5432/modelwatch in docker
    database_url: str = "sqlite:///./modelwatch.db"

    # Model artifacts produced by `python -m modelwatch.ml.train`
    artifacts_dir: str = "artifacts"
    model_filename: str = "model.pkl"
    baseline_data_filename: str = "baseline_data.npy"
    feature_names_filename: str = "feature_names.json"

    # Drift detection tuning — see ml/drift.py for why these defaults were chosen
    drift_alert_threshold: float = 0.25
    drift_n_bins: int = 5
    drift_min_samples: int = 100

    # Optional: set to a real Slack incoming-webhook URL to enable alerting
    slack_webhook_url: Optional[str] = None

    api_host: str = "0.0.0.0"
    api_port: int = 8000

    @property
    def model_path(self) -> str:
        return f"{self.artifacts_dir}/{self.model_filename}"

    @property
    def baseline_data_path(self) -> str:
        return f"{self.artifacts_dir}/{self.baseline_data_filename}"

    @property
    def feature_names_path(self) -> str:
        return f"{self.artifacts_dir}/{self.feature_names_filename}"


@lru_cache
def get_settings() -> Settings:
    """Cached so we parse the environment once per process, not per call."""
    return Settings()
