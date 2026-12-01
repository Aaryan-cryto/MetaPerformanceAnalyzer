"""Runtime configuration, read from environment variables (prefix ``MPA_``) or a ``.env`` file.

No secrets have defaults. All filesystem state lives under ``MPA_HOME``.
"""

from __future__ import annotations

from enum import StrEnum
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Mode(StrEnum):
    LOCAL = "local"
    HOSTED = "hosted"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MPA_", env_file=".env", extra="ignore")

    mode: Mode = Mode.LOCAL
    home: Path = Field(default_factory=lambda: Path.home() / ".mpa")
    database_url: str | None = None  # defaults to SQLite under home

    host: str = "127.0.0.1"
    port: int = 8765

    max_upload_bytes: int = 512 * 1024 * 1024
    max_concurrent_jobs: int = 2
    job_memory_limit_mb: int = 8192
    job_timeout_s: int = 6 * 3600

    # Pickle/joblib model files can execute arbitrary code when loaded.
    # Only honoured in local mode, and only together with an explicit per-model trust flag.
    allow_trusted_pickle: bool = True

    # Device measurements from scripts/collect_meta.py, used by /advisor/tradeoff (defaults to <home>/meta_runs).
    meta_runs_dir: Path | None = None

    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"]
    )

    @property
    def data_dir(self) -> Path:
        return self.home / "datasets"

    @property
    def artifacts_dir(self) -> Path:
        return self.home / "artifacts"

    @property
    def jobs_dir(self) -> Path:
        return self.home / "jobs"

    @property
    def effective_database_url(self) -> str:
        return self.database_url or f"sqlite:///{self.home / 'mpa.db'}"

    @property
    def pickle_loading_permitted(self) -> bool:
        return self.mode == Mode.LOCAL and self.allow_trusted_pickle

    def ensure_dirs(self) -> None:
        for p in (self.home, self.data_dir, self.artifacts_dir, self.jobs_dir):
            p.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
