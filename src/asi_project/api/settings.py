"""Ustawienia API z env / .env."""

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class ApiSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    api_key: SecretStr = Field(min_length=1)
    model_dir: Path
    persistence_mode: Literal["sql", "disabled"] = "disabled"
    database_url: str = "sqlite:///data/api/predictions.db"
