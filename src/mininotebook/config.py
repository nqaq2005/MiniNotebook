"""Cấu hình ứng dụng MiniNotebook v2 đọc từ biến môi trường / tệp .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Tập cấu hình tập trung cho MiniNotebook v2."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
    )

    gemini_api_key: str = ""
    extract_llm_model: str = "gemini-3.5-flash-lite"
    chat_llm_model: str = "gemini-3.8-flash"
    embedding_model: str = "gemini-embedding-2"
    embedding_dim: int = Field(default=768, ge=128, le=3072)
    query_mode: Literal["mix", "naive"] = "mix"
    cosine_threshold: float = Field(default=0.2, ge=0.0, le=1.0)
    summary_language: str = "Vietnamese"
    entity_extract_max_gleaning: int = Field(default=0, ge=0)
    llm_max_async: int = Field(default=1, ge=1)
    embedding_max_async: int = Field(default=2, ge=1)
    embedding_batch_size: int = Field(default=50, ge=1, le=100)
    embedding_timeout_sec: int = Field(default=300, ge=30)
    llm_timeout_sec: int = Field(default=360, ge=30)
    chunk_max_chars: int = Field(default=1000, ge=200)
    chunk_overlap_chars: int = Field(default=150, ge=0)
    chunk_min_chars: int = Field(default=150, ge=1)
    history_turns: int = Field(default=4, ge=0)
    max_upload_mb: int = Field(default=50, ge=1)
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    data_dir: Path = PROJECT_ROOT / "data"

    @model_validator(mode="after")
    def _validate_and_normalize(self) -> Settings:
        if self.chunk_overlap_chars >= self.chunk_max_chars:
            raise ValueError("CHUNK_OVERLAP_CHARS phải nhỏ hơn CHUNK_MAX_CHARS.")
        if self.chunk_min_chars > self.chunk_max_chars:
            raise ValueError("CHUNK_MIN_CHARS không được lớn hơn CHUNK_MAX_CHARS.")
        if not self.data_dir.is_absolute():
            self.data_dir = (PROJECT_ROOT / self.data_dir).resolve()
        return self

    @property
    def lightrag_dir(self) -> Path:
        return self.data_dir / "lightrag"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def tmp_dir(self) -> Path:
        return self.data_dir / "tmp"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "app.db"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Trả về instance Settings dùng chung (cache trong RAM)."""
    return Settings()
