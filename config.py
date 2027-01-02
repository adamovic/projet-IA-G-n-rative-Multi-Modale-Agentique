"""
MaintiDoc - Central Configuration Module
Provides strongly typed settings, paths, and environment validation.
"""

from pathlib import Path
from typing import Literal
import os
import logging
from pydantic_settings import BaseSettings
from pydantic import Field


# Base Project Directory
BASE_DIR = Path(__file__).resolve().parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env file."""

    # Project Information
    APP_NAME: str = "MaintiDoc"
    APP_VERSION: str = "1.0.0"
    ENVIRONMENT: Literal["development", "production", "testing"] = "development"
    LOG_LEVEL: str = Field(default="INFO", env="LOG_LEVEL")

    # PostgreSQL & PGVector
    POSTGRES_HOST: str = Field(default="localhost", env="POSTGRES_HOST")
    POSTGRES_PORT: int = Field(default=5432, env="POSTGRES_PORT")
    POSTGRES_DB: str = Field(default="maintdoc_db", env="POSTGRES_DB")
    POSTGRES_USER: str = Field(default="postgres", env="POSTGRES_USER")
    POSTGRES_PASSWORD: str = Field(default="postgres", env="POSTGRES_PASSWORD")

    @property
    def database_url(self) -> str:
        """Construct standard SQLAlchemy connection string."""
        return (
            f"postgresql+psycopg2://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}@"
            f"{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
        )

    # Ollama LLM Configuration
    OLLAMA_BASE_URL: str = Field(default="http://localhost:11434", env="OLLAMA_BASE_URL")
    OLLAMA_MODEL: str = Field(default="qwen2.5:1.5b", env="OLLAMA_MODEL")
    OLLAMA_TEMPERATURE: float = Field(default=0.1, env="OLLAMA_TEMPERATURE")
    OLLAMA_TIMEOUT: int = Field(default=300, env="OLLAMA_TIMEOUT")

    # Longueur maximale d'une réponse : sans limite, Qwen peut générer pendant plusieurs minutes.
    OLLAMA_MAX_TOKENS: int = Field(default=400, env="OLLAMA_MAX_TOKENS")

    # Text embeddings (open source model served by Ollama)
    TEXT_EMBEDDING_MODEL: str = Field(default="nomic-embed-text", env="TEXT_EMBEDDING_MODEL")
    TEXT_EMBEDDING_DIM: int = Field(default=768, env="TEXT_EMBEDDING_DIM")

    CLIP_MODEL_NAME: str = Field(default="ViT-B-32", env="CLIP_MODEL_NAME")
    CLIP_PRETRAINED: str = Field(default="openai", env="CLIP_PRETRAINED")
    CLIP_EMBEDDING_DIM: int = Field(default=512, env="CLIP_EMBEDDING_DIM")

    # Hardware & Performance
    DEVICE: str = Field(default="cpu", env="DEVICE")
    CHUNK_SIZE: int = Field(default=300, env="CHUNK_SIZE")
    CHUNK_OVERLAP: int = Field(default=50, env="CHUNK_OVERLAP")
    TOP_K_RETRIEVAL: int = Field(default=4, env="TOP_K_RETRIEVAL")

    # Similarité minimale du meilleur extrait ; en dessous, la question est jugée hors document.
    MIN_SIMILARITY: float = Field(default=0.60, env="MIN_SIMILARITY")

    # Paths
    DATA_DIR: Path = BASE_DIR / "data"
    DOCUMENTS_DIR: Path = BASE_DIR / "data" / "documents"
    EXTRACTED_TEXT_DIR: Path = BASE_DIR / "data" / "extracted_text"
    EXTRACTED_IMAGES_DIR: Path = BASE_DIR / "data" / "extracted_images"
    EXTRACTED_TABLES_DIR: Path = BASE_DIR / "data" / "extracted_tables"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"


# Global settings singleton
settings = Settings()

# Ensure required directories exist
for path in [
    settings.DATA_DIR,
    settings.DOCUMENTS_DIR,
    settings.EXTRACTED_TEXT_DIR,
    settings.EXTRACTED_IMAGES_DIR,
    settings.EXTRACTED_TABLES_DIR,
]:
    path.mkdir(parents=True, exist_ok=True)


def setup_logger(name: str = "maintdoc") -> logging.Logger:
    """Configures and returns a structured logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        level = getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO)
        logger.setLevel(level)

        handler = logging.StreamHandler()
        handler.setLevel(level)

        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s:%(funcName)s:%(lineno)d - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger
