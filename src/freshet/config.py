"""Environment-driven configuration.

Everything tunable lives here so the rest of the package never reads os.environ
directly. `Config.from_env()` is the single entry point; tests build Config
objects directly instead of touching the environment.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


@dataclass(frozen=True)
class EmbeddingConfig:
    # "cohere" prefers the hosted API (falling back to local if unavailable);
    # "local" forces the local model and never touches the network.
    provider: str = field(default_factory=lambda: _env("FRESHET_EMBED_PROVIDER", "cohere"))
    local_model: str = field(default_factory=lambda: _env("FRESHET_LOCAL_MODEL", "BAAI/bge-small-en-v1.5"))
    cohere_model: str = field(default_factory=lambda: _env("FRESHET_COHERE_MODEL", "embed-english-v3.0"))
    cohere_api_key: str | None = field(default_factory=lambda: os.getenv("COHERE_API_KEY"))
    cohere_base_url: str = field(default_factory=lambda: _env("FRESHET_COHERE_BASE_URL", "https://api.cohere.com/v2/embed"))
    # Resilience knobs for the network boundary.
    timeout_s: float = field(default_factory=lambda: float(_env("FRESHET_EMBED_TIMEOUT_S", "30")))
    max_retries: int = field(default_factory=lambda: int(_env("FRESHET_EMBED_MAX_RETRIES", "4")))
    batch_size: int = field(default_factory=lambda: int(_env("FRESHET_EMBED_BATCH_SIZE", "64")))
    # If the hosted provider fails its preflight check, fall back to local for the
    # whole run rather than failing. Mid-run failures never silently fall back
    # (that would mix embedding spaces in one index) — see embedding/factory.py.
    allow_local_fallback: bool = field(
        default_factory=lambda: _env("FRESHET_ALLOW_LOCAL_FALLBACK", "true").lower() == "true"
    )


@dataclass(frozen=True)
class GenerationConfig:
    # Generation reuses the same Cohere key as embeddings. Unlike embeddings there
    # is no local fallback (no local LLM), so generation needs a key.
    cohere_api_key: str | None = field(default_factory=lambda: os.getenv("COHERE_API_KEY"))
    chat_model: str = field(default_factory=lambda: _env("FRESHET_COHERE_CHAT_MODEL", "command-a-03-2025"))
    chat_base_url: str = field(default_factory=lambda: _env("FRESHET_COHERE_CHAT_URL", "https://api.cohere.com/v2/chat"))
    timeout_s: float = field(default_factory=lambda: float(_env("FRESHET_CHAT_TIMEOUT_S", "60")))
    max_retries: int = field(default_factory=lambda: int(_env("FRESHET_CHAT_MAX_RETRIES", "4")))


@dataclass(frozen=True)
class ChunkConfig:
    size: int = field(default_factory=lambda: int(_env("FRESHET_CHUNK_SIZE", "512")))  # characters
    overlap: int = field(default_factory=lambda: int(_env("FRESHET_CHUNK_OVERLAP", "64")))


@dataclass(frozen=True)
class Config:
    data_dir: Path = field(default_factory=lambda: Path(_env("FRESHET_DATA_DIR", str(PROJECT_ROOT / "data"))))
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    chunk: ChunkConfig = field(default_factory=ChunkConfig)
    # Freshness SLA: a doc is "stale" if it changed at source but the index hasn't
    # caught up within this many seconds.
    freshness_sla_seconds: int = field(default_factory=lambda: int(_env("FRESHET_FRESHNESS_SLA_S", "3600")))

    @property
    def duckdb_path(self) -> Path:
        return self.data_dir / "control_plane.duckdb"

    @property
    def lancedb_path(self) -> Path:
        return self.data_dir / "lancedb"

    @classmethod
    def from_env(cls) -> Config:
        cfg = cls()
        cfg.data_dir.mkdir(parents=True, exist_ok=True)
        return cfg
