"""Builds Mem0's ``AsyncMemory`` from the server's settings: no LLM, a local embedder,
Qdrant on disk, no telemetry."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Final

from mem0 import AsyncMemory
from mem0.memory import telemetry

from governor_memory_mem0.server.settings import Mem0ServerSettings

__all__ = ["NO_LLM_URL", "TelemetryOnError", "build_memory", "mem0_config"]

NO_LLM_URL: Final = "https://no-llm.invalid/v1"
"""Where Mem0's unused LLM client points: ``.invalid`` never resolves (RFC 2606)."""
_NO_KEY: Final = "unused-no-llm"
"""Not a key. Mem0's OpenAI client refuses to start without some value."""


class TelemetryOnError(RuntimeError):
    """Mem0's telemetry is on; the server refuses to start (set ``MEM0_TELEMETRY=false``)."""


def mem0_config(settings: Mem0ServerSettings) -> dict[str, Any]:  # Any: Mem0's config dict
    data = Path(settings.data_dir)
    return {
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "collection_name": settings.collection,
                "embedding_model_dims": settings.embedding_dims,
                "path": str(data / "qdrant"),
                "on_disk": True,
            },
        },
        "embedder": {
            "provider": "fastembed",
            "config": {
                "model": settings.embedder_model,
                "embedding_dims": settings.embedding_dims,
            },
        },
        "llm": {
            "provider": "openai",
            "config": {"api_key": _NO_KEY, "openai_base_url": NO_LLM_URL},
        },
        "history_db_path": str(data / "history.db"),
    }


def build_memory(settings: Mem0ServerSettings) -> Any:  # Any: Mem0's untyped AsyncMemory
    if telemetry.MEM0_TELEMETRY:
        raise TelemetryOnError(
            "Mem0's telemetry is on: set MEM0_TELEMETRY=false before the server starts"
        )
    Path(settings.data_dir).mkdir(parents=True, exist_ok=True)
    return AsyncMemory.from_config(mem0_config(settings))
