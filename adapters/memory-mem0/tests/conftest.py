"""Mem0 in process, for the adapter's tests: the real server app and Mem0 2.2.1, with
Qdrant's local mode on a temporary directory and a word-hashing embedder in place of
FastEmbed, so no test downloads a model or reaches the network.

Mem0 reads ``MEM0_TELEMETRY`` and ``MEM0_DIR`` when it is first imported, so they
are set here, before any test module imports it.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

os.environ["MEM0_TELEMETRY"] = "false"
os.environ.setdefault("MEM0_DIR", tempfile.mkdtemp(prefix="mem0-tests-"))
os.environ["HF_HUB_OFFLINE"] = "1"

import httpx2  # noqa: E402
import pytest  # noqa: E402
from mem0.embeddings.base import EmbeddingBase  # noqa: E402
from mem0.utils.factory import EmbedderFactory  # noqa: E402
from starlette.applications import Starlette  # noqa: E402

from governor_memory_mem0 import Mem0MemoryStore  # noqa: E402
from governor_memory_mem0.server.app import build_app  # noqa: E402
from governor_memory_mem0.server.memory import build_memory  # noqa: E402
from governor_memory_mem0.server.settings import Mem0ServerSettings  # noqa: E402

DIMS = 64
_WORD = re.compile(r"\w+")


class HashEmbedding(EmbeddingBase):  # type: ignore[misc]  # Mem0's base class is untyped
    """A bag of hashed words, normalized: texts that share words are near."""

    def __init__(self) -> None:
        super().__init__(None)

    def embed(self, text: str, memory_action: str | None = None) -> list[float]:
        vector = [0.0] * DIMS
        for word in _WORD.findall(text.casefold()):
            vector[int(hashlib.sha256(word.encode()).hexdigest(), 16) % DIMS] += 1.0
        norm = math.sqrt(sum(x * x for x in vector)) or 1.0
        return [x / norm for x in vector]


@pytest.fixture
def hash_embedder(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mem0 builds :class:`HashEmbedding` wherever the settings name FastEmbed."""

    def create(provider: str, config: Any, vector_config: Any) -> EmbeddingBase:  # Any: Mem0's
        assert provider == "fastembed"
        return HashEmbedding()

    monkeypatch.setattr(EmbedderFactory, "create", staticmethod(create))


@pytest.fixture
def mem0_settings(tmp_path: Path) -> Mem0ServerSettings:
    return Mem0ServerSettings(data_dir=str(tmp_path / "mem0"), embedding_dims=DIMS)


@pytest.fixture
def mem0_app(hash_embedder: None, mem0_settings: Mem0ServerSettings) -> Iterator[Starlette]:
    memory = build_memory(mem0_settings)
    yield build_app(memory)
    memory.close()


@pytest.fixture
def mem0_http(mem0_app: Starlette) -> httpx2.AsyncClient:
    return httpx2.AsyncClient(transport=httpx2.ASGITransport(app=mem0_app), base_url="http://mem0")


@pytest.fixture
def mem0_store(mem0_http: httpx2.AsyncClient) -> Mem0MemoryStore:
    return Mem0MemoryStore("http://mem0", mem0_http)
