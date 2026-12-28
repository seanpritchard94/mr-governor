"""memory-service's composition root: the only module that names concrete adapters.

It resolves the ``MemoryStore`` (fail open: a store that cannot start
becomes the null store, which recalls nothing and refuses writes, so the
engine's outbox keeps every item) and the redaction ``Guard`` (fail closed:
no guard, no service), and builds the JWKS verifier with its HTTPS client.
"""

from __future__ import annotations

import time

import httpx2
from starlette.applications import Starlette

from governor_core.composition import Resolver
from governor_core.ports.guard import GUARD_PORT
from governor_core.ports.memory import MEMORY_PORT
from governor_core.registry import Registry
from governor_memory_service import __version__
from governor_memory_service.app import build_app
from governor_memory_service.auth import JwksVerifier
from governor_memory_service.settings import MemoryServiceSettings
from governor_memory_service.tools import MemoryTools

__all__ = ["wire"]


def wire(settings: MemoryServiceSettings, adapters: Resolver) -> Starlette:
    store = adapters.resolve(Registry(MEMORY_PORT), settings.store)
    guard = adapters.resolve(Registry(GUARD_PORT), settings.guard)
    tokens = settings.tokens
    client = httpx2.AsyncClient(
        verify=tokens.ca_file if tokens.ca_file is not None else True,
        timeout=5.0,
        trust_env=False,
    )
    verifier = JwksVerifier(
        jwks_url=tokens.jwks_url,
        issuer=tokens.issuer,
        audience=tokens.audience,
        client=client,
        clock=time.monotonic,
    )
    tools = MemoryTools(store=store, guard=guard, verifier=verifier)
    return build_app(tools, verifier=verifier, mcp_path=settings.mcp_path, version=__version__)
