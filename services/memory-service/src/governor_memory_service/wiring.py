"""memory-service's composition root: the only module that names concrete adapters.

It resolves the ``MemoryStore`` (fail open: a store that cannot start
becomes the null store, which recalls nothing and refuses writes, so the
engine's outbox keeps every item), the redaction ``Guard`` and G5's
classifier ``Guard`` (both required and fail closed: a guard that cannot
start stops the service), and the ``Monitor`` (fail open), builds memory
triage's ``DecisionUse`` when it is configured (its calibration gate runs
here, so a source without a fitting record stops start-up), and builds the
JWKS verifier with its HTTPS client.

During a migration (plan 4.5, ``migrate_to``) the store is a
``CompositeMemoryStore`` over the configured store and the new one (Mem0):
writes go to both, recall reads one and falls back to the other, and the
configured store's items are copied to the new one in the background until
the copy completes. If either store resolves to the null store, the
migration is left out and the service runs on the configured store alone,
with an error in its log: a migration target that cannot start must not stop
memory working.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from functools import partial

import httpx2
from starlette.applications import Starlette

from governor_core.composition import Resolver, close_if_closable
from governor_core.memory_migration import CompositeMemoryStore, copy_until_done
from governor_core.ports.decisions import DECISIONS_PORT
from governor_core.ports.guard import GUARD_PORT
from governor_core.ports.memory import MEMORY_PORT, MemoryStore, NullMemoryStore
from governor_core.ports.monitor import MONITOR_PORT
from governor_core.registry import Registry
from governor_memory_service import __version__
from governor_memory_service.app import build_app
from governor_memory_service.auth import JwksVerifier
from governor_memory_service.settings import MemoryServiceSettings
from governor_memory_service.tools import MemoryTools
from governor_memory_service.triage import build_triage

__all__ = ["wire"]

_log = logging.getLogger("governor_memory_service")


def wire(settings: MemoryServiceSettings, adapters: Resolver) -> Starlette:
    store, background = _store(settings, adapters)
    guard = adapters.resolve(Registry(GUARD_PORT), settings.guard)
    classifier = adapters.resolve(Registry(GUARD_PORT), settings.classifier)
    monitor = adapters.resolve(Registry(MONITOR_PORT), settings.monitor)
    triage = (
        build_triage(settings.triage, adapters, Registry(DECISIONS_PORT), monitor)
        if settings.triage is not None
        else None
    )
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
    tools = MemoryTools(
        store=store,
        guard=guard,
        classifier=classifier,
        verifier=verifier,
        triage=triage,
        monitor=monitor,
    )

    async def shutdown() -> None:
        try:
            await client.aclose()
            await close_if_closable(classifier)
        finally:
            monitor.shutdown()

    return build_app(
        tools,
        verifier=verifier,
        mcp_path=settings.mcp_path,
        version=__version__,
        background=background,
        on_shutdown=shutdown,
    )


def _store(
    settings: MemoryServiceSettings, adapters: Resolver
) -> tuple[MemoryStore, Callable[[], Awaitable[object]] | None]:
    stores = Registry(MEMORY_PORT)
    store = adapters.resolve(stores, settings.store)
    migration = settings.migrate_to
    if migration is None:
        return store, None
    target = adapters.resolve(stores, migration.store)
    if isinstance(store, NullMemoryStore) or isinstance(target, NullMemoryStore):
        _log.error("memory migration to %r is off: a store did not start", migration.store.adapter)
        return store, None
    composite = CompositeMemoryStore(store, target, read_from=migration.read_from)
    copy = partial(
        copy_until_done,
        composite,
        sleep=asyncio.sleep,
        retry_after=migration.copy_retry_seconds,
    )
    return composite, copy
