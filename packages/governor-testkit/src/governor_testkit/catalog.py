"""Pinned tool catalogs for tests (plan 6.6): approve in-process servers as ``mrg catalog approve`` would.

The engine reads a :class:`~governor_core.policy.pinned.PinnedCatalog` at the
start of every run and fails the run when the gateway lists anything else.
In-process tests serve stand-in or kit servers through the fake gateway, so
their catalog must hold exactly what those servers list:
:class:`ApprovingCatalog` builds each launched target's server once, lists it
over the JSON wire (as a gateway session reads it) and pins the listing with
the given image, the way approval lists an image offline.
:func:`approve_kits` approves MCP-kit servers from their list-tools listing
(:func:`governor_mcp_kit.list_tools.listing_of`), exactly as ``mrg catalog
approve`` does from an image, so a test that serves the same server through
the fake gateway proves the offline listing matches the live one.
"""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path

from mcp import Client

from governor_core.policy.pinned import (
    PinnedCatalog,
    PinnedTarget,
    StaticPinnedCatalog,
    TargetSource,
    Trust,
)
from governor_core.ports.launcher import ImageRef, LaunchRequest
from governor_core.types.tools import ToolSpec
from governor_mcp_kit.list_tools import listing_of
from governor_mcp_kit.server import KitServer
from governor_testkit.engine import ServerFactory
from governor_testkit.gateway.fake import McpServer
from governor_testkit.gateway.transport import WireTransport

__all__ = [
    "APPROVAL_RUN",
    "APPROVED_AT",
    "ApprovingCatalog",
    "approve_kits",
    "images_only",
    "server_listing",
    "write_catalog",
]

APPROVED_AT = datetime(2026, 12, 28, tzinfo=UTC)
APPROVAL_RUN = "catalog-approval"
"""The run id of the placeholder launch request an image's server is built for."""


async def server_listing(server: McpServer) -> dict[str, ToolSpec]:
    """``server``'s ``tools/list``, by unqualified name, as a gateway session reads it."""
    found: dict[str, ToolSpec] = {}
    async with Client(WireTransport(server), mode="legacy", cache=None) as client:
        cursor: str | None = None
        while True:
            listing = await client.list_tools(cursor=cursor)
            for tool in listing.tools:
                found[tool.name] = ToolSpec(
                    name=tool.name,
                    description=tool.description or "",
                    input_schema=tool.input_schema,
                    output_schema=tool.output_schema,
                )
            cursor = listing.next_cursor
            if cursor is None:
                return found


def images_only(images: Mapping[str, ImageRef]) -> PinnedCatalog:
    """A catalog approving only ``images``, with no tools: enough to wire an engine.

    A run on it fails at its start, since its roles' tools are not approved.
    """
    return PinnedCatalog(
        targets={
            target: PinnedTarget.pin(
                {},
                source=TargetSource.IMAGE,
                trust=Trust.FIRST_PARTY,
                approved_at=APPROVED_AT,
                image=image,
            )
            for target, image in images.items()
        }
    )


def write_catalog(path: Path, catalog: PinnedCatalog) -> str:
    """Write ``catalog`` where an engine's ``tool_catalog`` setting reads it; returns the path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(catalog.model_dump_json(indent=2), "utf-8")
    return str(path)


def approve_kits(images: Mapping[str, tuple[KitServer, ImageRef]]) -> StaticPinnedCatalog:
    """A catalog approving each kit server's offline listing with its image."""
    return StaticPinnedCatalog(
        PinnedCatalog(
            targets={
                target: PinnedTarget.pin(
                    {t.name: t for t in listing_of(kit).tools},
                    source=TargetSource.IMAGE,
                    trust=Trust.FIRST_PARTY,
                    approved_at=APPROVED_AT,
                    image=image,
                )
                for target, (kit, image) in images.items()
            }
        )
    )


class ApprovingCatalog:
    """A ``PinnedCatalogSource`` that approves its servers on first load.

    ``images`` maps each launched target to the factory the test's launcher
    uses and the image to approve; ``live`` maps each other target to its
    server and trust. ``catalog`` holds the approved catalog once loaded, and
    a test may replace it (``approve``) to simulate a re-approval.
    """

    def __init__(
        self,
        images: Mapping[str, tuple[ServerFactory, ImageRef]] | None = None,
        *,
        live: Mapping[str, tuple[McpServer, Trust]] | None = None,
    ) -> None:
        self._images = dict(images or {})
        self._live = dict(live or {})
        self.catalog: PinnedCatalog | None = None
        self.loads = 0

    async def approve(self) -> PinnedCatalog:
        targets: dict[str, PinnedTarget] = {}
        for target, (factory, image) in self._images.items():
            server = factory(LaunchRequest(run_id=APPROVAL_RUN, target=target, image=image))
            if inspect.isawaitable(server):
                server = await server
            targets[target] = PinnedTarget.pin(
                await server_listing(server),
                source=TargetSource.IMAGE,
                trust=Trust.FIRST_PARTY,
                approved_at=APPROVED_AT,
                image=image,
            )
        for target, (server, trust) in self._live.items():
            targets[target] = PinnedTarget.pin(
                await server_listing(server),
                source=TargetSource.LIVE,
                trust=trust,
                approved_at=APPROVED_AT,
            )
        self.catalog = PinnedCatalog(targets=targets)
        return self.catalog

    async def load(self) -> PinnedCatalog:
        self.loads += 1
        if self.catalog is None:
            return await self.approve()
        return self.catalog
