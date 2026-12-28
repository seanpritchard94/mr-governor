"""The engine's pinned tool catalog: its file, its start-up checks and ``GET /catalog/tools`` (plan 6.6)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx2
import pytest

from governor_core.composition import Resolver
from governor_core.errors import ConfigurationError
from governor_core.policy.pinned import ToolListing
from governor_core.ports.launcher import ImageRef
from governor_core.types.tools import ToolSpec
from governor_engine.api import build_app
from governor_engine.catalog import FilePinnedCatalog
from governor_engine.settings import EngineSettings
from governor_engine.wiring import Registries, wire
from governor_testkit.catalog import images_only, write_catalog

NOTES = ImageRef(repository="mr-governor/example", digest="sha256:" + "0" * 64)


def settings(**extra: object) -> EngineSettings:
    return EngineSettings.model_validate(
        {"domain": {"adapter": "example"}, "worker_url": "https://worker.invalid", **extra}
    )


def test_a_domain_that_launches_tool_servers_needs_a_catalog() -> None:
    with pytest.raises(ConfigurationError, match="GOVERNOR_TOOL_CATALOG"):
        wire(settings(), Resolver(), Registries())


def test_a_damaged_catalog_stops_the_engine_at_start(tmp_path: Path) -> None:
    path = tmp_path / "catalog.json"
    path.write_text('{"targets": {"notes": {}}}')
    with pytest.raises(ConfigurationError, match="cannot read the pinned tool catalog"):
        wire(settings(tool_catalog=str(path)), Resolver(), Registries())
    with pytest.raises(ConfigurationError, match="cannot read"):
        wire(settings(tool_catalog=str(tmp_path / "missing.json")), Resolver(), Registries())


def test_the_file_is_read_again_at_every_load(tmp_path: Path) -> None:
    path = tmp_path / "catalog.json"
    write_catalog(path, images_only({"notes": NOTES}))
    source = FilePinnedCatalog(path)
    assert asyncio.run(source.load()).image("notes") == NOTES
    other = NOTES.model_copy(update={"digest": "sha256:" + "1" * 64})
    write_catalog(path, images_only({"notes": other}))
    assert asyncio.run(source.load()).image("notes") == other


def get(app: object, path: str) -> httpx2.Response:
    async def scenario() -> httpx2.Response:
        async with httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app),  # type: ignore[arg-type]  # a Starlette app
            base_url="https://engine.invalid",
        ) as client:
            return await client.get(path)

    return asyncio.run(scenario())


def test_catalog_tools_lists_the_shared_endpoint() -> None:
    async def shared() -> tuple[ToolSpec, ...]:
        return (ToolSpec(name="search/find", description="Search."),)

    reply = get(build_app(None, shared_tools=shared), "/catalog/tools")
    assert reply.status_code == 200
    assert ToolListing.model_validate_json(reply.content).tools[0].name == "search/find"


def test_catalog_tools_without_a_domain_or_a_gateway() -> None:
    assert get(build_app(None), "/catalog/tools").status_code == 503

    async def broken() -> tuple[ToolSpec, ...]:
        raise OSError("connection refused")

    reply = get(build_app(None, shared_tools=broken), "/catalog/tools")
    assert reply.status_code == 502 and "OSError" in reply.json()["error"]


def test_the_wired_engine_serves_catalog_tools(tmp_path: Path) -> None:
    path = write_catalog(tmp_path / "catalog.json", images_only({"notes": NOTES}))
    service = wire(settings(tool_catalog=path), Resolver(), Registries())
    reply = get(service.app, "/catalog/tools")
    # No shared endpoint configured: nothing beyond the launched targets to approve.
    assert reply.status_code == 200 and reply.json() == {"tools": []}
