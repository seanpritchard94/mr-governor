"""The engine's pinned tool catalog: its file, its start-up checks and ``GET /catalog/tools`` (plan 6.6)."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any

import httpx2
import pytest
from pydantic import SecretStr

from governor_core.composition import Resolver
from governor_core.errors import ConfigurationError
from governor_core.policy.pinned import (
    PinnedCatalog,
    PinnedTarget,
    TargetSource,
    ToolListing,
    Trust,
    UnapprovedImageError,
)
from governor_core.ports.launcher import ImageRef
from governor_core.types.tools import ToolSpec
from governor_engine.api import build_app
from governor_engine.catalog import FilePinnedCatalog
from governor_engine.settings import EngineSettings
from governor_engine.wiring import Registries, wire
from governor_example.catalog import listing_server
from governor_testkit.catalog import approve_kits, images_only, write_catalog

NOTES = ImageRef(repository="mr-governor/example", digest="sha256:" + "0" * 64)
NOTES_CATALOG = approve_kits({"library": (listing_server(), NOTES)}).catalog
"""The example domain's catalog, approved from its server's offline listing."""


OPERATOR_KEY = "operator-test-key"
_key_file = ""
"""The operator key's file for this test, which a configured domain needs (record 0030)."""


@pytest.fixture(autouse=True)
def _operator_key_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "operator.key"
    path.write_text(OPERATOR_KEY + "\n")
    monkeypatch.setattr(sys.modules[__name__], "_key_file", str(path))


def settings(**extra: object) -> EngineSettings:
    return EngineSettings.model_validate(
        {
            "domain": {"adapter": "example"},
            "worker_url": "https://worker.invalid",
            "operator_key_file": _key_file,
            # G6 (plan 6.5): a domain needs its output guard; never called here.
            "output_guard": {
                "adapter": "guard-service",
                "options": {"url": "https://guard-service.invalid:8443"},
            },
            **extra,
        }
    )


def test_a_catalog_for_another_domain_stops_the_engine_at_start(tmp_path: Path) -> None:
    path = write_catalog(tmp_path / "catalog.json", images_only({"notes": NOTES}))
    with pytest.raises(ConfigurationError, match="does not approve"):
        wire(settings(tool_catalog=path), Resolver(), Registries())
    path = write_catalog(tmp_path / "other.json", NOTES_CATALOG.without(["library"]))
    with pytest.raises(ConfigurationError, match="does not approve"):
        wire(settings(tool_catalog=path), Resolver(), Registries())


def test_a_domain_needs_a_catalog() -> None:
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


def get(app: object, path: str, key: str | None = OPERATOR_KEY) -> httpx2.Response:
    headers = {"authorization": f"Bearer {key}"} if key is not None else {}

    async def scenario() -> httpx2.Response:
        async with httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app),  # type: ignore[arg-type]  # a Starlette app
            base_url="https://engine.invalid",
        ) as client:
            return await client.get(path, headers=headers)

    return asyncio.run(scenario())


# Any: build_app's keyword arguments, passed through.
def operator_app(**kwargs: Any) -> object:
    return build_app(None, operator_key=SecretStr(OPERATOR_KEY), **kwargs)


def test_catalog_tools_lists_the_shared_endpoint() -> None:
    async def shared() -> tuple[ToolSpec, ...]:
        return (ToolSpec(name="search/find", description="Search."),)

    reply = get(operator_app(shared_tools=shared), "/catalog/tools")
    assert reply.status_code == 200
    assert ToolListing.model_validate_json(reply.content).tools[0].name == "search/find"


@pytest.mark.parametrize("key", [None, "", "wrong-key"], ids=["none", "empty", "wrong"])
def test_catalog_tools_needs_the_operator_key(key: str | None) -> None:
    """The listing is one G7 does not compare and the worker reaches this API, so
    only the operator's key opens it (record 0028)."""
    listed: list[bool] = []

    async def shared() -> tuple[ToolSpec, ...]:
        listed.append(True)
        return ()

    reply = get(operator_app(shared_tools=shared), "/catalog/tools", key=key)
    assert reply.status_code == 401
    assert listed == []


def test_catalog_tools_refuses_everyone_without_an_operator_key() -> None:
    async def shared() -> tuple[ToolSpec, ...]:
        return ()

    reply = get(build_app(None, shared_tools=shared), "/catalog/tools")
    assert reply.status_code == 401


def test_catalog_tools_without_a_domain_or_a_gateway() -> None:
    assert get(operator_app(), "/catalog/tools").status_code == 503

    async def broken() -> tuple[ToolSpec, ...]:
        raise OSError("connection refused")

    reply = get(operator_app(shared_tools=broken), "/catalog/tools")
    assert reply.status_code == 502 and "OSError" in reply.json()["error"]


def test_the_wired_engine_serves_catalog_tools(tmp_path: Path) -> None:
    path = write_catalog(tmp_path / "catalog.json", NOTES_CATALOG)
    key = tmp_path / "operator.key"
    key.write_text(OPERATOR_KEY + "\n")
    service = wire(
        settings(tool_catalog=path, operator_key_file=str(key)), Resolver(), Registries()
    )
    assert get(service.app, "/catalog/tools", key="wrong").status_code == 401
    reply = get(service.app, "/catalog/tools")
    # No shared endpoint configured: a refusal, never an empty listing that
    # approval would read as "no live targets".
    assert reply.status_code == 503 and "GOVERNOR_GATEWAY_MCP_URL" in reply.json()["error"]


def test_a_catalog_with_no_image_for_a_tool_server_stops_the_engine(tmp_path: Path) -> None:
    library = NOTES_CATALOG.targets["library"]
    live = PinnedTarget.pin(
        {t.name: ToolSpec(name=t.name, description=t.description, input_schema=t.input_schema)
         for t in library.tools},
        source=TargetSource.LIVE,
        trust=Trust.FIRST_PARTY,
        approved_at=library.approved_at,
    )  # fmt: skip
    path = write_catalog(tmp_path / "catalog.json", PinnedCatalog(targets={"library": live}))
    with pytest.raises(UnapprovedImageError, match="library"):
        wire(settings(tool_catalog=path), Resolver(), Registries())
