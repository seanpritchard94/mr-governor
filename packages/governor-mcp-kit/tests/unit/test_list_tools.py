"""The list-tools entrypoint: what it prints is what the server lists over MCP (plan 6.6)."""

from __future__ import annotations

import asyncio
import io
import json

from pydantic import Field

from governor_core.policy.pinned import PinnedTarget, TargetSource, Trust
from governor_core.ports.launcher import ImageRef
from governor_mcp_kit.list_tools import ServerListing, listing_of, main
from governor_mcp_kit.schemas import ToolOutput, ToolParams
from governor_mcp_kit.server import KitServer, ToolContext
from governor_testkit.catalog import APPROVED_AT, server_listing

IMAGE = ImageRef(repository="mr-governor/kit", digest="sha256:" + "b" * 64)


class EchoParams(ToolParams):
    text: str = Field(min_length=1, description="What to echo.")


def build() -> KitServer:
    kit = KitServer("kit")

    @kit.tool(params=EchoParams, description="Echo the text.")
    async def echo(ctx: ToolContext, params: EchoParams) -> ToolOutput:
        return ToolOutput(message=params.text)

    return kit


def test_the_offline_listing_pins_the_same_hashes_as_the_live_one() -> None:
    kit = build()
    offline = {t.name: t for t in listing_of(kit).tools}
    live = asyncio.run(server_listing(kit.server))
    assert set(offline) == set(live)
    assert {"echo", "open_visit", "cancel_jobs", "get_job_status"} <= set(offline)

    def pin(tools: dict[str, object]) -> PinnedTarget:
        return PinnedTarget.pin(
            tools,  # type: ignore[arg-type]  # both are ToolSpec mappings
            source=TargetSource.IMAGE,
            trust=Trust.FIRST_PARTY,
            approved_at=APPROVED_AT,
            image=IMAGE,
        )

    assert pin(dict(offline)).listing_sha256 == pin(dict(live)).listing_sha256


def test_main_prints_the_only_servers_listing() -> None:
    out = io.StringIO()
    assert main([], stdout=out, factories=lambda: {"kit": build}) == 0
    listing = ServerListing.model_validate(json.loads(out.getvalue()))
    assert listing.server == "kit"
    assert "echo" in {t.name for t in listing.tools}


def test_main_needs_exactly_one_server() -> None:
    err = io.StringIO()
    assert main([], stderr=err, factories=dict) == 2
    assert "none" in err.getvalue()
    two = {"kit": build, "other": build}
    assert main([], stderr=io.StringIO(), factories=lambda: two) == 2
    assert main(["--target", "kit"], stdout=io.StringIO(), factories=lambda: two) == 0


def test_a_factory_must_build_a_kit_server() -> None:
    err = io.StringIO()
    assert main([], stderr=err, factories=lambda: {"bad": object}) == 2
    assert "did not return a KitServer" in err.getvalue()
