"""The list-tools entrypoint: print an image's tool listing without serving (plan 6.6).

``mrg catalog approve`` lists each per-run image offline by running::

    docker run --rm --network none <image> python -m governor_mcp_kit.list_tools

which prints one JSON object, :class:`ServerListing`, on stdout and exits.
It reads no environment, opens no port and loads no data: it builds the
image's server from its ``governor.tool_server`` entry point, a function
that takes no arguments and returns the :class:`KitServer` with every tool
registered, and prints what the server's ``tools/list`` would return.

A tool server package registers its factory in its ``pyproject.toml``::

    [project.entry-points."governor.tool_server"]
    ds-tools = "governor_ds_tools.server:listing_server"

An image holds one tool server, so the entrypoint lists the only one it
finds; ``--target`` picks one where an environment holds several (as the
workspace does). Exit codes: 0 with the listing printed, 2 when no factory,
or more than one without ``--target``, is found.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Mapping, Sequence
from importlib.metadata import EntryPoint, entry_points
from typing import TextIO

from pydantic import BaseModel, ConfigDict

from governor_core.types.tools import ToolSpec
from governor_mcp_kit.server import KitServer

__all__ = ["ENTRY_POINT_GROUP", "ServerListing", "listing_of", "main"]

ENTRY_POINT_GROUP = "governor.tool_server"
"""Where tool server packages register a no-argument factory of their ``KitServer``."""


class ServerListing(BaseModel):
    """A server's name and its tools, as ``tools/list`` shows them (unqualified names)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    server: str
    tools: tuple[ToolSpec, ...]


def listing_of(kit: KitServer) -> ServerListing:
    """What ``kit`` lists, as a gateway session would read it."""
    return ServerListing(
        server=kit.name,
        tools=tuple(
            ToolSpec(
                name=tool.name,
                description=tool.description or "",
                input_schema=tool.input_schema,
                output_schema=tool.output_schema,
            )
            for tool in kit.listing()
        ),
    )


type Factory = Callable[[], object]
"""Builds a tool server; a registered factory must return a :class:`KitServer`."""


def _loader(entry: EntryPoint) -> Factory:
    def build() -> object:
        factory: Factory = entry.load()
        return factory()

    return build


def _factories() -> dict[str, Factory]:
    """Each registered factory, loaded only when it is called."""
    return {ep.name: _loader(ep) for ep in entry_points(group=ENTRY_POINT_GROUP)}


def main(
    argv: Sequence[str] | None = None,
    *,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
    factories: Callable[[], Mapping[str, Factory]] = _factories,
) -> int:
    out, err = stdout or sys.stdout, stderr or sys.stderr
    parser = argparse.ArgumentParser(prog="python -m governor_mcp_kit.list_tools")
    parser.add_argument("--target", help="the tool server to list, if several are installed")
    args = parser.parse_args(argv)
    found = dict(factories())
    if args.target is not None:
        found = {k: v for k, v in found.items() if k == args.target}
    if len(found) != 1:
        names = sorted(found) or "none"
        print(f"expected one {ENTRY_POINT_GROUP} entry point, found {names}", file=err)
        return 2
    ((name, factory),) = found.items()
    kit = factory()
    if not isinstance(kit, KitServer):
        print(f"the {name!r} factory did not return a KitServer", file=err)
        return 2
    print(listing_of(kit).model_dump_json(), file=out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
