"""The research domain's tool manifest: every tool its targets serve (plan 8.3).

- ``library`` is the domain's own server, launched per run. Its tools are
  read from a server's own listing, so the catalog cannot drift from the
  tools the server really registers.
- ``fetch`` is the MCP project's reference ``fetch`` server, unmodified,
  shared by every run and joined to each run's gateway endpoint by the
  deployment (``gateway.shared_targets``, decision record 0019). It is
  third-party: the gateway brokers its credential, and the domain never
  launches it, so it is in the catalog but not in the profile's
  ``tool_servers``. Its one tool's name and the arguments the prompts name
  are from its documentation (``url``, ``max_length``, ``start_index``,
  ``raw``).
- ``memory`` is memory-service's, which the engine role holds for priming
  and the outbox (plan 4.1) and Gather for recall (4.4).
"""

from __future__ import annotations

from functools import cache

from governor_core.memory import with_memory
from governor_core.policy.catalog import CatalogTool, ToolCatalog
from governor_core.policy.names import QualifiedTool
from governor_example.config import ResearchOptions
from governor_example.corpus import Corpus
from governor_example.library import TARGET, build_library
from governor_mcp_kit.server import KitServer

__all__ = ["FETCH", "FETCH_TARGET", "listing_server", "tool_catalog"]

FETCH_TARGET = "fetch"
FETCH = QualifiedTool(target=FETCH_TARGET, tool="fetch")
"""The third-party fetch tool: an egress tool, marked risky once 6.7 builds the mark."""

_CATALOG_CORPUS = "catalog"


def listing_server() -> KitServer:
    """The library as the list-tools entrypoint lists it (plan 6.6): its tools do
    not depend on the corpus, so an empty placeholder corpus will do."""
    return build_library(ResearchOptions(corpus=_CATALOG_CORPUS), Corpus(_CATALOG_CORPUS, ()))


@cache
def tool_catalog() -> ToolCatalog:
    """The ``library`` server's listing, with its engine-only marks, plus
    ``fetch/fetch`` and memory-service's tools."""
    library = listing_server().catalog(TARGET)
    return with_memory(ToolCatalog(tools=(*library.tools, CatalogTool(name=FETCH))))
