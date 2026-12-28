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
"""

from __future__ import annotations

from functools import cache

from governor_core.memory import with_memory
from governor_core.policy.catalog import CatalogTool, ToolCatalog
from governor_core.policy.names import QualifiedTool
from governor_example.config import ResearchOptions
from governor_example.corpus import Corpus
from governor_example.library import TARGET, build_library

__all__ = ["FETCH", "FETCH_TARGET", "tool_catalog"]

FETCH_TARGET = "fetch"
FETCH = QualifiedTool(target=FETCH_TARGET, tool="fetch")
"""The third-party fetch tool: an egress tool, marked risky once 6.7 builds the mark."""

_CATALOG_CORPUS = "catalog"


@cache
def tool_catalog() -> ToolCatalog:
    """The ``library`` server's listing, with its engine-only marks, plus
    ``fetch/fetch`` and memory-service's tools, which the engine role holds
    (plan 4.1)."""
    library = build_library(
        ResearchOptions(corpus=_CATALOG_CORPUS), Corpus(_CATALOG_CORPUS, ())
    ).catalog(TARGET)
    return with_memory(ToolCatalog(tools=(*library.tools, CatalogTool(name=FETCH))))
