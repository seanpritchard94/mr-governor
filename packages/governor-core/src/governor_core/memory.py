"""memory-service's tool contract, as policies name it (architecture 7.5, plan 4.1).

memory-service is a long-lived, first-party MCP target shared by every
domain. Its contract is mr-governor's, so the core names it once:

- ``memory/recall_memory``: most roles may get it (4.4 adds it to agent roles);
- ``memory/remember``: engine-only, so the policy model refuses it in any
  agent role and every write goes through the engine's outbox (4.3).

A domain pack adds :data:`MEMORY_CATALOG` to its tool catalog, so its
lifecycle's roles may name the memory tools. memory-service's own tests
check that its listing matches this catalog.
"""

from __future__ import annotations

from typing import Final

from governor_core.policy.catalog import CatalogTool, ToolCatalog
from governor_core.policy.names import QualifiedTool

__all__ = ["MEMORY_CATALOG", "MEMORY_TARGET", "RECALL_MEMORY", "REMEMBER", "with_memory"]

MEMORY_TARGET: Final = "memory"
RECALL_MEMORY: Final = QualifiedTool.parse(f"{MEMORY_TARGET}/recall_memory")
REMEMBER: Final = QualifiedTool.parse(f"{MEMORY_TARGET}/remember")

MEMORY_CATALOG: Final = ToolCatalog(
    tools=(CatalogTool(name=RECALL_MEMORY), CatalogTool(name=REMEMBER, engine_only=True))
)


def with_memory(catalog: ToolCatalog) -> ToolCatalog:
    """``catalog`` plus memory-service's tools."""
    return ToolCatalog(tools=(*catalog.tools, *MEMORY_CATALOG.tools))
