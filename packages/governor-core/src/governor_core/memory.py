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

from pydantic import Field

from governor_core.policy.catalog import CatalogTool, ToolCatalog
from governor_core.policy.names import QualifiedTool
from governor_core.types.base import FrozenModel

__all__ = [
    "EVIDENCE_KEY_PATTERN",
    "MAX_EVIDENCE_BYTES",
    "MAX_MEMORY_CONTENT",
    "MAX_MEM_SCOPE",
    "MEMORY_CATALOG",
    "MEMORY_KIND_PATTERN",
    "MEMORY_TARGET",
    "MemoryScope",
    "RECALL_MEMORY",
    "REMEMBER",
    "SOURCE_HASH_PATTERN",
    "with_memory",
]

MEMORY_TARGET: Final = "memory"
RECALL_MEMORY: Final = QualifiedTool.parse(f"{MEMORY_TARGET}/recall_memory")
REMEMBER: Final = QualifiedTool.parse(f"{MEMORY_TARGET}/remember")

# The limits of ``remember``'s arguments and the scope claim, shared by
# memory-service (which enforces them) and the domain memory policies (whose
# facts must fit them, plan 4.2).
MEMORY_KIND_PATTERN: Final = r"^[a-z][a-z0-9_.-]{0,63}$"
"""A memory's ``kind``: a short lower-case identifier (``ds.model_result``)."""
MAX_MEMORY_CONTENT: Final = 4000
"""The most characters one memory's content may hold."""
EVIDENCE_KEY_PATTERN: Final = r"[A-Za-z0-9_.-]{1,64}"
"""Every key of a memory's evidence, at any depth (keys are not redacted)."""
MAX_EVIDENCE_BYTES: Final = 16_384
"""The largest evidence object a write may carry, as JSON."""
SOURCE_HASH_PATTERN: Final = r"^[A-Za-z0-9:_-]{1,128}$"
"""The content hash of the input a memory came from."""
MAX_MEM_SCOPE: Final = 256
"""The longest ``mem_scope`` claim (``<domain>:<key>``)."""

MEMORY_CATALOG: Final = ToolCatalog(
    tools=(CatalogTool(name=RECALL_MEMORY), CatalogTool(name=REMEMBER, engine_only=True))
)


def with_memory(catalog: ToolCatalog) -> ToolCatalog:
    """``catalog`` plus memory-service's tools."""
    return ToolCatalog(tools=(*catalog.tools, *MEMORY_CATALOG.tools))


class MemoryScope(FrozenModel):
    """A run's memory scope, as its domain's memory policy derives it (plan 4.2).

    The engine policy's ``preflight`` returns it on ``Proceed``, because only
    preflight sees the run's inputs. The engine turns it into the tokens'
    ``mem_scope`` claim (:meth:`claim`); memory-service treats the claim as
    opaque. ``source_hash`` is the content hash of this run's input, which
    the outbox records on every item the run writes (4.3), so priming can
    tell items from the same data from items that only share the key.
    """

    key: str = Field(pattern=r"^[A-Za-z0-9._:-]{1,200}$")
    source_hash: str | None = Field(default=None, pattern=SOURCE_HASH_PATTERN)

    def claim(self, domain: str) -> str:
        """The ``mem_scope`` claim, ``<domain>:<key>``."""
        claim = f"{domain}:{self.key}"
        if len(claim) > MAX_MEM_SCOPE:
            raise ValueError(
                f"the memory scope {claim[:40]!r}... is over {MAX_MEM_SCOPE} characters"
            )
        return claim
