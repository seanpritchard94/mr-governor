"""memory-service's tool contract, as policies name it (architecture 7.5, plan 4.1).

memory-service is a long-lived, first-party MCP target shared by every
domain. Its contract is mr-governor's, so the core names it once:

- ``memory/recall_memory``: any role may get it; from 4.4 agent roles that
  hold it call it on their run's endpoint, where memory-service is a shared
  target (decision record 0025);
- ``memory/remember``: engine-only, so the policy model refuses it in any
  agent role and every write goes through the engine's outbox (4.3).

A domain pack adds :data:`MEMORY_CATALOG` to its tool catalog, so its
lifecycle's roles may name the memory tools. memory-service's own tests
check that its listing matches this catalog.
"""

from __future__ import annotations

import json
import re
from typing import Final

from pydantic import Field, JsonValue

from governor_core.policy.catalog import CatalogTool, ToolCatalog
from governor_core.policy.names import QualifiedTool
from governor_core.types.base import FrozenModel

__all__ = [
    "EVIDENCE_KEY_PATTERN",
    "MAX_EVIDENCE_BYTES",
    "MAX_MEMORY_CONTENT",
    "MAX_MEM_SCOPE",
    "MAX_SCOPE_KEY",
    "MEMORY_CATALOG",
    "MEMORY_KIND_PATTERN",
    "MEMORY_TARGET",
    "MemoryScope",
    "RECALL_MEMORY",
    "REMEMBER",
    "SOURCE_HASH_PATTERN",
    "check_evidence",
    "check_scope_domain",
    "is_memory_tool",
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
MAX_SCOPE_KEY: Final = 200
"""The longest key a domain's memory scope may have."""

_EVIDENCE_KEY: Final = re.compile(EVIDENCE_KEY_PATTERN)


def is_memory_tool(tool: QualifiedTool) -> bool:
    """Whether memory-service serves ``tool``.

    Memory fails open (architecture 7.5): the gateway drops memory-service
    from a session while it is down (``failureMode: failOpen``, decision
    record 0025), so a check that every role's tool is listed must not
    require these.
    """
    return tool.target == MEMORY_TARGET


def check_evidence(evidence: JsonValue) -> None:
    """Raise ``ValueError`` unless every key, at any depth, is a short
    identifier and the whole is at most :data:`MAX_EVIDENCE_BYTES` as JSON."""
    if len(json.dumps(evidence)) > MAX_EVIDENCE_BYTES:
        raise ValueError(f"the evidence is larger than {MAX_EVIDENCE_BYTES} bytes as JSON")

    def walk(value: JsonValue) -> None:
        if isinstance(value, dict):
            for name, inner in value.items():
                if not _EVIDENCE_KEY.fullmatch(name):
                    raise ValueError(f"evidence key {name[:40]!r} is not a short identifier")
                walk(inner)
        elif isinstance(value, list):
            for inner in value:
                walk(inner)

    walk(evidence)


def check_scope_domain(domain: str) -> None:
    """Raise ``ValueError`` if ``<domain>:<key>`` could exceed :data:`MAX_MEM_SCOPE`.

    The engine checks this when it starts, so no run fails mid-way on a claim
    it cannot mint.
    """
    if len(domain) + 1 + MAX_SCOPE_KEY > MAX_MEM_SCOPE:
        raise ValueError(
            f"the domain name {domain[:40]!r} is too long for a memory scope "
            f"(at most {MAX_MEM_SCOPE - MAX_SCOPE_KEY - 1} characters)"
        )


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

    key: str = Field(pattern=rf"^[A-Za-z0-9._:-]{{1,{MAX_SCOPE_KEY}}}$")
    source_hash: str | None = Field(default=None, pattern=SOURCE_HASH_PATTERN)

    def claim(self, domain: str) -> str:
        """The ``mem_scope`` claim, ``<domain>:<key>``; ``domain`` must pass :func:`check_scope_domain`."""
        check_scope_domain(domain)
        return f"{domain}:{self.key}"
