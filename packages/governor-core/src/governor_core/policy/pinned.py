"""The pinned tool catalog (architecture 7.2, plan 6.6, guard point G7).

The catalog is a snapshot of every target's tools: each tool's name,
description and JSON Schemas, with a hash of each and of the whole listing.
``mrg catalog approve`` is its only writer. The engine reads it at the start
of every run and

- starts each per-run target only from the image digest the catalog
  approved (:meth:`PinnedCatalog.image`), so a launched target's tools are
  the ones approved with that digest;
- compares the tools the gateway lists with the snapshot at preflight, for
  every target (:meth:`PinnedCatalog.drift`), and fails the run on any
  difference: a tool added, removed, or with a changed description or schema;
- compares the third-party targets again at the start of every phase visit,
  so a server that changes a tool after preflight (a "rug pull") stops the
  run before the next visit sees the change.

A target is pinned by one of two sources. ``image`` targets are the per-run
servers the engine launches: approval lists the image offline (the MCP kit's
list-tools entrypoint) and records its digest. ``live`` targets are every
other target behind the gateway, first-party services such as memory
included: approval asks the engine to list them through the gateway with a
catalog token. A launched image is always first-party; a live target is
first- or third-party, and only third-party ones are rechecked per visit.

The hashes are SHA-256 over canonical JSON (sorted keys, no spaces), so a
schema whose keys are reordered is the same schema. Each hash is checked
when the catalog is read, so a hand edit that changes a description without
re-approving fails loudly instead of approving the edit.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Collection, Iterable, Mapping
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Literal, Protocol, Self, runtime_checkable

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationError, model_validator

from governor_core.errors import ConfigurationError
from governor_core.policy.names import TARGET_PATTERN, TOOL_PATTERN, QualifiedTool
from governor_core.ports.launcher import ImageRef
from governor_core.types.json import JsonObject, JsonValue
from governor_core.types.tools import ToolSpec

__all__ = [
    "CatalogDriftError",
    "DriftKind",
    "FilePinnedCatalog",
    "PinnedCatalog",
    "PinnedCatalogSource",
    "PinnedTarget",
    "PinnedTool",
    "StaticPinnedCatalog",
    "TargetSource",
    "ToolDrift",
    "ToolListing",
    "Trust",
    "UnapprovedImageError",
    "canonical_hash",
]

_TOOL = f"^{TOOL_PATTERN.pattern}$"
_HASH = r"^sha256:[0-9a-f]{64}$"


def canonical_hash(value: JsonValue) -> str:
    """``sha256:<hex>`` of ``value`` as canonical JSON (sorted keys, no spaces, UTF-8)."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


class TargetSource(StrEnum):
    """How a target was listed for approval."""

    IMAGE = "image"
    """A per-run target the engine launches, listed offline from its image."""
    LIVE = "live"
    """Any other target, listed through the gateway."""


class Trust(StrEnum):
    FIRST_PARTY = "first-party"
    THIRD_PARTY = "third-party"
    """Rechecked at the start of every phase visit, as well as at preflight."""


class PinnedTool(BaseModel):
    """One tool as approved: what the model is shown, and its hash."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(pattern=_TOOL)
    """The tool's name on its target (unqualified)."""
    description: str
    input_schema: JsonObject
    output_schema: JsonObject | None = None
    sha256: str = Field(pattern=_HASH)

    @staticmethod
    def _body(
        name: str, description: str, input_schema: JsonObject, output_schema: JsonObject | None
    ) -> JsonObject:
        return {
            "name": name,
            "description": description,
            "input_schema": input_schema,
            "output_schema": output_schema,
        }

    @classmethod
    def of(cls, name: str, spec: ToolSpec) -> Self:
        """Pin ``spec`` under its unqualified ``name``."""
        body = cls._body(name, spec.description, spec.input_schema, spec.output_schema)
        return cls(
            name=name,
            description=spec.description,
            input_schema=spec.input_schema,
            output_schema=spec.output_schema,
            sha256=canonical_hash(body),
        )

    @model_validator(mode="after")
    def _hash_matches(self) -> Self:
        body = self._body(self.name, self.description, self.input_schema, self.output_schema)
        if canonical_hash(body) != self.sha256:
            raise ValueError(
                f"tool {self.name!r}: its hash does not match its description and schemas "
                "(re-approve the catalog rather than editing it)"
            )
        return self


def _listing_hash(tools: Iterable[PinnedTool]) -> str:
    return canonical_hash([[t.name, t.sha256] for t in sorted(tools, key=lambda t: t.name)])


class PinnedTarget(BaseModel):
    """One target's approved tools, and for a launched target its image."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source: TargetSource
    trust: Trust
    image: ImageRef | None = None
    """The approved image, for an ``image`` target; ``None`` for a ``live`` one."""
    approved_at: AwareDatetime
    tools: tuple[PinnedTool, ...]
    listing_sha256: str = Field(pattern=_HASH)

    @classmethod
    def pin(
        cls,
        tools: Mapping[str, ToolSpec],
        *,
        source: TargetSource,
        trust: Trust,
        approved_at: datetime,
        image: ImageRef | None = None,
    ) -> Self:
        """Pin ``tools`` (unqualified name to spec) as one target's listing."""
        pinned = tuple(PinnedTool.of(name, spec) for name, spec in sorted(tools.items()))
        return cls(
            source=source,
            trust=trust,
            image=image,
            approved_at=approved_at,
            tools=pinned,
            listing_sha256=_listing_hash(pinned),
        )

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        names = [t.name for t in self.tools]
        if names != sorted(set(names)):
            raise ValueError("a target's tools must be unique and sorted by name")
        if _listing_hash(self.tools) != self.listing_sha256:
            raise ValueError("the target's listing hash does not match its tools")
        if self.source is TargetSource.IMAGE:
            if self.image is None:
                raise ValueError("an image target must name its approved image")
            if self.trust is not Trust.FIRST_PARTY:
                raise ValueError("a launched image is first-party")
        elif self.image is not None:
            raise ValueError("a live target has no image")
        return self

    def drift(self, target: str, live: Mapping[str, ToolSpec]) -> tuple[ToolDrift, ...]:
        """How ``live`` (unqualified name to spec) differs from this target's snapshot."""
        pinned = {t.name: t for t in self.tools}
        found: list[ToolDrift] = []
        for name in sorted(set(pinned) | set(live)):
            tool = QualifiedTool(target=target, tool=name)
            if name not in live:
                found.append(ToolDrift(tool=tool, kind=DriftKind.REMOVED))
            elif name not in pinned:
                found.append(ToolDrift(tool=tool, kind=DriftKind.ADDED))
            elif PinnedTool.of(name, live[name]).sha256 != pinned[name].sha256:
                found.append(ToolDrift(tool=tool, kind=DriftKind.CHANGED))
        return tuple(found)


class DriftKind(StrEnum):
    ADDED = "added"
    """Listed, but not in the snapshot (or its whole target is unapproved)."""
    REMOVED = "removed"
    """In the snapshot, but not listed."""
    CHANGED = "changed"
    """Listed with a description or schema other than the approved one."""
    REPEATED = "repeated"
    """Listed more than once."""


class ToolDrift(BaseModel):
    """One difference between the gateway's listing and the snapshot."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tool: QualifiedTool
    kind: DriftKind

    def __str__(self) -> str:
        return f"{self.tool} ({self.kind})"


class CatalogDriftError(Exception):
    """The gateway lists tools other than the pinned catalog approved. The run stops.

    It stays stopped until someone re-approves the catalog (``mrg catalog
    approve``); the engine reads the catalog again for the next run.
    """

    def __init__(self, drift: Iterable[ToolDrift], *, after: str) -> None:
        self.drift = tuple(drift)
        self.after = after
        listed = ", ".join(str(d) for d in self.drift)
        super().__init__(
            f"the tool listing at {after} differs from the pinned catalog: {listed}. "
            "Re-approve the catalog (mrg catalog approve) if the change is intended."
        )


class UnapprovedImageError(ConfigurationError):
    """The catalog approves no image for a target the engine must launch."""


class PinnedCatalog(BaseModel):
    """Every approved target, by name. Written only by ``mrg catalog approve``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Literal[1] = 1
    targets: dict[str, PinnedTarget] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _target_names(self) -> Self:
        bad = sorted(t for t in self.targets if not TARGET_PATTERN.fullmatch(t))
        if bad:
            raise ValueError(f"invalid target names {bad}")
        return self

    def names(self) -> frozenset[QualifiedTool]:
        """Every approved tool, qualified."""
        return frozenset(
            QualifiedTool(target=name, tool=tool.name)
            for name, target in self.targets.items()
            for tool in target.tools
        )

    def unapproved(
        self,
        agent_tools: Iterable[QualifiedTool],
        engine_tools: Iterable[QualifiedTool],
        *,
        launched: Collection[str] = (),
    ) -> frozenset[QualifiedTool]:
        """The role tools this catalog must approve and does not.

        Every agent role's tool must be approved: the model is shown its
        description. An engine-only tool must be approved once its target is
        one the catalog approves or the domain launches. An engine-only tool
        on any other target (memory-service's ``remember`` before memory-service
        is approved as a live target) is left to preflight's listing
        comparison, which reports any tool the gateway lists for a target the
        catalog does not approve as an addition, so nothing unapproved is
        ever called. The engine never shows a model those descriptions.

        An agent role's tool on a target the domain does not launch (a live
        target: memory-service's ``recall_memory`` from plan 4.4, the research
        domain's third-party ``fetch``) is left to the same comparison until
        its target is approved: a live target is approved from the engine's
        listing of the running gateway (``mrg catalog approve --live``), which
        an engine that refused to start could not give. Until then preflight
        fails every run whose endpoint lists it, before any model sees it.
        """
        known = set(self.targets) | set(launched)
        agent = set(agent_tools)
        live = {t for t in agent if t.target not in launched}
        deferred = live | set(engine_tools)
        wanted = (agent - deferred) | {t for t in deferred if t.target in known}
        return frozenset(wanted) - self.names()

    def image(self, target: str) -> ImageRef:
        """The approved image of launched ``target``."""
        entry = self.targets.get(target)
        if entry is None or entry.image is None:
            raise UnapprovedImageError(
                f"the pinned catalog approves no image for tool server {target!r} "
                "(mrg catalog approve --image)"
            )
        return entry.image

    def third_party(self) -> frozenset[str]:
        """The targets rechecked at the start of every phase visit."""
        return frozenset(n for n, t in self.targets.items() if t.trust is Trust.THIRD_PARTY)

    def drift(
        self, listing: Iterable[ToolSpec], *, targets: Collection[str] | None = None
    ) -> tuple[ToolDrift, ...]:
        """How ``listing`` (qualified names, as a ``ToolSession`` lists them) differs.

        With ``targets``, only those targets are compared. Without, every
        approved target is, and every listed tool of a target the catalog does
        not approve is an addition. A name listed twice is drift whatever
        either copy says: the model would be shown both, and only one could
        be compared.
        """
        live: dict[str, dict[str, ToolSpec]] = {}
        repeated: set[QualifiedTool] = set()
        for spec in listing:
            name = QualifiedTool.parse(spec.name)
            served = live.setdefault(name.target, {})
            if name.tool in served:
                repeated.add(name)
            served[name.tool] = spec
        names = sorted(set(targets) if targets is not None else set(self.targets) | set(live))
        found: list[ToolDrift] = [
            ToolDrift(tool=t, kind=DriftKind.REPEATED)
            for t in sorted(repeated, key=str)
            if t.target in names
        ]
        for target in names:
            served = live.get(target, {})
            entry = self.targets.get(target)
            if entry is None:
                found += [
                    ToolDrift(tool=QualifiedTool(target=target, tool=t), kind=DriftKind.ADDED)
                    for t in sorted(served)
                ]
            else:
                found += entry.drift(target, served)
        return tuple(found)

    def shown_drift(self, listing: Iterable[ToolSpec]) -> tuple[ToolDrift, ...]:
        """How a listing a role was shown differs: :meth:`drift` without removals.

        The gateway filters each ``tools/list`` by the caller's role, so an
        approved tool the listing leaves out is no drift; a tool added,
        changed or repeated is. guard-service compares every listing the
        gateway returns this way (plan 6.4).
        """
        return tuple(d for d in self.drift(listing) if d.kind is not DriftKind.REMOVED)

    def updated(self, targets: Mapping[str, PinnedTarget]) -> PinnedCatalog:
        """This catalog with ``targets`` added or replaced, and every other target kept."""
        return PinnedCatalog(targets={**self.targets, **targets})

    def without(self, names: Iterable[str]) -> PinnedCatalog:
        drop = set(names)
        return PinnedCatalog(targets={n: t for n, t in self.targets.items() if n not in drop})


class ToolListing(BaseModel):
    """A ``tools/list`` result with qualified names: the engine's ``GET /catalog/tools`` body."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tools: tuple[ToolSpec, ...]


@runtime_checkable
class PinnedCatalogSource(Protocol):
    """Where the engine reads the catalog: at the start of every run, so a
    re-approval takes effect without restarting the engine."""

    async def load(self) -> PinnedCatalog: ...


class StaticPinnedCatalog:
    """A catalog held in memory: for tests, and for a domain with no targets."""

    def __init__(self, catalog: PinnedCatalog | None = None) -> None:
        self.catalog = catalog if catalog is not None else PinnedCatalog()

    async def load(self) -> PinnedCatalog:
        return self.catalog


class FilePinnedCatalog:
    """A ``PinnedCatalogSource`` reading one JSON file, afresh whenever it changes.

    ``mrg catalog approve`` writes the file and nothing else does. The engine
    reads it at start and at every run (plan 6.6); guard-service reads it for
    every ``tools/list`` it compares (plan 6.4), so a re-approval needs no
    restart of either. ``load`` checks the file's identity (device, inode,
    size and modification time, which the atomic replace of ``approve``
    always changes) and parses it again only when it differs, so a listing
    waits on no file read, and on no worker thread, while nothing changed.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self._cached: tuple[tuple[int, int, int, int], PinnedCatalog] | None = None

    def read(self) -> PinnedCatalog:
        try:
            return PinnedCatalog.model_validate_json(self.path.read_bytes())
        except (OSError, ValidationError) as exc:
            raise ConfigurationError(
                f"cannot read the pinned tool catalog {str(self.path)!r}: {exc}"
            ) from exc

    async def load(self) -> PinnedCatalog:
        try:
            info = self.path.stat()
        except OSError as exc:
            self._cached = None
            raise ConfigurationError(
                f"cannot read the pinned tool catalog {str(self.path)!r}: {exc}"
            ) from exc
        identity = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
        if self._cached is not None and self._cached[0] == identity:
            return self._cached[1]
        catalog = await asyncio.to_thread(self.read)
        self._cached = (identity, catalog)
        return catalog
