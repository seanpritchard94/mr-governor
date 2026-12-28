"""``mrg catalog approve``: the pinned tool catalog's only writer (plan 6.6, architecture 7.2).

It updates one catalog file (:class:`~governor_core.policy.pinned.PinnedCatalog`)
and keeps every target it is not told to approve::

    mrg catalog approve --catalog FILE --image ds-tools=mr-governor/ds-tools:dev
    mrg catalog approve --catalog FILE --live [--first-party memory]

- ``--image TARGET=REF`` approves one per-run image: it resolves ``REF`` to
  the image's id on the local Docker daemon, lists the image offline by
  running its list-tools entrypoint (``python -m governor_mcp_kit.list_tools
  --target TARGET``, with no network, a read-only root and no capabilities),
  and pins that listing with the image's repository and id. Only that
  target changes, which is the image-only approval compose and CI run on the
  image they have just built (review queue, open finding 1): a third-party
  target's listing is never re-approved by a build.
- ``--live`` asks the engine (``GET /catalog/tools``) to list every other
  target through the gateway with a catalog token, and replaces every live
  target with what it lists: a live target it no longer lists is dropped,
  so the engine's preflight then refuses it. Live targets are third-party
  unless ``--first-party`` names them; third-party ones are rechecked at the
  start of every phase visit.

It prints what changed, tool by tool, so the person approving sees what
they approve. ``--check`` writes nothing and exits 1 if anything would
change. The file is replaced atomically.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Protocol, TextIO

from pydantic import ValidationError

from governor_core.budget import utc_now
from governor_core.policy.names import TARGET_PATTERN, QualifiedTool
from governor_core.policy.pinned import (
    PinnedCatalog,
    PinnedTarget,
    TargetSource,
    ToolDrift,
    Trust,
)
from governor_core.ports.launcher import ImageRef
from governor_core.types.tools import ToolSpec

__all__ = [
    "LIST_TOOLS_COMMAND",
    "ApprovalError",
    "DockerCli",
    "ImageApproval",
    "ImageInfo",
    "SubprocessDocker",
    "approve",
    "parse_image",
]

LIST_TOOLS_COMMAND = ("python", "-m", "governor_mcp_kit.list_tools")
"""The list-tools entrypoint every MCP-kit image carries (``governor_mcp_kit.list_tools``)."""

_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")


class ApprovalError(Exception):
    """The approval could not list a target, or was asked for something invalid."""


@dataclass(frozen=True, slots=True)
class ImageInfo:
    """What the Docker daemon says about an image: its id and its ``repo:tag`` names."""

    id: str
    repo_tags: tuple[str, ...]


class DockerCli(Protocol):
    """The Docker operations approval needs (the CLI on the host, or a fake in tests)."""

    def inspect(self, reference: str) -> ImageInfo: ...

    def list_tools(self, image_id: str, target: str) -> str:
        """Run the image's list-tools entrypoint, offline; its standard output."""
        ...


class SubprocessDocker:
    """``docker`` on the host's ``PATH``."""

    def __init__(self, docker: str = "docker", timeout: float = 300.0) -> None:
        self._docker = docker
        self._timeout = timeout

    def _run(self, *args: str) -> str:
        try:
            done = subprocess.run(  # noqa: S603 - fixed argv, no shell
                [self._docker, *args],
                capture_output=True,
                text=True,
                timeout=self._timeout,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ApprovalError(f"docker {args[0]} failed: {exc}") from exc
        if done.returncode != 0:
            raise ApprovalError(f"docker {args[0]} exited {done.returncode}: {done.stderr[-500:]}")
        return done.stdout

    def inspect(self, reference: str) -> ImageInfo:
        text = self._run("image", "inspect", "--format", "{{json .}}", reference)
        try:
            body = json.loads(text)
            return ImageInfo(id=str(body["Id"]), repo_tags=tuple(body.get("RepoTags") or ()))
        except (ValueError, KeyError, TypeError) as exc:
            raise ApprovalError(f"unreadable docker image inspect for {reference}: {exc}") from exc

    def list_tools(self, image_id: str, target: str) -> str:
        return self._run(
            "run",
            "--rm",
            "--network",
            "none",
            "--read-only",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--entrypoint",
            LIST_TOOLS_COMMAND[0],
            image_id,
            *LIST_TOOLS_COMMAND[1:],
            "--target",
            target,
        )


@dataclass(frozen=True, slots=True)
class ImageApproval:
    """``--image TARGET=REF``."""

    target: str
    reference: str


def parse_image(text: str) -> ImageApproval:
    target, sep, reference = text.partition("=")
    if not sep or not reference or not TARGET_PATTERN.fullmatch(target):
        raise ApprovalError(f"--image takes TARGET=REF (a target name and an image), not {text!r}")
    return ImageApproval(target=target, reference=reference)


def _repository(reference: str, info: ImageInfo) -> str:
    """The image repository ``reference`` names, without its tag or digest."""
    name = reference.split("@", 1)[0]
    last = name.rsplit("/", 1)[-1]
    if ":" in last:
        name = name[: len(name) - len(last)] + last.split(":", 1)[0]
    if _DIGEST.fullmatch(reference) or not name:
        # An image id names no repository: take it from the image's one tag.
        repos = {tag.rsplit(":", 1)[0] for tag in info.repo_tags}
        if len(repos) != 1:
            raise ApprovalError(
                f"{reference} names no repository and the image has {sorted(repos) or 'none'}: "
                "pass REPOSITORY:TAG"
            )
        (name,) = repos
    return name


def _approve_image(docker: DockerCli, approval: ImageApproval, now: datetime) -> PinnedTarget:
    info = docker.inspect(approval.reference)
    if not _DIGEST.fullmatch(info.id):
        raise ApprovalError(f"image {approval.reference} has an unexpected id {info.id!r}")
    image = ImageRef(repository=_repository(approval.reference, info), digest=info.id)
    # Listed by its id, not the reference: a tag moved meanwhile cannot slip in.
    text = docker.list_tools(info.id, approval.target)
    try:
        # A local import would do, but the kit is not a dependency of the CLI:
        # the listing is plain JSON, ``{"server": ..., "tools": [ToolSpec, ...]}``.
        body = json.loads(text)
        tools = [ToolSpec.model_validate(t) for t in body["tools"]]
    except (ValueError, KeyError, TypeError, ValidationError) as exc:
        raise ApprovalError(f"unreadable listing from {image}: {exc}") from exc
    by_name = {t.name: t for t in tools}
    if len(by_name) != len(tools):
        raise ApprovalError(f"{image} lists a tool twice")
    return PinnedTarget.pin(
        by_name, source=TargetSource.IMAGE, trust=Trust.FIRST_PARTY, approved_at=now, image=image
    )


def _live_targets(
    listing: Iterable[ToolSpec], first_party: frozenset[str], now: datetime
) -> dict[str, PinnedTarget]:
    grouped: dict[str, dict[str, ToolSpec]] = {}
    for spec in listing:
        name = QualifiedTool.parse(spec.name)
        tools = grouped.setdefault(name.target, {})
        if name.tool in tools:
            raise ApprovalError(f"the gateway lists {name} twice")
        tools[name.tool] = spec
    return {
        target: PinnedTarget.pin(
            tools,
            source=TargetSource.LIVE,
            trust=Trust.FIRST_PARTY if target in first_party else Trust.THIRD_PARTY,
            approved_at=now,
        )
        for target, tools in grouped.items()
    }


def _changes(old: PinnedCatalog, new: PinnedCatalog) -> list[str]:
    """One line per change from ``old`` to ``new``, for the person approving."""
    lines: list[str] = []
    for target in sorted(set(old.targets) | set(new.targets)):
        before, after = old.targets.get(target), new.targets.get(target)
        if after is None:
            lines.append(f"  removed target {target}")
            continue
        if before is None:
            lines.append(f"  new target {target} ({after.source}, {after.trust})")
        elif before.image != after.image:
            lines.append(f"  {target}: image {before.image} -> {after.image}")
        if before is not None and before.trust is not after.trust:
            lines.append(f"  {target}: {before.trust} -> {after.trust}")
        specs = {
            t.name: ToolSpec(
                name=f"{target}/{t.name}",
                description=t.description,
                input_schema=t.input_schema,
                output_schema=t.output_schema,
            )
            for t in after.tools
        }
        drift: tuple[ToolDrift, ...] = (
            PinnedCatalog(targets={target: before}).drift(specs.values())
            if before is not None
            else ()
        )
        lines += [f"  {d.tool}: {d.kind}" for d in drift]
        if before is None:
            lines += [f"  {target}/{t.name}: added" for t in after.tools]
    return lines


def _read(path: Path) -> PinnedCatalog:
    if not path.exists():
        return PinnedCatalog()
    try:
        return PinnedCatalog.model_validate_json(path.read_bytes())
    except (OSError, ValidationError) as exc:
        raise ApprovalError(f"cannot read the catalog {path}: {exc}") from exc


def _write(path: Path, catalog: PinnedCatalog) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        # mkstemp makes the file 0600. The catalog holds no secret (digests,
        # descriptions and schema hashes), and the engine and guard-service
        # read it through a bind mount as their own users, so it must be
        # readable by others. Only its writer may change it.
        os.fchmod(fd, 0o644)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(catalog.model_dump_json(indent=2) + "\n")
        os.replace(name, path)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise


async def approve(
    path: Path,
    *,
    images: Sequence[ImageApproval] = (),
    live: Callable[[], Awaitable[Sequence[ToolSpec]]] | None = None,
    first_party: Iterable[str] = (),
    check: bool = False,
    docker: DockerCli | None = None,
    clock: Callable[[], datetime] = utc_now,
    stdout: TextIO,
) -> bool:
    """Approve ``images`` and, with ``live``, every live target; True if the catalog changed."""
    if not images and live is None:
        raise ApprovalError("nothing to approve: pass --image TARGET=REF or --live")
    targets = [i.target for i in images]
    if len(set(targets)) != len(targets):
        raise ApprovalError(f"--image names a target twice: {targets}")
    docker = docker or SubprocessDocker()
    now = clock()
    old = _read(path)
    updates: dict[str, PinnedTarget] = {i.target: _approve_image(docker, i, now) for i in images}
    new = old.updated(updates)
    if live is not None:
        found = _live_targets(await live(), frozenset(first_party), now)
        clash = sorted(set(found) & {n for n, t in new.targets.items() if t.image is not None})
        if clash:
            raise ApprovalError(
                f"the gateway lists launched targets on its shared endpoint: {clash}"
            )
        stale = [n for n, t in new.targets.items() if t.source is TargetSource.LIVE]
        new = new.without(stale).updated(found)
    changes = _changes(old, new)
    if not changes:
        print(f"{path}: no change", file=stdout)
        return False
    print(f"{path}: {'would change' if check else 'approved'}", file=stdout)
    for line in changes:
        print(line, file=stdout)
    if not check:
        _write(path, new)
    return True
