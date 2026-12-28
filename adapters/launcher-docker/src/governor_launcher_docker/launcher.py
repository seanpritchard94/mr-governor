"""``DockerLauncher``: the ``ToolServerLauncher`` port on the Docker Engine API (plan 1.9).

``launch`` does five things, and undoes what it did if any of them fails:

1. **Isolate**: make the launch's own bridge network, named as its container,
   and attach the gateway to it (plan 2.5). Only the gateway and the tool
   server join it, so nothing else can reach the tool server, and the tool
   server can reach nothing but the gateway, which serves no listener on it.
2. **Start** the run's container from the image pinned by digest. The image
   must already be on the daemon (the compose build made it); the launcher
   never pulls and never starts a tag. The container gets the run's launch
   options as ``MRG_LAUNCH_OPTIONS`` (JSON), its run id, and the run store's
   mounts: every run's ``results/`` and ``checkpoints/`` read-only, its own
   run's directories read-write on top, and never ``runs/``, so concurrent
   runs never write each other's files.
3. **Wait** for the image's health check, through the Docker Engine API. An
   image without one is refused: there would be no readiness signal.
4. **Register** the container with the gateway under the run's id
   (:class:`~governor_launcher_docker.gateway.GatewayRegistrar`), and wait
   until the run's endpoint serves the run's own probe token and refuses
   another run's (the request's ``probe``, plan 2.3).
5. ``remove`` deregisters the target, stops and removes the container, then
   detaches the gateway and removes the network.

The image digest is the one the pinned tool catalog approved (plan 6.6),
which the engine reads at the run's start and puts in the request; the
compose stack approves the image it has just built (``mrg catalog approve
--image``), and nothing else.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import secrets
from collections.abc import Awaitable, Callable
from pathlib import Path

from governor_core.ports.launcher import ImageRef, LaunchedTarget, LaunchError, LaunchRequest
from governor_core.types.json import JsonObject, JsonValue
from governor_launcher_docker.docker_api import DockerEngine, DockerError, ImageInfo
from governor_launcher_docker.gateway import GatewayError, GatewayRegistrar
from governor_launcher_docker.options import DockerLauncherOptions, MountKind, MountSpec

__all__ = [
    "ENV_LAUNCH_OPTIONS",
    "ENV_RUN_ID",
    "ENV_RUN_STORE_ROOT",
    "ENV_TARGET",
    "LABEL_LAUNCH",
    "LABEL_RUN_ID",
    "LABEL_TARGET",
    "DockerLauncher",
    "container_name",
    "network_alias",
]

_log = logging.getLogger(__name__)

type Clock = Callable[[], float]
type Sleep = Callable[[float], Awaitable[None]]

ENV_RUN_ID = "MRG_RUN_ID"
ENV_TARGET = "MRG_TARGET"
ENV_LAUNCH_OPTIONS = "MRG_LAUNCH_OPTIONS"
"""The run's launch options as one JSON object (for ds-tools: the dataset
location, ``train_file``, ``ignore_files``, the job timeout)."""
ENV_RUN_STORE_ROOT = "MRG_RUN_STORE_ROOT"
"""Where the run store's trees are mounted in the container."""
RESERVED_ENV = frozenset({ENV_RUN_ID, ENV_TARGET, ENV_LAUNCH_OPTIONS, ENV_RUN_STORE_ROOT})

LABEL_RUN_ID = "dev.mr-governor.run-id"
LABEL_TARGET = "dev.mr-governor.target"
LABEL_LAUNCH = "dev.mr-governor.launch"
"""A nonce per launch, so a failed create removes only the container it made."""

_SHARED_TREES = ("results", "checkpoints")
"""The run store's tool trees (``runs/`` is the engine's alone and never mounted)."""


def container_name(target: str, run_id: str) -> str:
    return f"mrg-{target}-{run_id}"


_DNS_LABEL_MAX = 63
_ALIAS_DIGEST_CHARS = 16
"""64 bits of SHA-256: collisions between live runs are not a practical concern."""
_NOT_IN_A_LABEL = re.compile(r"[^a-z0-9]+")


def network_alias(target: str, run_id: str) -> str:
    """The container's DNS name on the launcher's network: one valid DNS label.

    A run id may be 128 characters and hold ``.``, ``_`` and capitals, none of
    which a single DNS label can carry as they are (a label holds 63 characters,
    a ``.`` starts a new label, and DNS ignores case). So the alias is a
    readable prefix (``<target>-<run_id>``, lowercased, with every other
    character run turned into ``-``, cut to fit) and a fixed-length hash of the
    exact target and run id, which keeps it unique per run and target: ``Run-A``
    and ``run-a``, or ``a.b`` and ``a-b``, get different aliases. The gateway
    verifies the server's certificate against one fixed name (decision record
    0009), so the alias never has to appear in a certificate.
    """
    digest = hashlib.sha256(f"{target}\n{run_id}".encode()).hexdigest()[:_ALIAS_DIGEST_CHARS]
    room = _DNS_LABEL_MAX - len(digest) - 1
    readable = _NOT_IN_A_LABEL.sub("-", f"{target}-{run_id}".lower()).strip("-")
    readable = readable[:room].rstrip("-") or "mrg"
    return f"{readable}-{digest}"


class DockerLauncher:
    """Starts each run's tool server as its own container."""

    def __init__(
        self,
        options: DockerLauncherOptions,
        *,
        docker: DockerEngine,
        gateway: GatewayRegistrar,
        clock: Clock,
        sleep: Sleep,
    ) -> None:
        reserved = RESERVED_ENV & set(options.env)
        if reserved:
            raise ValueError(f"env may not set the launcher's own variables {sorted(reserved)}")
        self._options = options
        self._docker = docker
        self._gateway = gateway
        self._clock = clock
        self._sleep = sleep

    async def aclose(self) -> None:
        await self._docker.aclose()
        await self._gateway.aclose()

    # ----- launch -------------------------------------------------------------------

    async def launch(self, request: LaunchRequest) -> LaunchedTarget:
        name = container_name(request.target, request.run_id)
        image = await self._approved_image_or_fail(request.image)
        self._make_run_dirs(request.run_id)
        nonce = secrets.token_hex(8)
        labels = _labels(request, nonce)
        await self._isolate(name, labels)
        spec = self._container_spec(request, image, labels)
        try:
            await self._docker.create_container(name, spec)
        except BaseException as exc:
            # The reply was lost, or the launch cancelled mid-create: the daemon may
            # have made the container. Remove it only if this launch made it (a 409
            # means the name belongs to another launch), and the network, which is
            # this launch's.
            await self._undo_create(name, nonce)
            if isinstance(exc, DockerError):
                raise LaunchError(f"could not create {name}: {exc}") from exc
            raise
        try:
            await self._docker.start_container(name)
            await self._wait_until_healthy(name)
            upstream = self._upstream(request.target, request.run_id)
            endpoint = await self._gateway.register(
                request.run_id,
                request.target,
                upstream,
                request.probe,
                shared=request.shared_targets,
            )
        except BaseException as exc:
            # Failed or cancelled while starting: never leave a container behind.
            await self._undo(request.run_id, request.target, name)
            if isinstance(exc, (DockerError, GatewayError)):
                raise LaunchError(f"could not launch {name}: {exc}") from exc
            raise
        return LaunchedTarget(
            run_id=request.run_id, target=request.target, endpoint=endpoint, handle=name
        )

    async def _isolate(self, network: str, labels: dict[str, str]) -> None:
        """Make the launch's network and attach the gateway, or undo both and fail."""
        try:
            try:
                await self._docker.create_network(
                    network, internal=self._options.network.internal, labels=labels
                )
            except DockerError as exc:
                if exc.status != 409 or not await self._reclaim_stale_network(network, labels):
                    raise
                await self._docker.create_network(
                    network, internal=self._options.network.internal, labels=labels
                )
        except BaseException as exc:
            # As for the container: a lost reply may have made it. A 409 means the
            # name belongs to another launch, whose network is never touched.
            await self._undo_network_create(network, labels[LABEL_LAUNCH])
            if isinstance(exc, DockerError):
                raise LaunchError(f"could not create network {network}: {exc}") from exc
            raise
        try:
            await self._docker.connect_network(network, self._options.network.gateway_container)
        except BaseException as exc:
            await self._undo_network(network)
            if isinstance(exc, DockerError):
                raise LaunchError(
                    f"could not attach {self._options.network.gateway_container} "
                    f"to {network}: {exc}"
                ) from exc
            raise

    async def _reclaim_stale_network(self, network: str, labels: dict[str, str]) -> bool:
        """Remove a network an earlier launch of this run and target left behind.

        An engine that stopped mid-launch can leave the network with nothing on
        it but the gateway. It is reclaimed only when it is labelled for the
        same run and target, no container by its name exists, and nothing but
        the gateway is attached; any other network by that name is left alone.
        """
        info = await self._docker.inspect_network(network)
        if info is None:
            return True  # gone since the 409: just create it again
        own = info.labels or {}
        if any(own.get(key) != labels[key] for key in (LABEL_RUN_ID, LABEL_TARGET)):
            return False
        gateway = self._options.network.gateway_container
        if any(e.name != gateway for e in (info.containers or {}).values()):
            return False
        if await self._docker.inspect_container(network) is not None:
            return False
        _log.warning("Reclaiming network %s, left by an earlier launch", network)
        await self._remove_network(network)
        return True

    async def _approved_image_or_fail(self, ref: ImageRef) -> str:
        try:
            return await self._approved_image(ref)
        except DockerError as exc:
            raise LaunchError(f"could not inspect image {ref}: {exc}") from exc

    async def _approved_image(self, ref: ImageRef) -> str:
        """The local image id for ``ref``, which must match its digest and repository."""
        info = await self._docker.inspect_image(str(ref))
        if info is None:
            # A local build has no repo digest: its digest is its image id.
            info = await self._docker.inspect_image(ref.digest)
        if info is None or not _matches(info, ref):
            raise LaunchError(f"image {ref} is not on the Docker daemon (the launcher never pulls)")
        return info.id

    def _make_run_dirs(self, run_id: str) -> None:
        root = Path(self._options.run_store.local_root)
        try:
            for tree in _SHARED_TREES:
                (root / tree / run_id).mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise LaunchError(
                f"could not create run {run_id}'s run-store directories: {exc}"
            ) from exc

    def _container_spec(
        self, request: LaunchRequest, image_id: str, labels: dict[str, str]
    ) -> JsonObject:
        options = self._options
        store = options.run_store
        mounts: list[MountSpec] = [*options.mounts]
        for tree in _SHARED_TREES:
            mounts.append(
                MountSpec(
                    source=store.volume, subpath=tree, target=f"{store.container_root}/{tree}"
                )
            )
            mounts.append(
                MountSpec(
                    source=store.volume,
                    subpath=f"{tree}/{request.run_id}",
                    target=f"{store.container_root}/{tree}/{request.run_id}",
                    read_only=False,
                )
            )
        env = {
            **options.env,
            ENV_RUN_ID: request.run_id,
            ENV_TARGET: request.target,
            ENV_LAUNCH_OPTIONS: json.dumps(request.options, sort_keys=True),
            ENV_RUN_STORE_ROOT: store.container_root,
        }
        alias = network_alias(request.target, request.run_id)
        network = container_name(request.target, request.run_id)
        return {
            "Image": image_id,
            "Env": list[JsonValue](f"{k}={v}" for k, v in sorted(env.items())),
            "Labels": dict[str, JsonValue](labels),
            "HostConfig": {
                "Mounts": list[JsonValue](_mount_body(m) for m in mounts),
                "NetworkMode": network,
                "RestartPolicy": {"Name": "no"},
            },
            "NetworkingConfig": {"EndpointsConfig": {network: {"Aliases": [alias]}}},
        }

    def _upstream(self, target: str, run_id: str) -> str:
        """The gateway reaches the container at the alias its network config gave it."""
        o = self._options
        return f"{o.scheme}://{network_alias(target, run_id)}:{o.port}{o.mcp_path}"

    async def _wait_until_healthy(self, name: str) -> None:
        deadline = self._clock() + self._options.health_timeout_seconds
        while True:
            info = await self._docker.inspect_container(name)
            if info is None:
                raise LaunchError(f"{name} disappeared while starting")
            state = info.state
            if state.status in ("exited", "dead"):
                raise LaunchError(f"{name} stopped while starting (exit code {state.exit_code})")
            if state.health is None:
                raise LaunchError(f"{name}'s image has no HEALTHCHECK, so it cannot report ready")
            if state.health.status == "healthy":
                return
            if state.health.status == "unhealthy":
                raise LaunchError(f"{name} reported unhealthy")
            if self._clock() >= deadline:
                raise LaunchError(
                    f"{name} was not healthy after {self._options.health_timeout_seconds:g}s"
                )
            await self._sleep(self._options.poll_interval_seconds)

    async def _undo_create(self, name: str, nonce: str) -> None:
        """Remove ``name`` if this launch's create made it, then the launch's network."""
        try:
            info = await self._docker.inspect_container(name)
            if info is not None and (info.config.labels or {}).get(LABEL_LAUNCH) == nonce:
                await self._docker.remove_container(
                    name, stop_timeout=self._options.stop_timeout_seconds
                )
        except Exception:
            _log.exception("Could not clean up %s after a failed create", name)
        await self._undo_network(name)

    async def _undo_network_create(self, network: str, nonce: str) -> None:
        """Remove ``network`` if this launch's create made it (never another launch's)."""
        try:
            info = await self._docker.inspect_network(network)
            if info is not None and (info.labels or {}).get(LABEL_LAUNCH) == nonce:
                await self._remove_network(network)
        except Exception:
            _log.exception("Could not clean up network %s after a failed create", network)

    async def _undo_network(self, network: str) -> None:
        try:
            await self._remove_network(network)
        except Exception:
            _log.exception("Could not remove network %s after a failed launch", network)

    async def _undo(self, run_id: str, target: str, name: str) -> None:
        try:
            await self._remove(run_id, target, name)
        except Exception:
            _log.exception("Could not clean up %s after a failed launch", name)

    # ----- remove -------------------------------------------------------------------

    async def remove(self, target: LaunchedTarget) -> None:
        try:
            await self._remove(target.run_id, target.target, target.handle)
        except (DockerError, GatewayError) as exc:
            raise LaunchError(f"could not remove {target.handle}: {exc}") from exc

    async def _remove(self, run_id: str, target: str, name: str) -> None:
        # The gateway first, so no request is routed to a container that is going away;
        # the container and its network go even when the gateway cannot be reached, so
        # neither leaks. The network is the container's name (``_container_spec``).
        try:
            await self._gateway.deregister(run_id, target)
        finally:
            try:
                await self._docker.remove_container(
                    name, stop_timeout=self._options.stop_timeout_seconds
                )
            finally:
                await self._remove_network(name)

    async def _remove_network(self, network: str) -> None:
        """Detach whatever is still attached (the gateway), then remove ``network``.

        Idempotent: a network that is gone is not an error. The Docker daemon
        refuses to remove a network with endpoints, and answers 500 to a
        disconnect of a container that is not attached, so this reads the
        network's endpoints first.
        """
        info = await self._docker.inspect_network(network)
        if info is None:
            return
        for endpoint in (info.containers or {}).values():
            await self._docker.disconnect_network(network, endpoint.name)
        await self._docker.remove_network(network)


def _labels(request: LaunchRequest, nonce: str) -> dict[str, str]:
    """The labels of the launch's container and network."""
    return {LABEL_RUN_ID: request.run_id, LABEL_TARGET: request.target, LABEL_LAUNCH: nonce}


def _matches(info: ImageInfo, ref: ImageRef) -> bool:
    """The image is ``ref``: its id or a repo digest is the digest, under the repository."""
    repository = ref.repository
    digests = info.repo_digests or ()
    if f"{repository}@{ref.digest}" in digests:
        return True
    if info.id != ref.digest:
        return False
    tags = info.repo_tags or ()
    return any(tag.rsplit(":", 1)[0] == repository for tag in tags) or any(
        d.split("@", 1)[0] == repository for d in digests
    )


def _mount_body(mount: MountSpec) -> JsonObject:
    body: JsonObject = {
        "Type": mount.kind.value,
        "Source": mount.source,
        "Target": mount.target,
        "ReadOnly": mount.read_only,
    }
    if mount.kind is MountKind.VOLUME and mount.subpath is not None:
        body["VolumeOptions"] = {"Subpath": mount.subpath}
    return body
