"""In-memory stand-ins for the Docker Engine API and agentgateway, served as ``httpx2``
mock transports, so the adapter's real HTTP code runs in tests with no daemon and no network.

They model only what the launcher relies on: images by id and repo digest,
containers that start, turn healthy (or not) after a number of inspections
and stop; bridge networks that containers join, which refuse removal while
anything is attached; and a gateway whose run endpoints become routable a number of
probes after their target is registered, as a file-watched reload does, and
which, given tokens, binds each to its run as the compiled policy does.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import unquote

import httpx2

from governor_launcher_docker.docker_api import HttpDockerEngine
from governor_launcher_docker.gateway import AgentgatewayRegistrar
from governor_launcher_docker.launcher import DockerLauncher
from governor_launcher_docker.options import DockerLauncherOptions

__all__ = [
    "GATEWAY_CONTAINER",
    "FakeAgentgateway",
    "FakeContainer",
    "FakeDocker",
    "FakeNetwork",
    "FakeTime",
    "build_launcher",
]

GATEWAY_CONTAINER = "mrg-agentgateway"
"""The gateway's container name in :func:`build_launcher`'s options."""


@dataclass
class FakeContainer:
    id: str
    name: str
    spec: dict[str, Any]  # Any: Docker's create body is free-form JSON, kept as sent
    status: str = "created"
    health: str | None = "starting"
    inspections: int = 0
    stopped: bool = False


@dataclass
class FakeNetwork:
    id: str
    name: str
    internal: bool
    labels: dict[str, str]
    attached: dict[str, str] = field(default_factory=dict)
    """Attached containers: id to name (the gateway's name is its id here)."""


@dataclass
class FakeDocker:
    """The daemon: ``images`` maps a reference (id or ``repo@digest``) to its inspect body."""

    # Any: a Docker image inspect body is free-form JSON
    images: dict[str, dict[str, Any]] = field(default_factory=dict)
    containers: dict[str, FakeContainer] = field(default_factory=dict)
    healthy_after: int = 2
    """Inspections a started container reports ``starting`` before ``healthy``."""
    outcome: str = "healthy"
    """What it turns into: ``healthy``, ``unhealthy``, ``exited``, or ``none`` (no HEALTHCHECK)."""
    lose_create_reply: bool = False
    """Create the container, then answer 500, as when the reply is lost."""
    cancel_create: bool = False
    """Create the container, then cancel the caller, as when a run is cancelled mid-create."""
    networks: dict[str, FakeNetwork] = field(default_factory=dict)
    """Networks by name."""
    lose_network_reply: bool = False
    """Create the network, then answer 500, as when the reply is lost."""
    refuse_connect: bool = False
    """Answer every network connect with 500."""
    removed: list[str] = field(default_factory=list)
    removed_networks: list[str] = field(default_factory=list)
    requests: list[tuple[str, str]] = field(default_factory=list)

    def add_image(self, repository: str, image_id: str, repo_digest: str | None = None) -> None:
        body = {
            "Id": image_id,
            "RepoTags": [f"{repository}:dev"],
            "RepoDigests": [f"{repository}@{repo_digest}"] if repo_digest else [],
        }
        self.images[image_id] = body
        if repo_digest:
            self.images[f"{repository}@{repo_digest}"] = body

    def transport(self) -> httpx2.MockTransport:
        return httpx2.MockTransport(self._handle)

    def by_name(self, name: str) -> FakeContainer | None:
        return next((c for c in self.containers.values() if c.name == name), None)

    def _find(self, key: str) -> FakeContainer | None:
        return self.containers.get(key) or self.by_name(key)

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        path = request.url.path.split("/", 2)[2]  # drop the /v1.xx prefix
        self.requests.append((request.method, "/" + path))
        parts = path.split("/")
        if request.method == "GET" and parts[0] == "images":
            body = self.images.get(unquote("/".join(parts[1:-1])))
            return httpx2.Response(200, json=body) if body else _missing("no such image")
        if parts[0] == "networks":
            return self._network(request, parts)
        if parts[0] != "containers":
            return _missing("unknown endpoint")
        if parts[1] == "create" and request.method == "POST":
            name = request.url.params["name"]
            if self.by_name(name) is not None:
                if self.cancel_create:
                    raise asyncio.CancelledError  # cancelled before the 409 came back
                return httpx2.Response(409, json={"message": f"name {name} in use"})
            spec = json.loads(request.content)
            if spec["Image"] not in self.images:
                return _missing("no such image")
            if spec["HostConfig"]["NetworkMode"] not in self.networks:
                return _missing("network not found")
            cid = f"c{len(self.containers) + 1:063d}"
            self.containers[cid] = FakeContainer(id=cid, name=name, spec=spec)
            if self.lose_create_reply:
                return httpx2.Response(500, json={"message": "connection reset"})
            if self.cancel_create:
                raise asyncio.CancelledError
            return httpx2.Response(201, json={"Id": cid, "Warnings": []})
        container = self._find(parts[1])
        if container is None:
            return _missing("no such container")
        action = parts[2] if len(parts) > 2 else ""
        if request.method == "POST" and action == "start":
            container.status = "running"
            network = self.networks[container.spec["HostConfig"]["NetworkMode"]]
            network.attached[container.id] = container.name
            return httpx2.Response(204)
        if request.method == "POST" and action == "stop":
            container.stopped = True
            container.status = "exited"
            return httpx2.Response(204)
        if request.method == "DELETE" and action == "":
            del self.containers[container.id]
            for network in self.networks.values():
                network.attached.pop(container.id, None)
            self.removed.append(container.name)
            return httpx2.Response(204)
        if request.method == "GET" and action == "json":
            return httpx2.Response(200, json=self._inspect(container))
        return _missing("unknown endpoint")

    def _network(self, request: httpx2.Request, parts: list[str]) -> httpx2.Response:
        if parts[1] == "create" and request.method == "POST":
            body = json.loads(request.content)
            name = body["Name"]
            if name in self.networks:
                return httpx2.Response(
                    409, json={"message": f"network with name {name} already exists"}
                )
            nid = f"n{len(self.networks) + len(self.removed_networks) + 1:063d}"
            self.networks[name] = FakeNetwork(
                id=nid, name=name, internal=body["Internal"], labels=body["Labels"]
            )
            if self.lose_network_reply:
                return httpx2.Response(500, json={"message": "connection reset"})
            return httpx2.Response(201, json={"Id": nid, "Warning": ""})
        network = self.networks.get(parts[1])
        if network is None:
            return _missing(f"network {parts[1]} not found")
        action = parts[2] if len(parts) > 2 else ""
        if request.method == "GET" and action == "":
            return httpx2.Response(
                200,
                json={
                    "Id": network.id,
                    "Name": network.name,
                    "Internal": network.internal,
                    "Labels": network.labels,
                    "Containers": {cid: {"Name": n} for cid, n in network.attached.items()},
                },
            )
        if request.method == "POST" and action in ("connect", "disconnect"):
            who = json.loads(request.content)["Container"]
            key = next((cid for cid, n in network.attached.items() if who in (cid, n)), None)
            if action == "connect":
                if self.refuse_connect:
                    return httpx2.Response(500, json={"message": "cannot connect"})
                if key is not None:
                    return httpx2.Response(403, json={"message": "endpoint already exists"})
                network.attached[who] = who
                return httpx2.Response(200)
            if key is None:
                return httpx2.Response(500, json={"message": f"{who} is not connected"})
            del network.attached[key]
            return httpx2.Response(200)
        if request.method == "DELETE" and action == "":
            if network.attached:
                return httpx2.Response(403, json={"message": "network has active endpoints"})
            del self.networks[network.name]
            self.removed_networks.append(network.name)
            return httpx2.Response(204)
        return _missing("unknown endpoint")

    # Any: a Docker container inspect body is free-form JSON
    def _inspect(self, container: FakeContainer) -> dict[str, Any]:
        if container.status == "running":
            container.inspections += 1
            if container.inspections > self.healthy_after:
                if self.outcome == "exited":
                    container.status = "exited"
                elif self.outcome == "none":
                    container.health = None
                else:
                    container.health = self.outcome
        state: dict[str, Any] = {  # Any: free-form inspect JSON
            "Status": container.status,
            "ExitCode": 0,
            "Running": True,
        }
        if container.status == "exited":
            state["ExitCode"] = 3
        if container.health is not None and self.outcome != "none":
            state["Health"] = {"Status": container.health, "FailingStreak": 0, "Log": []}
        return {
            "Id": container.id,
            "Name": "/" + container.name,
            "State": state,
            "Config": {"Labels": container.spec.get("Labels") or {}},
        }


@dataclass
class FakeAgentgateway:
    """The admin config API and the MCP listener's per-run endpoints."""

    routable_after: int = 1
    """Probes that answer 404 after a registration, before the reload lands."""
    # Any: an agentgateway resource body is free-form JSON
    targets: dict[str, dict[str, Any]] = field(default_factory=dict)
    """Registered targets by resource id (``<endpoint>:<name>``)."""
    probes: dict[str, int] = field(default_factory=dict)
    refuse_puts: bool = False
    refuse_deletes: bool = False
    """Answer every DELETE with 500, as when the admin API is down."""
    deleted: list[str] = field(default_factory=list)
    tokens: dict[str, str] = field(default_factory=dict)
    """Bearer token to run id. When set, a request needs one of them (401
    otherwise), and a token for another run gets 403 on a run's endpoint."""
    enforce_binding: bool = True
    """``False`` models a gateway that checks tokens but lost its run binding."""
    authorizations: list[str | None] = field(default_factory=list)
    """The bearer token of every MCP request, in order (``None`` for none)."""
    unreachable: set[str] = field(default_factory=set)
    """Target names the gateway cannot reach: a fail-open gateway still
    answers ``initialize`` but lists none of their tools."""

    def admin_transport(self) -> httpx2.MockTransport:
        return httpx2.MockTransport(self._admin)

    def mcp_transport(self) -> httpx2.MockTransport:
        return httpx2.MockTransport(self._mcp)

    def _admin(self, request: httpx2.Request) -> httpx2.Response:
        prefix = "/api/config/resources/mcp.target"
        path = request.url.path
        if request.method == "PUT" and path == prefix:
            if self.refuse_puts:
                return httpx2.Response(400, text="invalid config")
            for resource in json.loads(request.content)["resources"]:
                value = resource["value"]
                self.targets[f"{value['endpoint']}:{value['name']}"] = value
                self.probes[value["endpoint"]] = 0
            return httpx2.Response(200, json={})
        if request.method == "DELETE" and path.startswith(prefix + "/"):
            resource = unquote(path[len(prefix) + 1 :])
            self.deleted.append(resource)
            if self.refuse_deletes:
                return httpx2.Response(500, text="admin API unavailable")
            if self.targets.pop(resource, None) is None:
                return httpx2.Response(404, text="not found")
            return httpx2.Response(200, json={})
        return httpx2.Response(404, text="route not found")

    def _mcp(self, request: httpx2.Request) -> httpx2.Response:
        endpoint = request.url.path
        header = request.headers.get("authorization")
        token = header.removeprefix("Bearer ") if header else None
        self.authorizations.append(token)
        if self.tokens:
            run_id = self.tokens.get(token or "")
            if run_id is None:
                return httpx2.Response(401, text="authentication failed")
            if self.enforce_binding and endpoint != f"/runs/{run_id}/mcp":
                return httpx2.Response(403, text="authorization failed")
        if request.method == "DELETE":
            return httpx2.Response(200)
        if not any(t["endpoint"] == endpoint for t in self.targets.values()):
            return httpx2.Response(404, text="route not found")
        self.probes[endpoint] = self.probes.get(endpoint, 0) + 1
        if self.probes[endpoint] <= self.routable_after:
            return httpx2.Response(404, text="route not found")
        body = json.loads(request.content)
        if body.get("method") == "notifications/initialized":
            return httpx2.Response(202)
        if body.get("method") == "tools/list":
            # What a fail-open gateway lists: every routable target's tool.
            tools = [
                {"name": f"{t['name']}_ping"}
                for t in self.targets.values()
                if t["endpoint"] == endpoint and t["name"] not in self.unreachable
            ]
            return httpx2.Response(
                200, json={"jsonrpc": "2.0", "id": body["id"], "result": {"tools": tools}}
            )
        if body.get("method") != "initialize":
            return httpx2.Response(400)
        return httpx2.Response(
            200,
            json={"jsonrpc": "2.0", "id": body["id"], "result": {"protocolVersion": "2025-06-18"}},
            headers={"mcp-session-id": "probe-session"},
        )


def _missing(message: str) -> httpx2.Response:
    return httpx2.Response(404, json={"message": message})


class FakeTime:
    """A clock that moves only when the code under test sleeps."""

    def __init__(self) -> None:
        self.now = 0.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


def build_launcher(
    docker: FakeDocker,
    fake_gateway: FakeAgentgateway,
    *,
    run_store_root: str,
    time: FakeTime | None = None,
    **overrides: Any,  # Any: raw option values, checked by DockerLauncherOptions
) -> DockerLauncher:
    """A real :class:`DockerLauncher`, its HTTP clients on the fakes' transports."""
    time = time or FakeTime()
    options = DockerLauncherOptions.model_validate(
        {
            "network": {"gateway_container": GATEWAY_CONTAINER},
            "run_store": {"volume": "mrg-runstore", "local_root": run_store_root},
            "gateway": {
                "admin_url": "http://agentgateway:15000",
                "mcp_url": "https://agentgateway:8443",
            },
            "env": {"MRG_MCP_TLS_CERT_FILE": "/certs/tls.crt"},
            "mounts": [{"source": "mrg-datasets", "target": "/data"}],
            **overrides,
        }
    )
    registrar = AgentgatewayRegistrar(
        admin_url=options.gateway.admin_url,
        mcp_url=options.gateway.mcp_url,
        target_policies=options.gateway.target_policies,
        shared_targets=options.gateway.shared_targets,
        ready_timeout=options.gateway.ready_timeout_seconds,
        clock=time,
        sleep=time.sleep,
        admin_transport=fake_gateway.admin_transport(),
        mcp_transport=fake_gateway.mcp_transport(),
    )
    return DockerLauncher(
        options,
        docker=HttpDockerEngine(transport=docker.transport()),
        gateway=registrar,
        clock=time,
        sleep=time.sleep,
    )
