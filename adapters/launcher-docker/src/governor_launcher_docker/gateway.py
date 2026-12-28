"""Registering a run's tool server with agentgateway (decision record 0001).

Each run gets its own MCP endpoint, ``/runs/<run_id>/mcp``, added through
the gateway's admin config API and removed when the run ends. The admin
API's HTTP 200 means only that the configuration file was written; the
gateway reloads it later. So :meth:`AgentgatewayRegistrar.register` polls
``initialize`` on the run's endpoint until it is ready before the launcher
hands the endpoint out, and fails the launch on a timeout.

Ready means two things (record 0001, plan 2.3): the run's own token gets
``initialize`` 200, and then another run's token gets 403. The run binding
is one static rule in the gateway's compiled policy (decision record 0014),
so it holds before any registration and needs no rule per endpoint; the
second probe checks that the gateway serving the endpoint enforces it. A
foreign token that gets 200 fails the launch at once: the endpoint would
serve any run. A 401 for the run's own token (the gateway does not have the
engine's key yet) is not ready, and polling goes on. Without probe tokens
(a gateway with no token checks) the probe sends none and waits for 200.

The own-token probe also lists tools in its session and needs one of the
launched target's (``<target>_...``). The gateway fails open on a target it
cannot reach (``failureMode: failOpen``, plan 4.4, decision record 0029), so
with a shared target on the endpoint ``initialize`` answers 200 even while
the launched target is not yet routable; only its tools in the listing show
it is.

Shared targets (:class:`~governor_launcher_docker.options.SharedTarget`,
decision record 0019) join a run's endpoint in the same admin write as the
run's launched target, so the reload that makes the endpoint routable loads
them too, and they leave it when the run's last launched target is
deregistered. Only those the launch request names join (the targets the
run's domain calls, decision record 0026): a deployment configures every
shared target it runs, and each domain's runs get only their own.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Sequence
from typing import Protocol, runtime_checkable
from urllib.parse import quote

import httpx2
from pydantic import HttpUrl, SecretStr

from governor_core.ports.launcher import ProbeTokens
from governor_core.types.json import JsonObject, JsonValue
from governor_launcher_docker.options import SharedTarget

__all__ = [
    "INITIALIZE",
    "AgentgatewayRegistrar",
    "GatewayError",
    "GatewayRegistrar",
    "run_endpoint_path",
]

type Clock = Callable[[], float]
type Sleep = Callable[[float], Awaitable[None]]

LIST_TOOLS: JsonObject = {"jsonrpc": "2.0", "id": "mrg-launcher-tools", "method": "tools/list"}
INITIALIZED: JsonObject = {"jsonrpc": "2.0", "method": "notifications/initialized"}

INITIALIZE: JsonObject = {
    "jsonrpc": "2.0",
    "id": "mrg-launcher-ready",
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "mrg-launcher", "version": "1"},
    },
}
"""The readiness probe: an MCP ``initialize`` request, which needs no tool."""


class GatewayError(Exception):
    """The gateway refused a registration, or the run never became routable."""


def run_endpoint_path(run_id: str) -> str:
    return f"/runs/{run_id}/mcp"


@runtime_checkable
class GatewayRegistrar(Protocol):
    async def register(
        self,
        run_id: str,
        target: str,
        upstream: str,
        probe: ProbeTokens | None = None,
        *,
        shared: frozenset[str] = frozenset(),
    ) -> HttpUrl:
        """Route ``target`` on the run's endpoint to ``upstream``; the endpoint, once it serves.

        With ``probe``, it serves once the run's own token is accepted and
        another run's is refused. ``shared`` names the shared targets the run
        uses; those configured join too.
        """
        ...

    async def deregister(self, run_id: str, target: str) -> None:
        """Remove ``target`` from the run's endpoint. Removing it twice is not an error."""
        ...

    async def aclose(self) -> None: ...


class AgentgatewayRegistrar:
    """agentgateway v1.8's admin config API (``/api/config/resources``)."""

    def __init__(
        self,
        *,
        admin_url: HttpUrl,
        mcp_url: HttpUrl,
        target_policies: JsonObject | None = None,
        shared_targets: Sequence[SharedTarget] = (),
        ready_timeout: float = 30.0,
        poll_interval: float = 0.2,
        clock: Clock,
        sleep: Sleep,
        verify: str | bool = True,
        admin_socket: str | None = None,
        admin_transport: httpx2.AsyncBaseTransport | None = None,
        mcp_transport: httpx2.AsyncBaseTransport | None = None,
    ) -> None:
        if admin_transport is None and admin_socket is not None:
            admin_transport = httpx2.AsyncHTTPTransport(uds=admin_socket)
        self._admin = httpx2.AsyncClient(
            base_url=str(admin_url).rstrip("/"),
            transport=admin_transport,
            timeout=10.0,
            trust_env=False,
        )
        self._mcp = httpx2.AsyncClient(
            base_url=str(mcp_url).rstrip("/"),
            transport=mcp_transport,
            timeout=10.0,
            verify=verify,
            trust_env=False,
        )
        self._mcp_url = str(mcp_url).rstrip("/")
        self._policies = dict(target_policies or {})
        self._shared = tuple(shared_targets)
        self._members: dict[str, set[str]] = {}
        """Each run's launched targets on this registrar, so shared targets
        leave the endpoint with the last of them. An engine restart forgets
        it; :meth:`deregister` then removes them with the first target it
        removes, which is the same thing while each run launches one."""
        self._ready_timeout = ready_timeout
        self._poll = poll_interval
        self._clock = clock
        self._sleep = sleep

    async def aclose(self) -> None:
        await self._admin.aclose()
        await self._mcp.aclose()

    def endpoint(self, run_id: str) -> HttpUrl:
        return HttpUrl(f"{self._mcp_url}{run_endpoint_path(run_id)}")

    async def register(
        self,
        run_id: str,
        target: str,
        upstream: str,
        probe: ProbeTokens | None = None,
        *,
        shared: frozenset[str] = frozenset(),
    ) -> HttpUrl:
        value: JsonObject = {
            "name": target,
            "mcp": {"host": upstream},
            "endpoint": run_endpoint_path(run_id),
        }
        if self._policies:
            value["policies"] = self._policies
        if any(shared.name == target for shared in self._shared):
            raise GatewayError(
                f"{target} is both a launched target and a shared target; "
                "a run's endpoint routes each name once"
            )
        resources: list[JsonValue] = [{"value": value}]
        resources.extend(
            {"value": self._shared_value(run_id, s)} for s in self._shared if s.name in shared
        )
        try:
            response = await self._admin.put(
                "/api/config/resources/mcp.target", json={"resources": resources}
            )
        except httpx2.HTTPError as exc:
            raise GatewayError(f"registering {target} for run {run_id}: {exc}") from exc
        if response.status_code != 200:
            raise GatewayError(
                f"the gateway refused {target} for run {run_id}: "
                f"HTTP {response.status_code} {response.text[:300]}"
            )
        self._members.setdefault(run_id, set()).add(target)
        await self._wait_until_routable(run_id, target, probe)
        return self.endpoint(run_id)

    @staticmethod
    def _shared_value(run_id: str, shared: SharedTarget) -> JsonObject:
        value: JsonObject = {
            "name": shared.name,
            "mcp": {"host": str(shared.url)},
            "endpoint": run_endpoint_path(run_id),
        }
        if shared.policies:
            value["policies"] = dict(shared.policies)
        return value

    async def _wait_until_routable(
        self, run_id: str, target: str, probe: ProbeTokens | None
    ) -> None:
        deadline = self._clock() + self._ready_timeout
        last = "no answer"
        own = probe.own if probe is not None else None
        while True:
            status, listed = await self._probe(run_id, own, target)
            if status == 200 and not listed:
                last = f"HTTP 200, but no tool of {target} listed"
            elif status == 200:
                if probe is None:
                    return
                foreign, _ = await self._probe(run_id, probe.foreign)
                if foreign == 403:
                    return
                if foreign == 200:
                    raise GatewayError(
                        f"run {run_id}'s endpoint accepted another run's token: "
                        "the gateway does not enforce the run binding"
                    )
                last = f"HTTP 200, and HTTP {foreign} for another run's token"
            else:
                last = f"HTTP {status}" if status is not None else "no answer"
            if self._clock() >= deadline:
                raise GatewayError(
                    f"run {run_id}'s endpoint was not routable after "
                    f"{self._ready_timeout:g}s (last probe: {last})"
                )
            await self._sleep(self._poll)

    async def _probe(
        self, run_id: str, token: SecretStr | None, target: str | None = None
    ) -> tuple[int | None, bool]:
        """``initialize``'s status, and with ``target`` whether its tools are listed."""
        path = run_endpoint_path(run_id)
        headers = {"accept": "application/json, text/event-stream"}
        if token is not None:
            headers["authorization"] = f"Bearer {token.get_secret_value()}"
        try:
            response = await self._mcp.post(path, json=INITIALIZE, headers=headers)
        except httpx2.HTTPError:
            return None, False
        session = response.headers.get("mcp-session-id")
        in_session = {**headers, "mcp-session-id": session} if session else headers
        listed = False
        if response.status_code == 200 and target is not None:
            listed = await self._lists(path, in_session, target)
        if session:
            try:
                await self._mcp.delete(path, headers=in_session)
            except httpx2.HTTPError:
                pass  # the probe's session expires on its own
        return response.status_code, listed

    async def _lists(self, path: str, headers: dict[str, str], target: str) -> bool:
        """Whether ``tools/list`` in the probe's session names a tool of ``target``."""
        try:
            await self._mcp.post(path, json=INITIALIZED, headers=headers)
            response = await self._mcp.post(path, json=LIST_TOOLS, headers=headers)
        except httpx2.HTTPError:
            return False
        if response.status_code != 200:
            return False
        prefix = f"{target}_"
        return any(name.startswith(prefix) for name in _tool_names(response))

    async def deregister(self, run_id: str, target: str) -> None:
        members = self._members.get(run_id, set())
        members.discard(target)
        last = not members
        if last:
            self._members.pop(run_id, None)
        names = [target, *(s.name for s in self._shared)] if last else [target]
        # Every name is tried even when one delete fails, so a refused delete of
        # the launched target never leaves the run's shared targets routed.
        failures: list[GatewayError] = []
        for name in names:
            try:
                await self._delete(run_id, name)
            except GatewayError as exc:
                failures.append(exc)
        if failures:
            raise failures[0]

    async def _delete(self, run_id: str, target: str) -> None:
        resource = quote(f"{run_endpoint_path(run_id)}:{target}", safe="")
        try:
            response = await self._admin.delete(f"/api/config/resources/mcp.target/{resource}")
        except httpx2.HTTPError as exc:
            raise GatewayError(f"removing {target} for run {run_id}: {exc}") from exc
        if response.status_code not in (200, 204, 404):
            raise GatewayError(
                f"the gateway refused to remove {target} for run {run_id}: "
                f"HTTP {response.status_code} {response.text[:300]}"
            )


def _tool_names(response: httpx2.Response) -> list[str]:
    """The tool names in a ``tools/list`` reply, as JSON or as an SSE stream."""
    text = response.text
    if "text/event-stream" in response.headers.get("content-type", ""):
        data = [line[5:].strip() for line in text.splitlines() if line.startswith("data:")]
        text = data[-1] if data else ""
    try:
        body = json.loads(text)
    except ValueError:
        return []
    result = body.get("result") if isinstance(body, dict) else None
    tools = result.get("tools") if isinstance(result, dict) else None
    if not isinstance(tools, list):
        return []
    return [t["name"] for t in tools if isinstance(t, dict) and isinstance(t.get("name"), str)]
