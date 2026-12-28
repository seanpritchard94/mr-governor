"""The slice of the Docker Engine API the launcher uses, behind a small protocol.

:class:`HttpDockerEngine` speaks the Engine API over the daemon's Unix
socket. Responses are parsed into the models below (``extra="ignore"``, so
a new daemon field never breaks a launch), and every HTTP or transport error
becomes a :class:`DockerError`, so nothing from ``httpx2`` leaves this module.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import httpx2
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from governor_core.types.json import JsonObject, JsonValue

__all__ = [
    "ContainerInfo",
    "ContainerState",
    "DockerEngine",
    "DockerError",
    "HealthState",
    "HttpDockerEngine",
    "ImageInfo",
    "NetworkEndpoint",
    "NetworkInfo",
]


class DockerError(Exception):
    """The Docker daemon refused a request or could not be reached."""

    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class _Vendor(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True, populate_by_name=True)


class ImageInfo(_Vendor):
    id: str = Field(alias="Id")
    repo_tags: tuple[str, ...] | None = Field(default=None, alias="RepoTags")
    repo_digests: tuple[str, ...] | None = Field(default=None, alias="RepoDigests")


class HealthState(_Vendor):
    status: str = Field(alias="Status")
    """``starting``, ``healthy`` or ``unhealthy``."""


class ContainerState(_Vendor):
    status: str = Field(alias="Status")
    """``created``, ``running``, ``exited``, ``dead`` and so on."""
    exit_code: int = Field(default=0, alias="ExitCode")
    health: HealthState | None = Field(default=None, alias="Health")


class ContainerConfig(_Vendor):
    labels: dict[str, str] | None = Field(default=None, alias="Labels")


class ContainerInfo(_Vendor):
    id: str = Field(alias="Id")
    name: str = Field(alias="Name")
    state: ContainerState = Field(alias="State")
    config: ContainerConfig = Field(default_factory=ContainerConfig, alias="Config")


class NetworkEndpoint(_Vendor):
    name: str = Field(alias="Name")
    """The container's name, without the leading slash."""


class NetworkInfo(_Vendor):
    id: str = Field(alias="Id")
    name: str = Field(alias="Name")
    labels: dict[str, str] | None = Field(default=None, alias="Labels")
    containers: dict[str, NetworkEndpoint] | None = Field(default=None, alias="Containers")
    """The containers attached, by container id."""


@runtime_checkable
class DockerEngine(Protocol):
    async def inspect_image(self, reference: str) -> ImageInfo | None:
        """The image, or ``None`` if the daemon does not have it. Never pulls."""
        ...

    async def create_container(self, name: str, spec: JsonObject) -> str:
        """Create (not start) a container from an Engine API create body; its id."""
        ...

    async def start_container(self, container: str) -> None: ...

    async def inspect_container(self, container: str) -> ContainerInfo | None:
        """The container, or ``None`` if there is none by that id or name."""
        ...

    async def remove_container(self, container: str, *, stop_timeout: int) -> None:
        """Stop the container (up to ``stop_timeout`` seconds), then remove it.

        A container that is already gone is not an error.
        """
        ...

    async def create_network(self, name: str, *, internal: bool, labels: dict[str, str]) -> str:
        """Create a bridge network; its id. A name in use is a :class:`DockerError` (409)."""
        ...

    async def inspect_network(self, network: str) -> NetworkInfo | None:
        """The network, or ``None`` if there is none by that id or name."""
        ...

    async def connect_network(self, network: str, container: str) -> None:
        """Attach a running container to the network."""
        ...

    async def disconnect_network(self, network: str, container: str) -> None:
        """Detach a container from the network (forced, so a stopped container goes too)."""
        ...

    async def remove_network(self, network: str) -> None:
        """Remove the network. A network that is already gone is not an error."""
        ...

    async def aclose(self) -> None: ...


class HttpDockerEngine:
    """The Engine API over a Unix socket, or over any ``httpx2`` transport in tests."""

    def __init__(
        self,
        *,
        socket_path: str = "/var/run/docker.sock",
        api_version: str = "v1.45",
        transport: httpx2.AsyncBaseTransport | None = None,
        timeout: float = 30.0,
    ) -> None:
        self._client = httpx2.AsyncClient(
            base_url=f"http://docker/{api_version}",
            transport=transport or httpx2.AsyncHTTPTransport(uds=socket_path),
            timeout=timeout,
            trust_env=False,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _request(
        self,
        method: str,
        path: str,
        *,
        ok: tuple[int, ...],
        params: dict[str, str] | None = None,
        json: JsonObject | None = None,
    ) -> httpx2.Response:
        try:
            response = await self._client.request(method, path, params=params, json=json)
        except httpx2.HTTPError as exc:
            raise DockerError(f"Docker {method} {path}: {exc}") from exc
        if response.status_code not in ok:
            raise DockerError(
                f"Docker {method} {path}: HTTP {response.status_code} {_message(response)}",
                status=response.status_code,
            )
        return response

    async def inspect_image(self, reference: str) -> ImageInfo | None:
        response = await self._request("GET", f"/images/{reference}/json", ok=(200, 404))
        if response.status_code == 404:
            return None
        return _parse(ImageInfo, response)

    async def create_container(self, name: str, spec: JsonObject) -> str:
        response = await self._request(
            "POST", "/containers/create", ok=(201,), params={"name": name}, json=spec
        )
        return _parse(_Created, response).id

    async def start_container(self, container: str) -> None:
        await self._request("POST", f"/containers/{container}/start", ok=(204, 304))

    async def inspect_container(self, container: str) -> ContainerInfo | None:
        response = await self._request("GET", f"/containers/{container}/json", ok=(200, 404))
        if response.status_code == 404:
            return None
        return _parse(ContainerInfo, response)

    async def remove_container(self, container: str, *, stop_timeout: int) -> None:
        await self._request(
            "POST",
            f"/containers/{container}/stop",
            ok=(204, 304, 404),
            params={"t": str(stop_timeout)},
        )
        await self._request(
            "DELETE",
            f"/containers/{container}",
            ok=(204, 404, 409),
            params={"force": "true", "v": "true"},
        )


    async def create_network(self, name: str, *, internal: bool, labels: dict[str, str]) -> str:
        body: JsonObject = {
            "Name": name,
            "Driver": "bridge",
            "Internal": internal,
            "Labels": dict[str, JsonValue](labels),
        }
        response = await self._request("POST", "/networks/create", ok=(201,), json=body)
        return _parse(_Created, response).id

    async def inspect_network(self, network: str) -> NetworkInfo | None:
        response = await self._request("GET", f"/networks/{network}", ok=(200, 404))
        if response.status_code == 404:
            return None
        return _parse(NetworkInfo, response)

    async def connect_network(self, network: str, container: str) -> None:
        await self._request(
            "POST", f"/networks/{network}/connect", ok=(200,), json={"Container": container}
        )

    async def disconnect_network(self, network: str, container: str) -> None:
        await self._request(
            "POST",
            f"/networks/{network}/disconnect",
            ok=(200,),
            json={"Container": container, "Force": True},
        )

    async def remove_network(self, network: str) -> None:
        await self._request("DELETE", f"/networks/{network}", ok=(204, 404))


class _Created(_Vendor):
    id: str = Field(alias="Id")


def _message(response: httpx2.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text[:300]
    if isinstance(body, dict) and isinstance(body.get("message"), str):
        return str(body["message"])
    return response.text[:300]


def _parse[M: BaseModel](model: type[M], response: httpx2.Response) -> M:
    try:
        return model.model_validate_json(response.content)
    except ValidationError as exc:
        raise DockerError(f"unexpected Docker response for {model.__name__}: {exc}") from exc
