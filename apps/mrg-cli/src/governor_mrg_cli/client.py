"""The engine's run API, as ``mrg`` calls it (``services/engine``, plan 1.4 and 1.7).

The client speaks HTTPS to the engine and verifies it against a CA bundle
(the compose stack's development CA, ``infra/certs/out/ca.crt``) or the
system store. It presents the operator's key as its bearer token on every
call, which every route it uses requires (records 0028 and 0030). It never
retries a request: a submit that is retried could start a second run, and
every other call is cheap to repeat by hand.
"""

from __future__ import annotations

import ssl
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from types import TracebackType
from typing import Self
from urllib.parse import quote

import httpx2
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError

from governor_core.engine import RunResult
from governor_core.memory_import import ImportReport, ImportRequest
from governor_core.policy.pinned import ToolListing
from governor_core.types.json import JsonObject
from governor_core.types.tools import ToolSpec

__all__ = [
    "EngineClient",
    "EngineError",
    "RunStatus",
    "RunView",
    "ServerEvent",
    "StoreFiles",
    "SubmitBody",
    "Tree",
]


class EngineError(Exception):
    """The engine refused a request, answered something unreadable, or could not be reached."""

    def __init__(self, message: str, *, status: int | None = None) -> None:
        self.status = status
        super().__init__(message)


class SubmitBody(BaseModel):
    """``POST /runs``. Mirrors the engine's ``SubmitRequest``, which refuses unknown fields."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str | None = None
    launch_options: JsonObject = Field(default_factory=dict)
    parameters: JsonObject = Field(default_factory=dict)
    models: dict[str, str] = Field(default_factory=dict)
    resume: bool = True
    restart_from: str | None = None


class RunStatus(StrEnum):
    RUNNING = "running"
    AUDITING = "auditing"
    """The engine is writing the run's audit log; the result comes when it is done."""
    FINISHED = "finished"


class RunView(BaseModel):
    """A run as the engine reports it."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    run_id: str
    status: RunStatus
    submitted_at: datetime
    result: RunResult | None = None
    records_error: str | None = None
    """Why a finished run's summary, denials or audit log could not be written."""


class Tree(StrEnum):
    """The run-store trees the engine serves (never checkpoints)."""

    RECORDS = "records"
    ARTIFACTS = "artifacts"


class StoreFiles(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    run_id: str
    tree: Tree
    names: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ServerEvent:
    """One server-sent event: the domain event's ``kind`` and its JSON."""

    event: str
    data: str


def _error_text(response: httpx2.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text[:500]
    error = body.get("error") if isinstance(body, dict) else None
    if isinstance(error, str):
        detail = body.get("detail")
        return error + (f": {detail}" if detail else "")
    return response.text[:500]


class EngineClient:
    """One connection pool to the engine's run API. Use it as an async context manager.

    ``operator_key`` is sent with every request; without it the engine answers
    each call 401."""

    def __init__(
        self,
        base_url: str,
        *,
        operator_key: SecretStr | None = None,
        verify: str | bool = True,
        timeout: float = 30.0,
        transport: httpx2.AsyncBaseTransport | None = None,
    ) -> None:
        context: ssl.SSLContext | bool
        if not isinstance(verify, str):
            context = verify
        else:
            try:
                context = ssl.create_default_context(cafile=verify)
            except (OSError, ssl.SSLError) as exc:
                raise EngineError(f"cannot load the CA file {verify}: {exc}") from exc
        headers = (
            {"authorization": f"Bearer {operator_key.get_secret_value()}"}
            if operator_key is not None
            else None
        )
        self._http = httpx2.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers=headers,
            verify=context,
            timeout=httpx2.Timeout(timeout, read=None),
            transport=transport,
        )

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self._http.aclose()

    async def _send(
        self,
        method: str,
        path: str,
        *,
        json: JsonObject | None = None,
        content: bytes | None = None,
    ) -> httpx2.Response:
        headers = {"content-type": "application/json"} if content is not None else None
        try:
            response = await self._http.request(
                method, path, json=json, content=content, headers=headers
            )
        except httpx2.HTTPError as exc:
            raise EngineError(f"could not reach the engine: {exc}") from exc
        if response.status_code // 100 != 2:
            raise EngineError(
                f"HTTP {response.status_code}: {_error_text(response)}",
                status=response.status_code,
            )
        return response

    @staticmethod
    def _view(response: httpx2.Response) -> RunView:
        try:
            return RunView.model_validate_json(response.content)
        except ValidationError as exc:
            raise EngineError(f"unreadable run view: {exc}") from exc

    async def submit(self, body: SubmitBody) -> RunView:
        response = await self._send(
            "POST", "/runs", json=body.model_dump(mode="json", exclude_none=True)
        )
        return self._view(response)

    async def status(self, run_id: str) -> RunView:
        return self._view(await self._send("GET", f"/runs/{quote(run_id, safe='')}"))

    async def cancel(self, run_id: str) -> RunView:
        return self._view(await self._send("DELETE", f"/runs/{quote(run_id, safe='')}"))

    async def events(self, run_id: str) -> AsyncIterator[ServerEvent]:
        """The run's events from its start, until it finished (``text/event-stream``)."""
        path = f"/runs/{quote(run_id, safe='')}/events"
        try:
            async with self._http.stream("GET", path) as response:
                if response.status_code // 100 != 2:
                    await response.aread()
                    raise EngineError(
                        f"HTTP {response.status_code}: {_error_text(response)}",
                        status=response.status_code,
                    )
                event, data = "message", list[str]()
                async for line in response.aiter_lines():
                    if not line:
                        if data:
                            yield ServerEvent(event=event, data="\n".join(data))
                        event, data = "message", []
                    elif line.startswith(":"):
                        continue  # a keep-alive comment
                    else:
                        name, _, value = line.partition(":")
                        value = value.removeprefix(" ")
                        if name == "event":
                            event = value
                        elif name == "data":
                            data.append(value)
                if data:
                    yield ServerEvent(event=event, data="\n".join(data))
        except httpx2.HTTPError as exc:
            raise EngineError(f"the event stream failed: {exc}") from exc

    async def files(self, run_id: str, tree: Tree) -> StoreFiles:
        response = await self._send("GET", f"/runs/{quote(run_id, safe='')}/files/{tree.value}")
        try:
            return StoreFiles.model_validate_json(response.content)
        except ValidationError as exc:
            raise EngineError(f"unreadable file list: {exc}") from exc

    async def read_file(self, run_id: str, tree: Tree, name: str) -> bytes:
        path = f"/runs/{quote(run_id, safe='')}/files/{tree.value}/{quote(name, safe='/')}"
        return (await self._send("GET", path)).content

    async def import_history(self, request: ImportRequest) -> ImportReport:
        """``POST /memory/imports``: one import, which waits while the engine inspects the data."""
        # Sent as pydantic serializes it, so its size is the one ``mrg`` measured.
        response = await self._send(
            "POST", "/memory/imports", content=request.model_dump_json().encode()
        )
        try:
            return ImportReport.model_validate_json(response.content)
        except ValidationError as exc:
            raise EngineError(f"unreadable import report: {exc}") from exc

    async def shared_tools(self) -> tuple[ToolSpec, ...]:
        """Every tool the gateway's shared endpoint lists, for catalog approval (plan 6.6)."""
        response = await self._send("GET", "/catalog/tools")
        try:
            return ToolListing.model_validate_json(response.content).tools
        except ValidationError as exc:
            raise EngineError(f"unreadable tool listing: {exc}") from exc
