"""The engine's run API (plan 1.4): submit, status, cancel and an event stream.

Every route is an operator route, which answers only the operator's key as
its bearer token (``401`` otherwise, and for every caller when no key is
configured), except the four that other containers need and that check their
own credential or serve nothing secret: ``/healthz``, the JWKS, token refresh
(the phase token) and ``/v1/logs`` (the access-log key). The worker reaches
this API and holds no operator key, so one run's worker cannot submit,
cancel, watch or read another run (record 0030). :data:`PUBLIC_ROUTES` names
the four; a route added without being listed there is an operator route.

- ``GET /healthz``: liveness for the container's health check.
- ``POST /runs``: submit a run (:class:`~governor_engine.runs.SubmitRequest`).
  ``201`` with the run's view; ``409`` while another run is active;
  ``422`` for an invalid body; ``503`` when no domain is configured.
- ``GET /runs/{run_id}``: the run's status (``running``, ``auditing`` while
  its audit log is written, then ``finished``), and its result once finished,
  with ``records_error`` when a record could not be written (record 0031).
- ``DELETE /runs/{run_id}``: cancel; ``202`` with the run's view.
- ``GET /runs/{run_id}/events``: server-sent events, one per domain event
  (``event`` is its ``kind``), from the start of the run until it finished:
  ``run_finished`` comes only once the run's records are written.
- ``GET /runs/{run_id}/files/{tree}``: the names in the run's ``records``
  (audit log, phase records, summary) or ``artifacts`` (submission files,
  out-of-fold predictions) tree, read from the run store, so ``mrg-cli`` can
  fetch a run's results (plan 1.7). ``GET /runs/{run_id}/files/{tree}/{name}``
  returns one entry's bytes. Checkpoints are never served, nor the records
  the output guard withheld (``withheld/``, plan 6.5), nor a running run's
  artifacts, nor artifacts the output guard has not cleared
  (``409``: the output guard screens them as the run ends).
  ``400`` for a bad run id, tree or name; ``404`` for a missing entry.
- ``POST /memory/imports``: import another system's finished runs as
  memories (plan 4.6, :class:`~governor_core.memory_import.ImportRequest`).
  ``200`` with the :class:`~governor_core.memory_import.ImportReport` (a
  halted inspection is a ``200`` too: the report says why nothing was
  stored); ``409`` while a run is active; ``422`` for an invalid body or a
  request the domain cannot import; ``503`` when the engine cannot import
  (no domain, no memory outbox, or a domain whose memory policy reads no
  history); ``413`` for a body over ``MAX_IMPORT_BYTES``; ``502`` when the
  inspection or the outbox failed, with the reason.
- ``GET /.well-known/jwks.json``: the public keys the gateway verifies
  tokens against (architecture 7.1), with a short ``max-age`` so a new key
  reaches every gateway before it signs (``JWKS_MAX_AGE_SECONDS``).
- ``POST /tokens/refresh``: renew a phase token, presented as the bearer
  token (plan 2.1). ``200`` with ``{"token", "expires_at"}``; ``401`` for a
  missing, unknown or expired token; ``403`` with a ``reason`` when the
  visit has ended, its deadline has passed or its budget is spent.
- ``GET /catalog/tools``: every tool the gateway's shared endpoint lists,
  with qualified names (:class:`~governor_core.policy.pinned.ToolListing`),
  listed with a catalog token, for ``mrg catalog approve`` to pin the
  targets the engine does not launch (plan 6.6). The listing is one
  guard-service's G7 does not compare (the engine's own token), which is why
  it was the first operator route (record 0028). ``502`` when the gateway
  cannot list; ``503`` without a domain or a shared gateway endpoint.
- ``POST /v1/logs``: the gateway's access log, as an OTLP/HTTP protobuf
  logs export (plan 2.3), served only with an :class:`AccessLogReceiver`.
  The export must carry the receiver's key as its bearer token (``401``
  otherwise), be ``application/x-protobuf`` (``415``) and fit in
  ``MAX_EXPORT_BYTES`` (``413``); ``400`` when it does not decode; ``200``
  with an empty export response once its calls are recorded.

Served over HTTPS when the settings name a certificate (architecture 9).
"""

from __future__ import annotations

import hmac
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass

from pydantic import SecretStr, TypeAdapter, ValidationError
from sse_starlette import EventSourceResponse, ServerSentEvent
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse, Response
from starlette.routing import Route

from governor_core.engine.backfill import ImportRefusedError
from governor_core.engine.tokens import (
    RefreshRefusal,
    TokenRefreshError,
    TokenRefreshResponse,
    VisitTokens,
)
from governor_core.errors import ConfigurationError
from governor_core.memory_import import MAX_IMPORT_BYTES, ImportRequest
from governor_core.policy.pinned import ToolListing
from governor_core.ports.credentials import JWKS_MAX_AGE_SECONDS, CredentialIssuer
from governor_core.ports.run_store import EntryNotFoundError, RunStoreError, StoreTree
from governor_core.types.ids import RunId
from governor_core.types.tools import ToolSpec
from governor_engine.runs import (
    SHARED_TREES,
    ArtifactsNotClearedError,
    ImportUnavailableError,
    RunBusyError,
    RunManager,
    SubmitRequest,
    UnknownRunError,
)

__all__ = ["MAX_EXPORT_BYTES", "PUBLIC_ROUTES", "AccessLogReceiver", "build_app"]

MAX_EXPORT_BYTES = 8 * 1024 * 1024
"""The largest access-log export the engine takes (the gateway batches its records)."""
_PROTOBUF = "application/x-protobuf"

PUBLIC_ROUTES = frozenset(
    {
        ("GET", "/healthz"),
        ("GET", "/.well-known/jwks.json"),
        ("POST", "/tokens/refresh"),
        ("POST", "/v1/logs"),
    }
)
"""The routes that do not need the operator key: health, public keys, and two
that check their own credential (a phase token, the access-log key). Every
other route the engine serves is an operator route."""


@dataclass(frozen=True, slots=True)
class AccessLogReceiver:
    """Where ``POST /v1/logs`` sends the gateway's exports, and the key they must carry.

    ``ingest`` records one export's calls and returns how many it recorded;
    it raises ``ValueError`` for a body that is not an export.
    """

    key: SecretStr
    ingest: Callable[[bytes], int]


_log = logging.getLogger(__name__)

_RUN_ID: TypeAdapter[str] = TypeAdapter(RunId)
_UNAUTHENTICATED = frozenset({RefreshRefusal.UNKNOWN_TOKEN, RefreshRefusal.EXPIRED})
_BEARER = "bearer "
type _Handler = Callable[[Request], Awaitable[Response]]


def _json(model_json: str, status: int = 200) -> Response:
    return Response(model_json, status_code=status, media_type="application/json")


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


def build_app(
    manager: RunManager | None,
    *,
    unavailable: str = "",
    on_startup: Callable[[], Awaitable[None]] | None = None,
    on_shutdown: Callable[[], Awaitable[None]] | None = None,
    issuer: CredentialIssuer | None = None,
    tokens: VisitTokens | None = None,
    access_log: AccessLogReceiver | None = None,
    shared_tools: Callable[[], Awaitable[tuple[ToolSpec, ...]]] | None = None,
    operator_key: SecretStr | None = None,
) -> Starlette:
    """The API over ``manager``; ``None`` serves only health and answers 503 elsewhere.

    ``on_startup`` runs as the app starts (the composition root starts the
    memory outbox's publisher there), ``on_shutdown`` as it stops.
    ``issuer`` serves the JWKS, ``tokens`` the refresh endpoint and
    ``shared_tools`` the catalog listing; each answers 503 without one.
    Every route outside :data:`PUBLIC_ROUTES` needs ``operator_key`` as the
    caller's bearer token, checked before anything else, and refuses every
    caller without one (fails closed). ``access_log`` serves ``POST /v1/logs``,
    which is not routed without one.
    """

    async def healthz(request: Request) -> Response:
        return PlainTextResponse("ok\n")

    def _manager() -> RunManager:
        if manager is None:
            raise _Unavailable
        return manager

    async def submit(request: Request) -> Response:
        try:
            runs = _manager()
        except _Unavailable:
            return _error(503, unavailable or "the engine has no domain configured")
        try:
            body = SubmitRequest.model_validate_json(await request.body() or b"{}")
        except ValidationError as exc:
            return JSONResponse(
                {
                    "error": "invalid run request",
                    "detail": exc.errors(include_url=False, include_context=False),
                },
                status_code=422,
            )
        try:
            view = await runs.submit(body)
        except (RunBusyError, ArtifactsNotClearedError) as exc:
            return _error(409, str(exc))
        return _json(view.model_dump_json(), 201)

    async def import_history(request: Request) -> Response:
        try:
            runs = _manager()
        except _Unavailable:
            return _error(503, unavailable or "the engine has no domain configured")
        try:
            raw = await _capped_body(request, MAX_IMPORT_BYTES)
        except _TooLarge:
            return _error(413, f"an import request may hold at most {MAX_IMPORT_BYTES} bytes")
        try:
            body = ImportRequest.model_validate_json(raw or b"{}")
        except ValidationError as exc:
            return JSONResponse(
                {
                    "error": "invalid import request",
                    "detail": exc.errors(include_url=False, include_context=False),
                },
                status_code=422,
            )
        try:
            report = await runs.import_history(body)
        except ImportUnavailableError as exc:
            return _error(503, str(exc))
        except RunBusyError as exc:
            return _error(409, str(exc))
        except ImportRefusedError as exc:
            return _error(422, str(exc))
        except Exception as exc:
            # The inspection could not start or finish (a launch failed, a tool was
            # denied, the gateway was unreachable), or the outbox failed. Whatever was
            # already in the outbox stays there; an import repeated stores it once.
            _log.exception("A memory import failed")
            return _error(502, f"the import failed: {type(exc).__name__}: {exc}"[:1000])
        return _json(report.model_dump_json())

    async def status(request: Request) -> Response:
        try:
            view = _manager().view(request.path_params["run_id"])
        except _Unavailable:
            return _error(503, unavailable or "the engine has no domain configured")
        except UnknownRunError:
            return _error(404, "no such run")
        return _json(view.model_dump_json())

    async def cancel(request: Request) -> Response:
        try:
            view = _manager().cancel(request.path_params["run_id"])
        except _Unavailable:
            return _error(503, unavailable or "the engine has no domain configured")
        except UnknownRunError:
            return _error(404, "no such run")
        return _json(view.model_dump_json(), 202)

    async def events(request: Request) -> Response:
        run_id = request.path_params["run_id"]
        try:
            runs = _manager()
            runs.view(run_id)
        except _Unavailable:
            return _error(503, unavailable or "the engine has no domain configured")
        except UnknownRunError:
            return _error(404, "no such run")

        async def stream() -> AsyncIterator[ServerSentEvent]:
            async for event in runs.events(run_id):
                kind = getattr(event, "kind", "event")
                yield ServerSentEvent(data=event.model_dump_json(), event=str(kind))

        return EventSourceResponse(stream())

    def _file_args(request: Request) -> tuple[str, StoreTree] | Response:
        try:
            run_id = _RUN_ID.validate_python(request.path_params["run_id"])
            tree = StoreTree(request.path_params["tree"])
        except ValidationError, ValueError:
            return _error(400, "no such run id or tree")
        if tree not in SHARED_TREES:
            return _error(400, f"the {tree.value} tree is not served")
        return run_id, tree

    async def list_files(request: Request) -> Response:
        try:
            runs = _manager()
        except _Unavailable:
            return _error(503, unavailable or "the engine has no domain configured")
        args = _file_args(request)
        if isinstance(args, Response):
            return args
        try:
            names = await runs.files(*args)
        except (RunBusyError, ArtifactsNotClearedError) as exc:
            return _error(409, str(exc))
        except RunStoreError as exc:
            return _error(500, f"the run store could not list the run: {exc}")
        return JSONResponse({"run_id": args[0], "tree": args[1].value, "names": list(names)})

    async def read_file(request: Request) -> Response:
        try:
            runs = _manager()
        except _Unavailable:
            return _error(503, unavailable or "the engine has no domain configured")
        args = _file_args(request)
        if isinstance(args, Response):
            return args
        try:
            data = await runs.read_file(*args, request.path_params["name"])
        except ValidationError:
            return _error(400, "not an entry name")
        except EntryNotFoundError:
            return _error(404, "no such entry")
        except (RunBusyError, ArtifactsNotClearedError) as exc:
            return _error(409, str(exc))
        except RunStoreError as exc:
            return _error(500, f"the run store could not read the entry: {exc}")
        return Response(data, media_type="application/octet-stream")

    async def jwks(request: Request) -> Response:
        if issuer is None:
            return _error(503, "the engine has no token issuer configured")
        return JSONResponse(
            await issuer.jwks(),
            headers={"Cache-Control": f"public, max-age={JWKS_MAX_AGE_SECONDS}"},
        )

    async def refresh(request: Request) -> Response:
        if tokens is None:
            return _error(503, "the engine issues no phase tokens")
        presented = _bearer(request)
        if not presented:
            return _unauthenticated("a bearer token is required")
        try:
            renewed = await tokens.refresh(SecretStr(presented))
        except TokenRefreshError as exc:
            if exc.reason in _UNAUTHENTICATED:
                return _unauthenticated(str(exc))
            body: dict[str, str] = {"error": str(exc), "reason": exc.reason.value}
            if exc.dimension is not None:
                body["dimension"] = exc.dimension.value
            return JSONResponse(body, status_code=403)
        reply = TokenRefreshResponse(token=renewed.token, expires_at=renewed.expires_at)
        return Response(
            reply.to_wire(),
            media_type="application/json",
            headers={"Cache-Control": "no-store"},
        )

    async def catalog_tools(request: Request) -> Response:
        if shared_tools is None:
            return _error(503, "the engine has no domain configured")
        try:
            listed = await shared_tools()
        except ConfigurationError as exc:
            return _error(503, str(exc))
        except Exception as exc:
            # Any failure to list is the gateway's or the network's; approval
            # must not pin a partial listing.
            _log.warning("Could not list the gateway's shared tools: %s", exc)
            return _error(502, f"the gateway could not list its tools: {type(exc).__name__}")
        return _json(ToolListing(tools=listed).model_dump_json())

    async def access_logs(request: Request) -> Response:
        assert access_log is not None  # routed only with one
        # Every refusal is logged: a refused export is gateway record the call
        # log never sees, so it must not pass silently.
        if not _bearer_is(request, access_log.key):
            _log.warning("Refused an access-log export: no valid key")
            return _unauthenticated("the access-log key is required")
        media = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if media != _PROTOBUF:
            _log.warning("Refused an access-log export: content type %r", media)
            return _error(415, f"an OTLP export must be {_PROTOBUF}")
        try:
            body = await _capped_body(request, MAX_EXPORT_BYTES)
        except _TooLarge:
            _log.warning("Refused an access-log export over %d bytes", MAX_EXPORT_BYTES)
            return _error(413, "the export is too large")
        try:
            access_log.ingest(body)
        except ValueError as exc:
            _log.warning("Refused an access-log export that does not decode: %s", exc)
            return _error(400, str(exc))
        # An empty ExportLogsServiceResponse: every record was accepted.
        return Response(b"", media_type=_PROTOBUF)

    def route(method: str, path: str, handler: _Handler) -> Route:
        """``handler`` at ``path``, behind the operator key unless the route is public."""
        if (method, path) in PUBLIC_ROUTES:
            return Route(path, handler, methods=[method])

        async def operator_only(request: Request) -> Response:
            if operator_key is None or not _bearer_is(request, operator_key):
                # Logged: a refusal here is a caller without the key trying an
                # operator route, the worker included.
                _log.warning("Refused %s %s: no valid operator key", method, path)
                return _unauthenticated("the operator key is required")
            return await handler(request)

        return Route(path, operator_only, methods=[method])

    routes = [
        route("GET", "/healthz", healthz),
        route("GET", "/.well-known/jwks.json", jwks),
        route("POST", "/tokens/refresh", refresh),
        route("GET", "/catalog/tools", catalog_tools),
        route("POST", "/runs", submit),
        route("POST", "/memory/imports", import_history),
        route("GET", "/runs/{run_id}", status),
        route("DELETE", "/runs/{run_id}", cancel),
        route("GET", "/runs/{run_id}/events", events),
        route("GET", "/runs/{run_id}/files/{tree}", list_files),
        route("GET", "/runs/{run_id}/files/{tree}/{name:path}", read_file),
    ]
    if access_log is not None:
        routes.append(route("POST", "/v1/logs", access_logs))

    @asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[None]:
        try:
            if on_startup is not None:
                await on_startup()
            yield
        finally:
            if on_shutdown is not None:
                await on_shutdown()

    return Starlette(lifespan=lifespan, routes=routes)


def _bearer(request: Request) -> str:
    """The request's bearer token, or ``""``."""
    header = request.headers.get("authorization", "")
    return header[len(_BEARER) :].strip() if header.lower().startswith(_BEARER) else ""


def _bearer_is(request: Request, key: SecretStr) -> bool:
    """Whether the request's bearer token is ``key`` (compared in constant time)."""
    presented = _bearer(request)
    expected = key.get_secret_value()
    return bool(presented) and hmac.compare_digest(presented.encode(), expected.encode())


def _unauthenticated(message: str) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=401, headers={"WWW-Authenticate": "Bearer"})


class _Unavailable(Exception):
    pass


class _TooLarge(Exception):
    pass


async def _capped_body(request: Request, limit: int) -> bytes:
    """The request's body, refusing (``_TooLarge``) one declared or read beyond ``limit`` bytes."""
    declared = request.headers.get("content-length")
    if declared is not None and declared.isdigit() and int(declared) > limit:
        raise _TooLarge
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > limit:
            raise _TooLarge
    return bytes(body)
