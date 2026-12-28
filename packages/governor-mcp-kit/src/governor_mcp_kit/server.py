"""``KitServer``: a domain MCP server with native tools, jobs, the ledger and the visit fence.

A domain registers each tool once, with its parameter model and how it runs::

    kit = KitServer("example")

    @kit.tool(params=ScoreParams, description="Score a candidate.")
    async def score(ctx: ToolContext, params: ScoreParams) -> ToolOutput: ...

    @kit.job_tool(params=SearchParams, description="Search, as a job in a thread.")
    async def search(ctx: ToolContext, params: SearchParams) -> ToolOutput: ...

    kit.child_tool(fit, params=FitParams, reads=lambda p: [p.dataset], description="...")

    @kit.engine_tool(params=SeedParams, description="Seed the run's configuration.")
    async def seed(ctx: ToolContext, params: SeedParams) -> ToolOutput: ...

Every tool is a first-class MCP tool (no dispatcher), served by the MCP SDK's
low-level ``Server`` (:attr:`KitServer.server`), which the in-memory
transport serves in tests and :mod:`governor_mcp_kit.http` serves over
HTTPS. Each call:

1. validates its arguments against the tool's parameter model (an error
   result on failure, so the model can correct itself);
2. for a fenced tool, is refused unless a visit is open
   (:mod:`governor_mcp_kit.fence`);
3. checks its :data:`~governor_mcp_kit.sanitizer.LedgerRef` arguments;
4. runs inline, or starts a job and returns its handle, writing through a
   fresh :class:`~governor_mcp_kit.ledger.LedgerHandle` that commits all of
   its writes when the call succeeds.

The kit adds its standard tools to every server, marked in their ``_meta``
(:mod:`governor_mcp_kit.protocol`): ``get_job_status`` (the job-status tool),
``list_jobs``, ``get_ledger_summary``, and the engine-only control-plane
tools the engine calls (``governor_core.engine.profile``): ``open_visit``,
``cancel_jobs``, ``save_checkpoint`` and ``load_checkpoint``. ``cancel_jobs``
closes the fence, cancels the run's
unfinished jobs, drains in-flight calls, and returns once all have stopped.
The container serves one run, so every job belongs to that run.
``save_checkpoint`` pickles the whole ledger into the run's checkpoint tree
between visits and returns its name and sha256, which the engine commits;
``load_checkpoint`` checks that hash before it unpickles anything, and
restores every key but the new run's configuration (``skip_keys``) at once.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import pickle
from collections.abc import Awaitable, Callable, Iterable, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

import mcp_types as types
from mcp.server import Server
from mcp.server.context import ServerRequestContext
from pydantic import BaseModel, Field, NonNegativeInt, ValidationError

from governor_core.engine.checkpoints import checkpoint_name
from governor_core.policy.catalog import CatalogTool, ToolCatalog
from governor_core.policy.names import QualifiedTool
from governor_core.ports.run_store import EntryNotFoundError, StoreTree
from governor_core.types.ids import RunId
from governor_core.types.json import JsonValue
from governor_mcp_kit.child import ChildFunction, ChildTask, FunctionRef, run_child
from governor_mcp_kit.fence import (
    CALLER_SUB_HEADER,
    VisitClosedError,
    VisitFence,
    VisitOpenError,
)
from governor_mcp_kit.jobs import JobCancelledError, JobControl, JobManager
from governor_mcp_kit.ledger import LedgerClosedError, LedgerHandle, StateLedger
from governor_mcp_kit.protocol import (
    CANCEL_JOBS_TOOL,
    CONTROL_PLANE_TOOLS,
    JOB_STATUS_TOOL,
    LEDGER_SUMMARY_TOOL,
    LIST_JOBS_TOOL,
    LOAD_CHECKPOINT_TOOL,
    META_KEY,
    OPEN_VISIT_TOOL,
    SAVE_CHECKPOINT_TOOL,
    STANDARD_TOOLS,
    ErrorCode,
    JobHandle,
    JobMode,
    JobResult,
    JobState,
    JobStatus,
    ToolMarks,
    marks_of,
)
from governor_mcp_kit.run_files import RunFiles
from governor_mcp_kit.sanitizer import InvalidObjectRefError, validate_object_refs
from governor_mcp_kit.schemas import ToolFailure, ToolOutput, ToolParams, render

__all__ = [
    "DEFAULT_DRAIN_TIMEOUT",
    "KitServer",
    "ToolContext",
    "ToolFn",
    "call_result",
    "catalog_from_listing",
    "control_plane_tools",
]

logger = logging.getLogger(__name__)

DEFAULT_DRAIN_TIMEOUT = 30.0
"""Seconds ``cancel_jobs`` waits for in-flight inline calls before dropping their writes."""


@dataclass(frozen=True, slots=True)
class ToolContext:
    """What a tool function receives besides its parameters."""

    ledger: LedgerHandle
    """The call's view of the ledger. Writes apply when the call succeeds."""
    files: RunFiles | None = None
    """The run's files, if the server was given a ``RunStore``."""
    job: JobControl | None = None
    """Set for a job, which may report progress through it."""

    def progress(self, message: str) -> None:
        """Report progress (shown by ``get_job_status``). Raises once the call was stopped."""
        if self.job is not None:
            self.job.progress(message)
        elif not self.ledger.is_open:
            raise JobCancelledError(f"{self.ledger.label} was stopped")


type ToolFn[P] = Callable[[ToolContext, P], Awaitable[ToolOutput]]
# Any: a child tool's reads function takes the tool's own parameter model.
type ReadsFn = Callable[[Any], Iterable[str]]


@dataclass(frozen=True, slots=True)
class _Tool:
    name: str
    description: str
    params: type[BaseModel]
    marks: ToolMarks
    # Any: each tool's function takes its own parameter model.
    fn: ToolFn[Any] | None = None
    child: FunctionRef | None = None
    reads: ReadsFn | None = None
    reads_all: bool = False
    builtin: Callable[[Any], Awaitable[types.CallToolResult]] | None = None

    def listing(self) -> types.Tool:
        schema = self.params.model_json_schema()
        schema.pop("title", None)
        return types.Tool(
            name=self.name,
            description=self.description,
            input_schema=schema,
            meta={META_KEY: self.marks.model_dump(mode="json")},
        )


_CALLER: ContextVar[str | None] = ContextVar("governor_mcp_kit_caller", default=None)
"""The calling token's ``sub`` while a builtin tool runs (``open_visit`` records its opener)."""


def _caller_of(ctx: ServerRequestContext[Any]) -> str | None:
    """The ``sub`` the gateway reported for this request, if it came over HTTP with one."""
    request = ctx.request
    headers = getattr(request, "headers", None)  # a Starlette request over streamable HTTP
    if headers is None:
        return None
    value = headers.get(CALLER_SUB_HEADER)
    if not isinstance(value, str):
        return None
    return value.strip() or None


def _result(result: JobResult) -> types.CallToolResult:
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=result.text)],
        structured_content=result.structured_content,
        is_error=result.is_error,
    )


def call_result(output: ToolOutput) -> types.CallToolResult:
    """A tool's output as an MCP ``tools/call`` result (for servers not built on ``KitServer``)."""
    return _result(render(output))


_output = call_result


def _error(message: str, code: ErrorCode, **data: JsonValue) -> types.CallToolResult:
    return _output(ToolOutput.error(message, code, **data))


class _NoParams(ToolParams):
    pass


class _JobIdParams(ToolParams):
    job_id: str = Field(min_length=1)


class _VisitParams(ToolParams):
    visit: NonNegativeInt


class _OpenVisitParams(_VisitParams):
    sub: str = Field(
        min_length=1,
        max_length=256,
        description="The visit's phase-token subject (<run>/phase-<visit>).",
    )


class _SaveParams(ToolParams):
    phase: str = Field(pattern=r"^[A-Za-z0-9._-]{1,128}$")
    phase_index: NonNegativeInt
    visit: NonNegativeInt


class _LoadParams(ToolParams):
    run_id: RunId
    name: str = Field(min_length=1, max_length=512)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    skip_keys: list[str] = Field(default_factory=list)


class KitServer:
    """A domain MCP server built on the kit. One instance serves one run."""

    def __init__(
        self,
        name: str,
        *,
        ledger: StateLedger | None = None,
        jobs: JobManager | None = None,
        fence: VisitFence | None = None,
        files: RunFiles | None = None,
        drain_timeout: float = DEFAULT_DRAIN_TIMEOUT,
        instructions: str | None = None,
        version: str = "",
    ) -> None:
        self.name = name
        self.ledger = ledger if ledger is not None else StateLedger()
        self.jobs = jobs if jobs is not None else JobManager()
        self.fence = fence if fence is not None else VisitFence()
        self.files = files
        self._drain_timeout = drain_timeout
        self._tools: dict[str, _Tool] = {}
        self._add_standard_tools()
        self.server: Server[Any] = Server(
            name,
            version=version,
            instructions=instructions,
            on_list_tools=self._on_list_tools,
            on_call_tool=self._on_call_tool,
        )

    # ----- registration -------------------------------------------------------

    def _register(self, tool: _Tool) -> None:
        if tool.name in self._tools:
            reserved = " (a kit standard tool)" if tool.name in STANDARD_TOOLS else ""
            raise ValueError(f"tool {tool.name!r} is already registered{reserved}")
        self._tools[tool.name] = tool

    def tool[P: BaseModel](
        self,
        *,
        params: type[P],
        description: str,
        name: str | None = None,
        fenced: bool = True,
    ) -> Callable[[ToolFn[P]], ToolFn[P]]:
        """Register an inline tool. ``fenced=False`` makes it read-only: a write fails the call."""

        def register(fn: ToolFn[P]) -> ToolFn[P]:
            self._register(
                _Tool(
                    name=name or fn.__name__,
                    description=description,
                    params=params,
                    marks=ToolMarks(fenced=fenced),
                    fn=fn,
                )
            )
            return fn

        return register

    def job_tool[P: BaseModel](
        self, *, params: type[P], description: str, name: str | None = None
    ) -> Callable[[ToolFn[P]], ToolFn[P]]:
        """Register a slow tool that runs as a job in a thread (on its own event loop)."""

        def register(fn: ToolFn[P]) -> ToolFn[P]:
            self._register(
                _Tool(
                    name=name or fn.__name__,
                    description=description,
                    params=params,
                    marks=ToolMarks(job=JobMode.THREAD),
                    fn=fn,
                )
            )
            return fn

        return register

    def child_tool[P: BaseModel](
        self,
        fn: ChildFunction,
        *,
        params: type[P],
        description: str,
        reads: Callable[[P], Iterable[str]] = lambda _params: (),
        reads_all: bool = False,
        name: str | None = None,
    ) -> None:
        """Register a long tool that runs as a job in a spawned child process.

        ``fn`` must be a module-level function (the child imports it by
        name). ``reads`` names the ledger keys the child gets as its inputs:
        pass only what the tool needs, since the child holds its own copy.
        ``reads_all`` gives the child every key instead, for a tool whose
        reads depend on what the ledger holds (ds-tools' ported fits).
        """
        self._register(
            _Tool(
                name=name or fn.__name__,
                description=description,
                params=params,
                marks=ToolMarks(job=JobMode.CHILD),
                child=FunctionRef.of(fn),
                reads=reads,
                reads_all=reads_all,
            )
        )

    def engine_tool[P: BaseModel](
        self, *, params: type[P], description: str, name: str | None = None
    ) -> Callable[[ToolFn[P]], ToolFn[P]]:
        """Register an engine-only inline tool (seeding, inspection, checkpoints). Not fenced."""

        def register(fn: ToolFn[P]) -> ToolFn[P]:
            self._register(
                _Tool(
                    name=name or fn.__name__,
                    description=description,
                    params=params,
                    marks=ToolMarks(engine_only=True, fenced=False),
                    fn=fn,
                )
            )
            return fn

        return register

    # ----- what the server lists ----------------------------------------------

    def marks(self) -> dict[str, ToolMarks]:
        return {name: tool.marks for name, tool in self._tools.items()}

    def listing(self) -> list[types.Tool]:
        return [tool.listing() for tool in self._tools.values()]

    def catalog(self, target: str) -> ToolCatalog:
        """This server's tools as ``target``, with their engine-only marks."""
        return catalog_from_listing(target, self.listing())

    # ----- MCP handlers ---------------------------------------------------------

    async def _on_list_tools(
        self, ctx: ServerRequestContext[Any], params: types.PaginatedRequestParams | None
    ) -> types.ListToolsResult:
        return types.ListToolsResult(tools=self.listing())

    async def _on_call_tool(
        self, ctx: ServerRequestContext[Any], params: types.CallToolRequestParams
    ) -> types.CallToolResult:
        return await self.call(params.name, params.arguments or {}, caller=_caller_of(ctx))

    async def call(
        self, name: str, arguments: dict[str, Any], *, caller: str | None = None
    ) -> types.CallToolResult:
        """Handle one ``tools/call``. Every outcome is a result; only the SDK raises.

        ``caller`` is the calling token's ``sub``, as the gateway reported it
        (:data:`~governor_mcp_kit.fence.CALLER_SUB_HEADER`), for the visit fence.
        """
        tool = self._tools.get(name)
        if tool is None:
            return _error(f"Unknown tool: {name!r}.", ErrorCode.UNKNOWN_TOOL)
        try:
            params = tool.params.model_validate(arguments)
        except ValidationError as exc:
            return _error(f"Invalid arguments for {name}: {exc}", ErrorCode.INVALID_PARAMS)
        if tool.builtin is not None:
            token = _CALLER.set(caller)
            try:
                return await tool.builtin(params)
            finally:
                _CALLER.reset(token)
        try:
            await validate_object_refs(params, self.ledger)
            if tool.marks.fenced:
                self.fence.check(caller)
        except InvalidObjectRefError as exc:
            return _error(str(exc), ErrorCode.INVALID_OBJECT_REF, param=exc.param)
        except VisitClosedError as exc:
            return _error(str(exc), ErrorCode.VISIT_CLOSED)
        # An unfenced domain tool may run between visits, so it may not write.
        read_only = not tool.marks.fenced and not tool.marks.engine_only
        handle = LedgerHandle(self.ledger, label=f"{self.name}/{name}", read_only=read_only)
        if tool.marks.job is not None:
            return await self._submit(tool, params, handle)
        if not tool.marks.fenced:
            return _output(await self._inline(tool, params, handle))
        try:
            async with self.fence.track(handle, caller):
                output = await self._inline(tool, params, handle)
        except VisitClosedError as exc:
            return _error(str(exc), ErrorCode.VISIT_CLOSED)
        return _output(output)

    async def _inline(self, tool: _Tool, params: BaseModel, handle: LedgerHandle) -> ToolOutput:
        assert tool.fn is not None
        try:
            output = await tool.fn(ToolContext(ledger=handle, files=self.files), params)
        except ToolFailure as failure:
            output = failure.output()
        except LedgerClosedError, JobCancelledError:
            await handle.close()
            return ToolOutput.error(
                f"{tool.name}: the visit closed while the call ran, so its writes were dropped.",
                ErrorCode.WRITE_AFTER_CLOSE,
            )
        except Exception as exc:
            logger.exception("Tool %s raised an error", tool.name)
            output = ToolOutput.error(f"{type(exc).__name__}: {exc}", ErrorCode.TOOL_ERROR)
        if output.is_error:
            await handle.close()
            return output
        if not await handle.commit():
            return ToolOutput.error(
                f"{tool.name}: the visit closed before the call finished, so its writes were dropped.",
                ErrorCode.WRITE_AFTER_CLOSE,
            )
        return output

    async def _submit(
        self, tool: _Tool, params: BaseModel, handle: LedgerHandle
    ) -> types.CallToolResult:
        mode = tool.marks.job
        assert mode is not None
        if mode is JobMode.THREAD:
            fn = tool.fn
            assert fn is not None

            async def work(control: JobControl) -> ToolOutput:
                return await fn(ToolContext(ledger=handle, files=self.files, job=control), params)

        else:
            ref, reads, reads_all = tool.child, tool.reads, tool.reads_all
            assert ref is not None and reads is not None

            async def work(control: JobControl) -> ToolOutput:
                keys = await handle.list_keys() if reads_all else reads(params)
                inputs = {key: await handle.get(key) for key in keys}
                done = await run_child(
                    ChildTask(function=ref, params=params, inputs=inputs),
                    progress=control.progress,
                    on_start=control.set_pid,
                    label=f"{self.name}/{tool.name}",
                )
                for key, value in done.writes.items():
                    await handle.put(key, value)
                return done.output

        job = await self.jobs.submit(tool.name, mode, handle, work)
        return _result(
            JobResult(
                text=(
                    f"Started job {job.id} for {tool.name}. "
                    f"Poll {JOB_STATUS_TOOL} with this job_id until it finishes."
                ),
                structured_content=JobHandle(job_id=job.id).model_dump(),
            )
        )

    # ----- standard tools -----------------------------------------------------

    def _builtin(
        self,
        name: str,
        description: str,
        params: type[BaseModel],
        marks: ToolMarks,
        handler: Callable[[Any], Awaitable[types.CallToolResult]],
    ) -> None:
        self._register(
            _Tool(name=name, description=description, params=params, marks=marks, builtin=handler)
        )

    def _add_standard_tools(self) -> None:
        unfenced = ToolMarks(fenced=False)
        self._builtin(
            JOB_STATUS_TOOL,
            "Check the status of a background job. Returns its status, progress and memory, "
            "and once complete the tool's result, or once failed or cancelled the error.",
            _JobIdParams,
            ToolMarks(job_status=True, fenced=False),
            self._job_status,
        )
        self._builtin(
            LIST_JOBS_TOOL,
            "List the background jobs that are still pending or running.",
            _NoParams,
            unfenced,
            self._list_jobs,
        )
        self._builtin(
            LEDGER_SUMMARY_TOOL,
            "A human-readable summary of the state ledger's contents.",
            _NoParams,
            unfenced,
            self._ledger_summary,
        )
        engine = ToolMarks(engine_only=True, fenced=False)
        self._builtin(
            OPEN_VISIT_TOOL,
            "Engine only. Open a phase visit, so fenced tools accept calls until cancel_jobs.",
            _OpenVisitParams,
            engine,
            self._open_visit,
        )
        self._builtin(
            CANCEL_JOBS_TOOL,
            "Engine only. Close the phase visit: refuse new fenced calls, cancel the run's "
            "unfinished jobs, wait for in-flight calls, and return once all have stopped.",
            _VisitParams,
            engine,
            self._cancel_jobs,
        )
        self._builtin(
            SAVE_CHECKPOINT_TOOL,
            "Engine only. Write the whole ledger to the run's checkpoint tree, between visits; "
            "returns the entry's name and sha256 for the engine to commit.",
            _SaveParams,
            engine,
            self._save_checkpoint,
        )
        self._builtin(
            LOAD_CHECKPOINT_TOOL,
            "Engine only. Restore a committed checkpoint, after checking its hash, skipping "
            "skip_keys (the new run's configuration).",
            _LoadParams,
            engine,
            self._load_checkpoint,
        )

    async def _job_status(self, params: _JobIdParams) -> types.CallToolResult:
        job = self.jobs.get(params.job_id)
        status = (
            job.status()
            if job is not None
            else JobStatus(
                status=JobState.FAILED,
                error=f"Unknown job_id: {params.job_id!r}",
                job_id=params.job_id,
            )
        )
        content = status.model_dump(mode="json", exclude_none=True)
        return _result(JobResult(text=json.dumps(content), structured_content=content))

    async def _list_jobs(self, params: _NoParams) -> types.CallToolResult:
        jobs: list[JsonValue] = [
            {"job_id": job.id, "tool_name": job.tool_name, "status": job.state.value}
            for job in self.jobs.list_active()
        ]
        return _output(ToolOutput(message=json.dumps(jobs), data={"jobs": jobs}))

    async def _ledger_summary(self, params: _NoParams) -> types.CallToolResult:
        return _output(ToolOutput(message=await self.ledger.summary()))

    async def _open_visit(self, params: _OpenVisitParams) -> types.CallToolResult:
        try:
            self.fence.open(params.visit, params.sub, opener=_CALLER.get())
        except VisitOpenError as exc:
            return _error(str(exc), ErrorCode.VISIT_OPEN, open_visit=self.fence.visit)
        return _output(
            ToolOutput(
                message=f"Visit {params.visit} is open.",
                data={"visit": params.visit, "sub": params.sub},
            )
        )

    async def _cancel_jobs(self, params: _VisitParams) -> types.CallToolResult:
        was_open = self.fence.close()
        cancelled = await self.jobs.cancel_all()
        drained = await self.fence.drain(self._drain_timeout)
        if was_open is not None and was_open != params.visit:
            logger.warning(
                "cancel_jobs named visit %d, but visit %d was open", params.visit, was_open
            )
        return _output(
            ToolOutput(
                message=(
                    f"Visit {params.visit} is closed: {len(cancelled)} job(s) cancelled, "
                    f"{drained.abandoned} call(s) abandoned."
                ),
                data={
                    "visit": params.visit,
                    "was_open": was_open,
                    "cancelled_jobs": len(cancelled),
                    "cancelled_job_ids": list[JsonValue](cancelled),
                    "drained_calls": drained.finished,
                    "abandoned_calls": drained.abandoned,
                },
            )
        )

    def _between_visits(self, tool: str) -> types.CallToolResult | None:
        """A refusal unless the fence is closed and the server has a ``RunStore``."""
        if self.files is None:
            return _error(f"{tool}: this server has no RunStore.", ErrorCode.NO_RUN_STORE)
        if self.fence.is_open:
            return _error(
                f"{tool}: visit {self.fence.visit} is open; checkpoints are taken between visits.",
                ErrorCode.VISIT_OPEN,
            )
        return None

    async def _save_checkpoint(self, params: _SaveParams) -> types.CallToolResult:
        refused = self._between_visits(SAVE_CHECKPOINT_TOOL)
        if refused is not None:
            return refused
        assert self.files is not None
        snapshot: dict[str, Any] = {}
        for key in await self.ledger.list_keys():
            snapshot[key] = await self.ledger.get(key)
        data = await asyncio.to_thread(pickle.dumps, snapshot, pickle.HIGHEST_PROTOCOL)
        name = checkpoint_name(params.phase_index, params.phase, params.visit)
        try:
            await self.files.write(StoreTree.CHECKPOINTS, name, data)
        except ValueError as exc:
            return _error(f"Bad checkpoint name {name!r}: {exc}", ErrorCode.INVALID_PARAMS)
        digest = hashlib.sha256(data).hexdigest()
        return _output(
            ToolOutput(
                message=f"Saved checkpoint {name} ({len(snapshot)} keys).",
                data={"name": name, "sha256": digest, "keys": len(snapshot)},
            )
        )

    async def _load_checkpoint(self, params: _LoadParams) -> types.CallToolResult:
        refused = self._between_visits(LOAD_CHECKPOINT_TOOL)
        if refused is not None:
            return refused
        assert self.files is not None
        try:
            data = await self.files.read(StoreTree.CHECKPOINTS, params.name, run_id=params.run_id)
        except EntryNotFoundError:
            return _error(
                f"No checkpoint {params.name!r} for run {params.run_id}.",
                ErrorCode.CHECKPOINT_MISSING,
            )
        except ValueError as exc:
            return _error(f"Bad checkpoint name {params.name!r}: {exc}", ErrorCode.INVALID_PARAMS)
        # The hash is the engine's commit: check it before unpickling anything.
        if hashlib.sha256(data).hexdigest() != params.sha256:
            return _error(
                f"Checkpoint {params.name!r} does not match its committed hash.",
                ErrorCode.CHECKPOINT_MISMATCH,
            )
        restored = await asyncio.to_thread(pickle.loads, data)
        if not isinstance(restored, dict):
            return _error(
                f"Checkpoint {params.name!r} does not hold a ledger.", ErrorCode.CHECKPOINT_MISMATCH
            )
        skip = set(params.skip_keys)
        keys = sorted(str(k) for k in restored if k not in skip)
        skipped = sorted(str(k) for k in restored if k in skip)
        await self.ledger.put_many({key: restored[key] for key in keys})
        return _output(
            ToolOutput(
                message=f"Restored {len(keys)} keys from {params.name} ({len(skipped)} skipped).",
                data={"keys": list[JsonValue](keys), "skipped": list[JsonValue](skipped)},
            )
        )


def catalog_from_listing(target: str, listing: Sequence[types.Tool]) -> ToolCatalog:
    """A target's catalog from its ``tools/list``, reading the kit's marks."""
    return ToolCatalog(
        tools=tuple(
            CatalogTool(
                name=QualifiedTool(target=target, tool=tool.name),
                engine_only=marks_of(tool.meta).engine_only,
            )
            for tool in listing
        )
    )


def control_plane_tools(target: str) -> frozenset[QualifiedTool]:
    """The kit's engine-only control-plane tools on ``target``, for the engine role."""
    return frozenset(QualifiedTool(target=target, tool=name) for name in CONTROL_PLANE_TOOLS)
