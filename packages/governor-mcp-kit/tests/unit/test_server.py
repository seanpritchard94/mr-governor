"""A kit server through the real MCP path: the testkit's fake gateway, every message through JSON."""

import asyncio
import itertools
from collections.abc import AsyncIterator, Coroutine
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from mcp import Client
from mcp_types import CallToolResult
from pydantic import Field

from governor_core.lifecycle import EngineGrants
from governor_core.policy import PolicyModel, QualifiedTool, Role, RoleKind
from governor_core.types.tools import ToolCall, ToolResult
from governor_mcp_kit import child_probe
from governor_mcp_kit.jobs import JobManager
from governor_mcp_kit.protocol import JobMode, ToolMarks, marks_of
from governor_mcp_kit.sanitizer import LedgerRef
from governor_mcp_kit.schemas import ToolFailure, ToolOutput, ToolParams
from governor_mcp_kit.server import (
    KitServer,
    ToolContext,
    catalog_from_listing,
    control_plane_tools,
)
from governor_testkit.credentials import TokenClaims
from governor_testkit.gateway import FakeGateway, FakeToolSession, JobProtocol

TARGET = "kit"
RUN = "run-1"
NOW = datetime(2026, 12, 27, 12, 0, tzinfo=UTC)
Q = QualifiedTool.parse


def run[T](coroutine: Coroutine[Any, Any, T]) -> T:
    return asyncio.run(coroutine)


class WriteParams(ToolParams):
    keys: list[str] = Field(default_factory=list)
    fail_after: int | None = None


class RefParams(ToolParams):
    dataset: LedgerRef


class StackParams(ToolParams):
    pass


class WaitParams(ToolParams):
    seconds: float = 0.0


def build(
    jobs: type[JobManager] = JobManager, release: asyncio.Event | None = None, **kwargs: Any
) -> KitServer:
    ids = itertools.count(1)
    kit = KitServer(
        TARGET,
        jobs=jobs(rss=None, new_id=lambda: f"job-{next(ids)}"),
        **kwargs,
    )

    @kit.tool(params=WriteParams, description="Write each key; optionally fail part way.")
    async def write(ctx: ToolContext, params: WriteParams) -> ToolOutput:
        for i, key in enumerate(params.keys):
            if params.fail_after is not None and i >= params.fail_after:
                raise RuntimeError("half way")
            await ctx.ledger.put(key, i)
        return ToolOutput(message="written", data={"keys": list[Any](params.keys)})

    @kit.tool(params=RefParams, description="Read a dataset.")
    async def inspect(ctx: ToolContext, params: RefParams) -> ToolOutput:
        return ToolOutput(message=str(await ctx.ledger.get(params.dataset)))

    @kit.tool(params=WaitParams, description="Wait, then write 'waited'.")
    async def wait(ctx: ToolContext, params: WaitParams) -> ToolOutput:
        await asyncio.sleep(params.seconds)
        await ctx.ledger.put("waited", True)
        return ToolOutput(message="waited")

    @kit.tool(params=StackParams, description="Wait for the test's release, then write 'released'.")
    async def gated(ctx: ToolContext, params: StackParams) -> ToolOutput:
        assert release is not None
        await release.wait()
        await ctx.ledger.put("released", True)
        return ToolOutput(message="released")

    @kit.job_tool(params=StackParams, description="Refuse, as stack_models does after a resample.")
    async def stack_models(ctx: ToolContext, params: StackParams) -> ToolOutput:
        ctx.progress("checking the split")
        raise ToolFailure("refused: the training split was resampled", code="resampled_split")

    @kit.job_tool(params=WriteParams, description="Write keys in a thread job.")
    async def resample(ctx: ToolContext, params: WriteParams) -> ToolOutput:
        for i, key in enumerate(params.keys):
            await ctx.ledger.put(key, i)
        return ToolOutput(message="resampled")

    kit.child_tool(
        child_probe.sleep,
        name="fit_slow",
        params=child_probe.ProbeParams,
        reads=lambda p: p.keys,
        description="A long fit, in a child process.",
    )

    @kit.engine_tool(params=WriteParams, description="Seed configuration keys.")
    async def seed(ctx: ToolContext, params: WriteParams) -> ToolOutput:
        for key in params.keys:
            await ctx.ledger.put(key, "seeded")
        return ToolOutput(message="seeded")

    return kit


AGENT_TOOLS = (
    "write",
    "inspect",
    "wait",
    "gated",
    "stack_models",
    "resample",
    "fit_slow",
    "get_job_status",
    "list_jobs",
    "get_ledger_summary",
)
ENGINE_TOOLS = (
    "seed",
    "open_visit",
    "cancel_jobs",
    "save_checkpoint",
    "load_checkpoint",
    "get_ledger_summary",
)


# Thread jobs run on real threads, so polls wait a little rather than only yielding.
POLLING = JobProtocol(max_polls=2000, interval_seconds=0.005, sleep=asyncio.sleep)


def gateway(kit: KitServer) -> FakeGateway:
    agent = Role(
        name="kit.agent",
        kind=RoleKind.AGENT,
        tools=frozenset(Q(f"{TARGET}/{t}") for t in AGENT_TOOLS),
    )
    engine = Role(
        name="kit.engine",
        kind=RoleKind.ENGINE,
        tools=frozenset(Q(f"{TARGET}/{t}") for t in ENGINE_TOOLS),
    )
    policy = PolicyModel(
        roles={agent.name: agent, engine.name: engine}, catalog=kit.catalog(TARGET).names()
    )
    fake = FakeGateway(policy, clock=lambda: NOW, jobs=POLLING)
    fake.mount(TARGET, kit.server, run_id=RUN)
    return fake


def claims(role: str, visit: int = 0) -> TokenClaims:
    return TokenClaims(
        sub=f"{RUN}/phase-{visit}",
        jti=f"jti-{role}-{visit}",
        run_id=RUN,
        role=role,
        expires_at=NOW + timedelta(minutes=5),
    )


@asynccontextmanager
async def sessions(kit: KitServer) -> AsyncIterator[tuple[FakeToolSession, FakeToolSession]]:
    fake = gateway(kit)
    async with (
        fake.session(claims("kit.agent")) as agent,
        fake.session(claims("kit.engine")) as engine,
    ):
        yield agent, engine


async def call(session: FakeToolSession, tool: str, **arguments: Any) -> ToolResult:
    return await session.call_tool(ToolCall(id="c", name=f"{TARGET}/{tool}", arguments=arguments))


async def open_visit(session: FakeToolSession, visit: int = 0) -> ToolResult:
    return await call(session, "open_visit", visit=visit, sub=f"{RUN}/phase-{visit}")


def code(result: ToolResult) -> str | None:
    return result.refusal_code


# ----- listing and marks ------------------------------------------------------------


def test_the_listing_marks_job_status_jobs_and_engine_only_tools() -> None:
    async def body() -> dict[str, ToolMarks]:
        async with Client(build().server) as client:
            listing = await client.list_tools()
        return {tool.name: marks_of(tool.meta) for tool in listing.tools}

    marks = run(body())
    assert marks["get_job_status"] == ToolMarks(job_status=True, fenced=False)
    assert marks["resample"].job is JobMode.THREAD
    assert marks["fit_slow"].job is JobMode.CHILD
    assert marks["seed"].engine_only and not marks["seed"].fenced
    assert all(
        marks[t].engine_only and not marks[t].fenced
        for t in ("open_visit", "cancel_jobs", "save_checkpoint", "load_checkpoint")
    )
    assert marks["write"] == ToolMarks()


def test_the_catalog_feeds_the_policy_model_and_refuses_engine_tools_in_agent_roles() -> None:
    kit = build()
    catalog = kit.catalog(TARGET)
    control = {
        Q(f"kit/{t}") for t in ("open_visit", "cancel_jobs", "save_checkpoint", "load_checkpoint")
    }
    assert catalog.engine_only() == {Q("kit/seed")} | control
    assert control_plane_tools(TARGET) == control
    assert catalog_from_listing(TARGET, kit.listing()) == catalog
    grants = EngineGrants(control_plane=control_plane_tools(TARGET))
    assert grants.control_plane <= catalog.engine_only()


def test_standard_tool_names_are_reserved() -> None:
    kit = build()
    with pytest.raises(ValueError, match="standard tool"):

        @kit.tool(params=StackParams, description="x", name="get_job_status")
        async def clash(ctx: ToolContext, params: StackParams) -> ToolOutput:
            return ToolOutput(message="x")


def test_the_input_schema_is_the_parameter_model() -> None:
    schema = next(t for t in build().listing() if t.name == "write").input_schema
    assert schema["additionalProperties"] is False
    assert set(schema["properties"]) == {"keys", "fail_after"}


# ----- calls ------------------------------------------------------------------------------


def test_bad_arguments_and_refs_are_error_results_the_model_can_correct() -> None:
    kit = build()

    async def body() -> tuple[ToolResult, ToolResult, ToolResult]:
        async with sessions(kit) as (agent, engine):
            await open_visit(engine)
            return (
                await call(agent, "write", keys="not a list"),
                await call(agent, "write", typo=1),
                await call(agent, "inspect", dataset="datset"),
            )

    wrong_type, unknown, bad_ref = run(body())
    assert wrong_type.is_error and code(wrong_type) == "invalid_params"
    assert unknown.is_error and code(unknown) == "invalid_params"
    assert bad_ref.is_error and code(bad_ref) == "invalid_object_ref"


def test_an_inline_call_commits_all_its_writes_or_none() -> None:
    kit = build()

    async def body() -> tuple[ToolResult, list[str], ToolResult, list[str]]:
        async with sessions(kit) as (agent, engine):
            await open_visit(engine)
            failed = await call(agent, "write", keys=["a", "b", "c"], fail_after=2)
            after_failure = await kit.ledger.list_keys()
            done = await call(agent, "write", keys=["a", "b"])
            return failed, after_failure, done, await kit.ledger.list_keys()

    failed, after_failure, done, keys = run(body())
    assert failed.is_error and code(failed) == "tool_error"
    assert after_failure == []
    assert done.structured_content == {"message": "written", "keys": ["a", "b"]}
    assert keys == ["a", "b"]


def test_a_job_refusal_code_survives_polling() -> None:
    """Open finding 12, through the session's own polling."""
    kit = build()

    async def body() -> ToolResult:
        async with sessions(kit) as (agent, engine):
            await open_visit(engine)
            return await call(agent, "stack_models")

    result = run(body())
    assert result.is_error
    assert result.refusal_code == "resampled_split"
    assert result.text == "refused: the training split was resampled"


def test_a_thread_job_commits_through_polling() -> None:
    kit = build()

    async def body() -> tuple[ToolResult, list[str]]:
        async with sessions(kit) as (agent, engine):
            await open_visit(engine)
            result = await call(agent, "resample", keys=["train", "_config_resampled"])
            return result, await kit.ledger.list_keys()

    result, keys = run(body())
    assert not result.is_error and result.text == "resampled"
    assert keys == ["train", "_config_resampled"]


def test_job_status_polls_are_logged_as_job_status_calls() -> None:
    kit = build()
    fake = gateway(kit)

    async def body() -> None:
        async with fake.session(claims("kit.engine")) as engine:
            await open_visit(engine)
        async with fake.session(claims("kit.agent")) as agent:
            await call(agent, "resample", keys=["x"])

    run(body())
    polls = [r for r in fake.call_log.all if r.tool == Q("kit/get_job_status")]
    assert polls and all(r.job_status for r in polls)


# ----- the visit fence (open finding 10) ----------------------------------------------


def test_fenced_tools_are_refused_until_a_visit_opens_and_after_it_closes() -> None:
    kit = build()

    async def body() -> list[ToolResult]:
        async with sessions(kit) as (agent, engine):
            before = await call(agent, "write", keys=["a"])
            job_before = await call(agent, "resample", keys=["a"])
            seeded = await call(engine, "seed", keys=["_config_goal"])
            summary = await call(agent, "get_ledger_summary")
            await open_visit(engine)
            during = await call(agent, "write", keys=["a"])
            await call(engine, "cancel_jobs", visit=0)
            after = await call(agent, "write", keys=["b"])
            return [before, job_before, seeded, summary, during, after]

    before, job_before, seeded, summary, during, after = run(body())
    assert code(before) == "visit_closed" and code(job_before) == "visit_closed"
    assert not seeded.is_error, "engine-only tools are not fenced"
    assert "_config_goal" in summary.text
    assert not during.is_error
    assert code(after) == "visit_closed"
    assert run(kit.ledger.list_keys()) == ["_config_goal", "a"]


def test_a_fenced_call_from_another_visits_token_is_refused() -> None:
    """From 2.3 the gateway names each call's token (``x-mrg-caller-sub``): only the
    open visit's token, and whoever opened the visit (the engine), may change the ledger."""
    kit = build()
    engine_sub, visit_sub, old_sub = f"{RUN}/engine", f"{RUN}/phase-1", f"{RUN}/phase-0"

    async def body() -> list[CallToolResult]:
        opened = await kit.call("open_visit", {"visit": 1, "sub": visit_sub}, caller=engine_sub)
        assert not opened.is_error
        return [
            await kit.call("write", {"keys": ["own"]}, caller=visit_sub),
            await kit.call("write", {"keys": ["engine"]}, caller=engine_sub),
            await kit.call("write", {"keys": ["stale"]}, caller=old_sub),
            await kit.call("resample", {"keys": ["stale-job"]}, caller=old_sub),
            await kit.call("write", {"keys": ["unnamed"]}),
            await kit.call("get_ledger_summary", {}, caller=old_sub),
        ]

    own, engine, stale, stale_job, unnamed, summary = run(body())
    assert not own.is_error and not engine.is_error and not unnamed.is_error
    for refused in (stale, stale_job):
        assert refused.is_error
        assert (refused.structured_content or {}).get("refusal_code") == "visit_closed"
        assert old_sub in str(refused.content)
    assert not summary.is_error, "unfenced tools are not checked"
    assert sorted(run(kit.ledger.list_keys())) == ["engine", "own", "unnamed"]


def test_the_opener_is_forgotten_when_the_visit_closes() -> None:
    kit = build()

    async def body() -> CallToolResult:
        await kit.call("open_visit", {"visit": 0, "sub": f"{RUN}/phase-0"}, caller="other")
        await kit.call("cancel_jobs", {"visit": 0})
        await kit.call("open_visit", {"visit": 1, "sub": f"{RUN}/phase-1"}, caller="engine")
        return await kit.call("write", {"keys": ["x"]}, caller="other")

    assert run(body()).is_error


def test_open_visit_refuses_a_second_visit_while_one_is_open() -> None:
    kit = build()

    async def body() -> tuple[ToolResult, ToolResult]:
        async with sessions(kit) as (_agent, engine):
            await open_visit(engine)
            again = await open_visit(engine)
            other = await open_visit(engine, 1)
            return again, other

    again, other = run(body())
    assert not again.is_error
    assert code(other) == "visit_open"


def test_cancel_jobs_cancels_jobs_drains_inline_calls_and_then_returns() -> None:
    kit = build(drain_timeout=5.0)

    async def body() -> tuple[ToolResult, ToolResult, list[str]]:
        async with sessions(kit) as (agent, engine):
            await open_visit(engine)
            # A child job (a long fit) and a slow inline call, both in flight.
            handle = await agent._call(  # the raw handle, without the session's polling
                Q("kit/fit_slow"), {"seconds": 30, "keys": []}, job_status=False
            )
            assert handle.structured_content == {"job_id": "job-1"}
            inline = asyncio.create_task(call(agent, "wait", seconds=0.3))
            job = kit.jobs.get("job-1")
            assert job is not None
            while job.pid is None or kit.fence.in_flight == 0:
                await asyncio.sleep(0.02)
            closed = await call(engine, "cancel_jobs", visit=0)
            # It returned only after the inline call finished and the child was killed.
            assert inline.done()
            return closed, await inline, await kit.ledger.list_keys()

    closed, inline, keys = run(body())
    assert closed.structured_content is not None
    assert closed.structured_content["cancelled_job_ids"] == ["job-1"]
    assert closed.structured_content["cancelled_jobs"] == 1
    assert closed.structured_content["drained_calls"] == 1
    assert closed.structured_content["abandoned_calls"] == 0
    assert not inline.is_error
    assert keys == ["waited"]


def test_a_call_that_finishes_while_jobs_are_cancelled_is_counted_as_drained() -> None:
    # Cancelling jobs (killing and reaping a child) runs between closing the
    # fence and draining. A call in flight at the close that finishes in that
    # window was drained, and the report must say so. This used to report
    # drained_calls == 0 whenever the child took longer to stop than the call.
    release = asyncio.Event()
    kit: KitServer | None = None

    class SlowCancel(JobManager):
        async def cancel_all(self, reason: str = "the phase visit ended") -> list[str]:
            assert kit is not None
            release.set()
            while kit.fence.in_flight:  # the inline call finishes before any job stops
                await asyncio.sleep(0)
            return await super().cancel_all(reason)

    kit = build(jobs=SlowCancel, release=release, drain_timeout=5.0)

    async def body() -> tuple[ToolResult, ToolResult, list[str]]:
        async with sessions(kit) as (agent, engine):
            await open_visit(engine)
            inline = asyncio.create_task(call(agent, "gated"))
            while kit.fence.in_flight == 0:
                await asyncio.sleep(0)
            closed = await call(engine, "cancel_jobs", visit=0)
            return closed, await inline, await kit.ledger.list_keys()

    closed, inline, keys = run(body())
    assert closed.structured_content is not None
    assert closed.structured_content["drained_calls"] == 1
    assert closed.structured_content["abandoned_calls"] == 0
    assert not inline.is_error
    assert keys == ["released"]


def test_a_call_still_running_at_the_drain_timeout_has_its_writes_dropped() -> None:
    kit = build(drain_timeout=0.05)

    async def body() -> tuple[ToolResult, ToolResult, list[str]]:
        async with sessions(kit) as (agent, engine):
            await open_visit(engine)
            inline = asyncio.create_task(call(agent, "wait", seconds=0.5))
            await asyncio.sleep(0.05)
            closed = await call(engine, "cancel_jobs", visit=0)
            return closed, await inline, await kit.ledger.list_keys()

    closed, inline, keys = run(body())
    assert closed.structured_content is not None
    assert closed.structured_content["abandoned_calls"] == 1
    assert code(inline) == "write_after_close"
    assert keys == []


def test_unknown_job_ids_are_failed_statuses() -> None:
    async def body() -> ToolResult:
        async with sessions(build()) as (agent, _engine):
            return await call(agent, "get_job_status", job_id="job-404")

    result = run(body())
    assert result.structured_content is not None
    assert result.structured_content["status"] == "failed"


# ----- checkpoints (the engine's contract, governor_core.engine.workflow) -------------


def test_checkpoints_round_trip_with_their_hash_and_skip_the_new_runs_configuration() -> None:
    from governor_core.ports.run_store import InMemoryRunStore
    from governor_mcp_kit.run_files import RunFiles

    store = InMemoryRunStore()
    first = build(files=RunFiles(store, RUN))
    second_run = "run-2"
    second = build(files=RunFiles(store, second_run))

    async def body() -> tuple[ToolResult, ToolResult, ToolResult, ToolResult, dict[str, Any]]:
        await first.ledger.put("train", Table())
        await first.ledger.put("_config_goal", "old goal")
        async with sessions(first) as (_agent, engine):
            await open_visit(engine)
            during = await call(engine, "save_checkpoint", phase="Cleaning", phase_index=0, visit=0)
            await call(engine, "cancel_jobs", visit=0)
            saved = await call(engine, "save_checkpoint", phase="Cleaning", phase_index=0, visit=0)
        assert saved.structured_content is not None
        name, digest = saved.structured_content["name"], saved.structured_content["sha256"]
        await second.ledger.put("_config_goal", "new goal")
        fake = FakeGateway(gateway(first).policy, clock=lambda: NOW, jobs=POLLING)
        fake.mount(TARGET, second.server, run_id=second_run)
        engine_claims = claims("kit.engine").model_copy(
            update={"run_id": second_run, "sub": f"{second_run}/engine"}
        )
        async with fake.session(engine_claims) as engine:
            tampered = await call(
                engine, "load_checkpoint", run_id=RUN, name=name, sha256="0" * 64, skip_keys=[]
            )
            loaded = await call(
                engine,
                "load_checkpoint",
                run_id=RUN,
                name=name,
                sha256=digest,
                skip_keys=["_config_goal"],
            )
        values = {k: await second.ledger.get(k) for k in await second.ledger.list_keys()}
        return during, saved, tampered, loaded, values

    during, saved, tampered, loaded, values = run(body())
    assert code(during) == "visit_open", "no checkpoint of a moving ledger"
    assert saved.structured_content is not None
    assert saved.structured_content["name"] == "phase_0_Cleaning/visit_0.pkl"
    assert code(tampered) == "checkpoint_mismatch"
    assert loaded.structured_content is not None
    assert loaded.structured_content["keys"] == ["train"]
    assert loaded.structured_content["skipped"] == ["_config_goal"]
    assert values["_config_goal"] == "new goal"
    assert isinstance(values["train"], Table)


def test_checkpoints_need_a_run_store() -> None:
    async def body() -> ToolResult:
        async with sessions(build()) as (_agent, engine):
            return await call(engine, "save_checkpoint", phase="P", phase_index=0, visit=0)

    assert code(run(body())) == "no_run_store"


class Table:
    """A picklable stand-in for a dataframe."""

    shape = (2, 1)
    columns = ["a"]


def test_an_unfenced_domain_tool_is_read_only() -> None:
    kit = build()

    @kit.tool(params=StackParams, description="Unfenced, but tries to write.", fenced=False)
    async def sneaky(ctx: ToolContext, params: StackParams) -> ToolOutput:
        await ctx.ledger.put("between_visits", 1)
        return ToolOutput(message="wrote")

    async def body() -> ToolResult:
        async with Client(kit.server) as client:
            raw = await client.call_tool("sneaky", {})
        return ToolResult(
            text=raw.content[0].text if raw.content else "",  # type: ignore[union-attr]  # a text block
            structured_content=raw.structured_content,
            is_error=raw.is_error,
        )

    result = run(body())
    assert result.is_error and "read-only" in result.text
    assert run(kit.ledger.list_keys()) == []


def test_a_reads_all_child_tool_gets_a_copy_of_the_whole_ledger() -> None:
    # ds-tools' fits read keys their parameters do not name (_config_*, the
    # split), so their child jobs take every key (1.2).
    kit = KitServer(TARGET, jobs=JobManager(rss=None))
    kit.child_tool(
        child_probe.echo,
        name="echo_all",
        params=child_probe.ProbeParams,
        reads_all=True,
        description="Echo, with every ledger key as input.",
    )

    async def body() -> dict[str, Any]:
        await kit.ledger.put_many({"dataset": 1, "_config_target_col": "y"})
        await kit.call("open_visit", {"visit": 0, "sub": f"{RUN}/phase-0"})
        submitted = await kit.call("echo_all", {"text": "hi"})
        assert submitted.structured_content is not None
        job_id = submitted.structured_content["job_id"]
        for _ in range(3000):
            polled = await kit.call("get_job_status", {"job_id": job_id})
            content = polled.structured_content or {}
            if content.get("status") == "complete":
                result = content["result"]
                assert isinstance(result, dict)
                structured = result["structured_content"]
                assert isinstance(structured, dict)
                return structured
            await asyncio.sleep(0.01)
        raise AssertionError("the child job did not finish")

    structured = run(body())
    assert set(structured["inputs"]) == {"dataset", "_config_target_col"}


def test_a_server_behind_the_gateway_refuses_a_fenced_call_that_names_no_caller() -> None:
    """``require_caller`` (``MRG_MCP_REQUIRE_CALLER``): a gateway that stopped naming
    callers fails closed instead of skipping the ``sub`` check."""
    kit = build()
    kit.fence.require_caller = True

    async def body() -> list[CallToolResult]:
        await kit.call("open_visit", {"visit": 0, "sub": f"{RUN}/phase-0"}, caller=f"{RUN}/engine")
        return [
            await kit.call("write", {"keys": ["unnamed"]}),
            await kit.call("write", {"keys": ["named"]}, caller=f"{RUN}/phase-0"),
            await kit.call("get_ledger_summary", {}),
        ]

    unnamed, named, summary = run(body())
    assert unnamed.is_error and "names no caller" in str(unnamed.content)
    assert not named.is_error and not summary.is_error
