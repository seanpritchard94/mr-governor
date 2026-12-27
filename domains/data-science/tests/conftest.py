"""Shared support for the pack's tests: a fake ds-tools server behind the fake gateway.

The engine policy is tested on the real path: the DS lifecycle is resolved
into the policy model, the testkit's fake gateway enforces it, and the policy
calls tools through the core's ``EngineTools`` with an engine token for the
``ds.engine`` role. Test modules use these through fixtures, and import the
types only for annotations (under ``TYPE_CHECKING``), since importlib mode
gives test directories no importable package. :class:`FakeDsTools` is a real MCP server (the MCP SDK's
``MCPServer``) that answers the engine-side tools with the structured content
ds-tools (1.2) must return, from a ledger the test sets.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from mcp.server.mcpserver import MCPServer

from governor_core.engine.profile import control_plane_tools
from governor_core.engine_tools import DenialLedger, EngineTools, run_policy_hook
from governor_core.events import Origin, ToolCalled
from governor_core.lifecycle import EngineGrants, ResolvedLifecycle, resolve_lifecycle
from governor_core.types.json import JsonObject, JsonValue
from governor_core.types.tools import ToolResult
from governor_data_science.pack import DataSciencePack
from governor_data_science.pack.tools import TARGET
from governor_testkit.credentials import TokenClaims
from governor_testkit.gateway import FakeGateway

RUN = "run-1"
NOW = datetime(2026, 12, 27, 12, 0, tzinfo=UTC)

# Any: MCP tool results are JSON objects whose values vary by tool. A plain
# alias (not a `type` statement), so MCPServer sees a dict return type and
# returns it as structured content.
Json = dict[str, Any]


@dataclass
class FakeDsTools:
    """The engine-side ds-tools endpoints, answering from :attr:`ledger`."""

    ledger: dict[str, JsonValue] = field(default_factory=dict)
    columns: list[str] = field(default_factory=lambda: ["id", "age", "site", "target"])
    schema_hash: str = "schema-abc"
    target_profile: Json | None = field(
        default_factory=lambda: {"numeric": True, "n_rows": 1000, "n_unique": 2}
    )
    supported_metrics: set[str] = field(
        default_factory=lambda: {"balanced_accuracy", "accuracy", "rmse", "rmsle", "roc_auc"}
    )
    capabilities: list[str] = field(default_factory=list)
    datasets: list[Json] = field(
        default_factory=lambda: [{"name": "dataset", "rows": 1000, "cols": 20}]
    )
    fail: set[str] = field(default_factory=set)
    calls: list[tuple[str, Json]] = field(default_factory=list)

    def server(self) -> MCPServer:
        server: MCPServer = MCPServer(TARGET, log_level="WARNING")
        ds = self

        def record(name: str, arguments: Json) -> None:
            ds.calls.append((name, arguments))
            if name in ds.fail:
                raise RuntimeError(f"{name} failed")

        @server.tool()
        def inspect_dataset(target_col: str) -> Json:
            record("inspect_dataset", {"target_col": target_col})
            target = ds.target_profile if target_col in ds.columns else None
            return {
                "columns": ds.columns,
                "target": target,
                "fingerprint": "fp-123",
                "schema_hash": ds.schema_hash,
            }

        @server.tool()
        def check_metric(metric: str) -> Json:
            record("check_metric", {"metric": metric})
            return {"supported": metric in ds.supported_metrics}

        @server.tool()
        def get_capabilities() -> Json:
            record("get_capabilities", {})
            return {"capabilities": ds.capabilities}

        @server.tool()
        def seed_run_config(
            target_col: str,
            goal: str,
            metric: str,
            group_col: str | None = None,
            metric_supported: bool = True,
            target_score: float | None = None,
            report_metrics: list[str] | None = None,
        ) -> Json:
            config: Json = {
                "target_col": target_col,
                "group_col": group_col,
                "goal": goal,
                "metric": metric,
                "metric_supported": metric_supported,
                "target_score": target_score,
                "report_metrics": report_metrics or [],
            }
            record("seed_run_config", config)
            ds.ledger["_config"] = config
            return {"seeded": True}

        @server.tool()
        def get_config() -> Json:
            record("get_config", {})
            config = ds.ledger.get("_config")
            return config if isinstance(config, dict) else {}

        @server.tool()
        def get_ledger_value(key: str) -> Json:
            record("get_ledger_value", {"key": key})
            return {"key": key, "value": ds.ledger.get(key)}

        @server.tool()
        def list_datasets() -> Json:
            record("list_datasets", {})
            return {"datasets": ds.datasets}

        @server.tool()
        def set_modeling_iteration(iteration: int) -> Json:
            record("set_modeling_iteration", {"iteration": iteration})
            return {}

        @server.tool()
        def archive_iteration_best_model(slot: str) -> Json:
            record("archive_iteration_best_model", {"slot": slot})
            return {}

        @server.tool()
        def persist_oofs() -> Json:
            record("persist_oofs", {})
            return {"n_models": 0}

        @server.tool()
        def restore_unresampled_split() -> Json:
            record("restore_unresampled_split", {})
            return {}

        @server.tool()
        def blend_iteration_models(target_col: str) -> Json:
            record("blend_iteration_models", {"target_col": target_col})
            return {}

        @server.tool()
        def calc_metrics(model: str, target_col: str) -> Json:
            record("calc_metrics", {"model": model, "target_col": target_col})
            return {}

        @server.tool()
        def open_visit(visit: int, sub: str) -> Json:
            record("open_visit", {"visit": visit, "sub": sub})
            return {"visit": visit}

        @server.tool()
        def cancel_jobs(visit: int) -> Json:
            record("cancel_jobs", {"visit": visit})
            return {"visit": visit}

        @server.tool()
        def get_job_status(job_id: str) -> Json:
            return {"status": "failed", "error": "no jobs here"}

        return server

    def called(self, name: str) -> list[Json]:
        return [arguments for called, arguments in self.calls if called == name]

    def seed(self, **config: JsonValue) -> None:
        """Set the run's configuration, as preflight's seeding would."""
        base: Json = {
            "target_col": "target",
            "group_col": None,
            "goal": "classification",
            "metric": "balanced_accuracy",
            "metric_supported": True,
            "target_score": None,
            "report_metrics": [],
        }
        self.ledger["_config"] = base | config


def resolve(pack: DataSciencePack) -> ResolvedLifecycle:
    schema = pack.lifecycle()
    return resolve_lifecycle(
        schema,
        catalog=pack.engine_profile().tool_catalog,
        goal_tools=pack.goal_tool_lists(schema),
        engine=EngineGrants(
            control_plane=control_plane_tools(pack.engine_profile()),
            declared=pack.engine_policy().declared_tools,
        ),
    )


@dataclass
class EngineHarness:
    """Runs the DS policy's hooks under the engine role, as the engine does."""

    pack: DataSciencePack
    ds: FakeDsTools
    ledger: DenialLedger = field(default_factory=DenialLedger)
    role: str = "ds.engine"

    @asynccontextmanager
    async def tools(self) -> AsyncIterator[EngineTools]:
        gateway = FakeGateway(resolve(self.pack).policy)
        gateway.mount(TARGET, self.ds.server(), run_id=RUN)
        claims = TokenClaims(
            sub="engine",
            jti="jti-1",
            run_id=RUN,
            role=self.role,
            expires_at=NOW + timedelta(days=3650),
        )
        async with gateway.session(claims) as session:
            yield EngineTools(session, self.ledger)

    def run[R](self, hook: str, body: Callable[[EngineTools], Awaitable[R]]) -> R:
        async def main() -> R:
            async with self.tools() as tools:
                return await run_policy_hook(self.ledger, hook, lambda: body(tools))

        return asyncio.run(main())


@pytest.fixture
def pack() -> DataSciencePack:
    return DataSciencePack()


@pytest.fixture
def ds() -> FakeDsTools:
    return FakeDsTools()


@pytest.fixture
def harness(pack: DataSciencePack, ds: FakeDsTools) -> EngineHarness:
    return EngineHarness(pack, ds)


def tool_event(
    tool: str,
    structured: JsonObject | None = None,
    *,
    phase: str = "Modeling",
    is_error: bool = False,
    n: int = 1,
) -> ToolCalled:
    return ToolCalled(
        run_id=RUN,
        origin=Origin.WORKER,
        occurred_at=NOW,
        phase=phase,
        visit=0,
        call_id=f"call-{n}",
        tool=tool if "/" in tool else f"{TARGET}/{tool}",
        is_error=is_error,
        structured_content=structured,
        refusal_code=ToolResult(text="", structured_content=structured).refusal_code,
    )


type MakeEvent = Callable[..., ToolCalled]


@pytest.fixture
def make_event() -> MakeEvent:
    return tool_event
