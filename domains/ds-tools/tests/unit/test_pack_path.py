"""ds-tools on the real path: the DS pack's policy model, the fake gateway, engine and agent tokens.

The pack (1.3) was built against a stand-in server; these tests put the real
one behind the same gateway and run the pack's own code on its answers:

- the engine policy's ``preflight`` inspects, checks the metric, seeds the
  run's configuration, and reads it back;
- agent roles call tools, slow ones through the kit's job polling (a child
  job for ``fit_xgboost`` and ``stack_models``), and the pack's result
  models (``ShapeChange``, ``ScoreReport``, ``DatasetListing``) parse what
  comes back;
- ``stack_models`` on a resampled split returns the refusal code the pack's
  resample rule keys on.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from governor_core.engine.profile import control_plane_tools
from governor_core.engine.run import TERMINAL_SUCCESS
from governor_core.engine_policy import (
    FinalizeContext,
    PhaseStartContext,
    PhaseStartResult,
    PreflightContext,
    Proceed,
)
from governor_core.engine_tools import DenialLedger, EngineTools, run_policy_hook
from governor_core.events import Origin, ToolCalled
from governor_core.lifecycle import EngineGrants, resolve_lifecycle
from governor_core.policy.names import QualifiedTool
from governor_core.types.json import JsonObject
from governor_core.types.tools import ToolCall, ToolResult
from governor_data_science.pack import DataSciencePack
from governor_data_science.pack.directives import apply_resample_rule
from governor_data_science.pack.policy import DataScienceEnginePolicy
from governor_data_science.pack.results import (
    REFUSAL_STACK_ON_RESAMPLED,
    DatasetListing,
    ScoreReport,
    ShapeChange,
    parse,
)
from governor_data_science.pack.runconfig import RunConfig
from governor_data_science.pack.tools import TARGET
from governor_ds_tools.loading import content_fingerprint
from governor_ds_tools.settings import LaunchSettings
from governor_mcp_kit.server import KitServer
from governor_testkit.credentials import TokenClaims
from governor_testkit.gateway import FakeGateway, FakeToolSession, JobProtocol

RUN = "run-1"
NOW = datetime(2026, 12, 27, 12, 0, tzinfo=UTC)
# Child jobs spawn an interpreter that imports the ML stack: poll for up to a minute.
OPEN_VISIT = QualifiedTool(target=TARGET, tool="open_visit")
CANCEL_JOBS = QualifiedTool(target=TARGET, tool="cancel_jobs")
POLLING = JobProtocol(max_polls=6000, interval_seconds=0.01, sleep=asyncio.sleep)


def run[T](coroutine: Coroutine[Any, Any, T]) -> T:
    return asyncio.run(coroutine)


def gateway(kit: KitServer) -> FakeGateway:
    pack = DataSciencePack()
    schema = pack.lifecycle()
    resolved = resolve_lifecycle(
        schema,
        catalog=pack.engine_profile().tool_catalog,
        goal_tools=pack.goal_tool_lists(schema),
        engine=EngineGrants(
            control_plane=control_plane_tools(pack.engine_profile()),
            declared=pack.engine_policy().declared_tools,
        ),
    )
    fake = FakeGateway(resolved.policy, clock=lambda: NOW, jobs=POLLING)
    fake.mount(TARGET, kit.server, run_id=RUN)
    return fake


def claims(role: str, visit: int = 0) -> TokenClaims:
    return TokenClaims(
        sub=f"{RUN}/phase-{visit}" if role != "ds.engine" else "engine",
        jti=f"jti-{role}-{visit}",
        run_id=RUN,
        role=role,
        expires_at=NOW + timedelta(minutes=30),
    )


@asynccontextmanager
async def sessions(kit: KitServer, role: str) -> AsyncIterator[tuple[EngineTools, FakeToolSession]]:
    fake = gateway(kit)
    async with (
        fake.session(claims("ds.engine")) as engine,
        fake.session(claims(role)) as agent,
    ):
        yield EngineTools(engine, DenialLedger()), agent


async def call(session: FakeToolSession, tool: str, **arguments: Any) -> ToolResult:
    return await session.call_tool(ToolCall(id="c", name=f"{TARGET}/{tool}", arguments=arguments))


async def seeded(tools: EngineTools, *, group_col: str | None = "site") -> Proceed:
    parameters: JsonObject = {"target_col": "target", "goal": "classification"}
    if group_col:
        parameters["group_col"] = group_col
    policy = DataSciencePack().engine_policy()
    ledger = DenialLedger()
    result = await run_policy_hook(
        ledger,
        "preflight",
        lambda: policy.preflight(
            PreflightContext(
                RUN,
                tools,
                parameters,
            )
        ),
    )
    assert isinstance(result, Proceed), result
    return result


def with_visit(
    kit: KitServer,
    role: str,
    body: Callable[[FakeToolSession], Awaitable[None]],
    *,
    group_col: str | None = "site",
    close: bool = False,
    finalize: str | None = None,
) -> JsonObject | None:
    async def main() -> None:
        async with sessions(kit, role) as (tools, agent):
            await seeded(tools, group_col=group_col)
            opened = await tools.call(OPEN_VISIT, {"visit": 0, "sub": f"{RUN}/phase-0"})
            assert not opened.is_error, opened.text
            await body(agent)
            if close:
                closed = await tools.call(CANCEL_JOBS, {"visit": 0})
                assert not closed.is_error, closed.text
                if finalize is not None:
                    finalized.append(
                        await DataSciencePack()
                        .engine_policy()
                        .finalize(FinalizeContext(RUN, (), tools, termination_reason=finalize))
                    )

    finalized: list[JsonObject] = []
    run(main())
    return finalized[0] if finalized else None


def test_preflight_inspects_seeds_and_reads_the_config_back(
    kit: KitServer, settings: LaunchSettings
) -> None:
    async def main() -> tuple[Proceed, RunConfig | None]:
        async with sessions(kit, "ds.eda") as (tools, _agent):
            proceed = await seeded(tools)
            policy = DataSciencePack().engine_policy()
            assert isinstance(policy, DataScienceEnginePolicy)
            config = await policy._run_config(tools)  # noqa: SLF001
            return proceed, config

    proceed, config = run(main())
    assert proceed.goal == "classification"
    assert proceed.fingerprint is not None
    assert proceed.fingerprint.startswith(content_fingerprint(settings))
    assert config is not None
    assert (config.target_col, config.group_col, config.goal) == (
        "target",
        "site",
        "classification",
    )
    assert config.metric == "balanced_accuracy"
    values = {key: run(kit.ledger.get(key)) for key in ("_config_target_col", "_config_goal")}
    assert values == {"_config_target_col": "target", "_config_goal": "classification"}


def test_an_fe_tool_reports_its_shape_change(kit: KitServer) -> None:
    async def body(agent: FakeToolSession) -> None:
        result = await call(agent, "one_hot_encode", dataset="dataset", columns=["color"])
        assert not result.is_error, result.text
        change = parse(ShapeChange, result.structured_content)
        assert change is not None and change.primary
        assert change.previous_shape is not None
        assert (change.previous_shape.rows, change.previous_shape.cols) == (200, 6)
        assert change.shape.rows == 200 and change.shape.cols == 7

    with_visit(kit, "ds.feature_engineering", body)


def test_list_datasets_answers_the_engine_between_visits(kit: KitServer) -> None:
    # on_phase_start runs before the visit opens: list_datasets is unfenced.
    async def main() -> tuple[DatasetListing | None, PhaseStartResult]:
        async with sessions(kit, "ds.eda") as (tools, _agent):
            await seeded(tools)
            result = await tools.call(QualifiedTool(target=TARGET, tool="list_datasets"))
            start = (
                await DataSciencePack()
                .engine_policy()
                .on_phase_start(PhaseStartContext(RUN, "EDA", 0, None, (), tools))
            )
            return parse(DatasetListing, result.structured_content), start

    listing, start = run(main())
    assert listing is not None
    by_name = {d.name: (d.rows, d.cols) for d in listing.datasets}
    assert by_name == {"dataset": (200, 6), "sites": (3, 2)}
    text = " ".join(section.text for section in start.sections)
    assert "200" in text and "Predict the target" in text


def test_a_fit_runs_as_a_child_job_and_reports_its_score(kit: KitServer) -> None:
    async def body(agent: FakeToolSession) -> None:
        result = await call(
            agent,
            "fit_xgboost",
            dataset="dataset",
            target_col="target",
            params={"n_estimators": 20, "max_depth": 2},
        )
        assert not result.is_error, result.text
        report = parse(ScoreReport, result.structured_content)
        assert report is not None, result.structured_content
        assert report.target_metric == "balanced_accuracy"
        assert report.target_col == "target"
        assert "balanced_accuracy" in report.metrics
        assert "Test balanced_accuracy:" in result.text

    with_visit(kit, "ds.modeling.classification", body, close=True)
    # The child's writes were applied when the job completed.
    assert run(kit.ledger.get("_best_model_target_col")) == "target"
    assert run(kit.ledger.get("best_model")) is not None


def test_finalize_scores_best_model_between_visits(kit: KitServer) -> None:
    # finalize opens a visit of its own, so its calc_metrics is not fenced out.
    async def body(agent: FakeToolSession) -> None:
        fitted = await call(
            agent,
            "fit_xgboost",
            dataset="dataset",
            target_col="target",
            params={"n_estimators": 20, "max_depth": 2},
        )
        assert not fitted.is_error, fitted.text

    outcome = with_visit(
        kit, "ds.modeling.classification", body, close=True, finalize=TERMINAL_SUCCESS
    )
    assert outcome is not None
    metrics = outcome["metrics"]
    assert isinstance(metrics, dict) and "balanced_accuracy" in metrics
    assert not kit.fence.is_open


def test_a_search_job_result_carries_the_cv_holdout_line(kit: KitServer) -> None:
    # The tuning-cv-holdout-gap judge parses this line (1.6): it is in the
    # finished job's text, which get_job_status returns with the tool's name.
    seen: list[ToolResult] = []

    async def body(agent: FakeToolSession) -> None:
        seen.append(
            await call(
                agent,
                "grid_search",
                dataset="dataset",
                target_col="target",
                model_type="decision_tree",
            )
        )

    with_visit(kit, "ds.tuning.classification", body, group_col=None)
    (result,) = seen
    assert not result.is_error, result.text
    assert re.search(r"Test balanced_accuracy: [0-9.]+ \(CV mean: [0-9.]+\)", result.text)
    assert result.structured_content is not None
    assert "(CV mean:" in str(result.structured_content["message"])


def test_stack_models_on_a_resampled_split_returns_the_pack_refusal_code(
    kit: KitServer,
) -> None:
    # GOVERNOR's test_stack_resample_interaction state: resample wrote the
    # split and set _config_resampled, and two base models exist.
    frame = run(kit.ledger.get("dataset"))
    assert isinstance(frame, pd.DataFrame)
    numeric = frame[["x1", "x2", "target"]].copy()
    features = numeric[["x1", "x2"]]
    run(
        kit.ledger.put_many(
            {
                "dataset": numeric,
                "_config_resampled": {"method": "random_oversample", "source_dataset": "dataset"},
                "train_data": numeric.iloc[:150].copy(),
                "test_data": numeric.iloc[150:].copy(),
                "model_a": LogisticRegression().fit(features, numeric["target"]),
                "model_b": DecisionTreeClassifier(max_depth=2).fit(features, numeric["target"]),
            }
        )
    )
    seen: list[ToolResult] = []

    async def body(agent: FakeToolSession) -> None:
        seen.append(
            await call(
                agent,
                "stack_models",
                models=["model_a", "model_b"],
                dataset="dataset",
                target_col="target",
                cv=3,
            )
        )

    with_visit(kit, "ds.tuning.classification", body, group_col=None)
    (result,) = seen
    assert not result.is_error  # a refusal, not an error (it must not trip the error gate)
    assert result.refusal_code == REFUSAL_STACK_ON_RESAMPLED
    event = ToolCalled(
        run_id=RUN,
        origin=Origin.WORKER,
        occurred_at=NOW,
        phase="Tuning",
        visit=0,
        call_id="c",
        tool=f"{TARGET}/stack_models",
        structured_content=result.structured_content,
        refusal_code=result.refusal_code,
    )
    directive = apply_resample_rule(None, [event])
    assert directive is not None
    assert QualifiedTool(target=TARGET, tool="resample") in directive.forbidden_tools
