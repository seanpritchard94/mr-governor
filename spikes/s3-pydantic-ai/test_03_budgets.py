"""S3 rows: usage limits (turns, tool calls, cost), the visit deadline, cancellation from the
engine, and per-call usage."""

from __future__ import annotations

import time
from typing import Any

import anyio
import pytest
from pydantic_ai import CancellationToken
from pydantic_ai.exceptions import RunCancelled
from pydantic_ai.messages import ModelResponse
from pydantic_ai.usage import RequestUsage

from adapter import RunState, build_agent, build_http_client, build_toolset, run_phase
from conftest import call, finish, make_spec, scripted
from port import Budgets

pytestmark = pytest.mark.anyio


def busy(n: int) -> list[Any]:
    return [[call("get_stats", dataset=f"d{i}")] for i in range(n)]


async def test_turn_budget(gateway: Any) -> None:
    spec = make_spec(gateway, budgets=Budgets(max_turns=3))
    outcome = await run_phase(spec, [], model=scripted(*busy(10)))
    assert outcome.exit_reason == "budget"
    assert "request_limit of 3" in (outcome.budget_exhausted or "")
    assert len(outcome.calls) == 3


async def test_tool_call_budget(gateway: Any) -> None:
    spec = make_spec(gateway, budgets=Budgets(max_tool_calls=2))
    outcome = await run_phase(spec, [], model=scripted(*busy(10)))
    assert outcome.exit_reason == "budget"
    assert "tool_calls_limit of 2" in (outcome.budget_exhausted or "")
    assert len(outcome.tool_events) == 2


async def test_cost_budget_binds_on_catalog_cost(gateway: Any) -> None:
    """after_model_request writes the catalog's price into response.usage.cost, so
    UsageLimits.cost_limit binds even for a gateway model genai-prices does not know."""
    usage = RequestUsage(input_tokens=100_000, output_tokens=2_000)  # $0.33 a call at $3/$15 per Mtok
    spec = make_spec(gateway, budgets=Budgets(max_cost_usd=1.0))
    outcome = await run_phase(spec, [], model=scripted(*busy(10), usage=usage))
    assert outcome.exit_reason == "budget"
    assert "cost_limit" in (outcome.budget_exhausted or "")
    assert [c.cost_usd for c in outcome.calls] == [pytest.approx(0.33)] * 4, "stops after the call that crosses $1"


async def test_deadline(gateway: Any) -> None:
    def slow(messages: Any, info: Any) -> list[Any]:
        time.sleep(0.3)  # FunctionModel runs sync functions in a thread
        return [call("get_stats", dataset="x")]

    spec = make_spec(gateway, budgets=Budgets(deadline_s=0.5))
    started = time.monotonic()
    outcome = await run_phase(spec, [], model=scripted(*([slow] * 10)))
    assert outcome.exit_reason == "deadline"
    assert time.monotonic() - started < 2


async def test_engine_cancel_with_a_token(gateway: Any) -> None:
    """DELETE /phase-runs/{id} maps to a CancellationToken handed to agent.run."""
    spec = make_spec(gateway)
    client = build_http_client(spec)
    token = CancellationToken()

    def slow(messages: Any, info: Any) -> list[Any]:
        time.sleep(0.2)
        return [call("get_stats", dataset="x")]

    agent = build_agent(spec, [], model=scripted(*([slow] * 20)), toolset=build_toolset(spec, client))
    state = RunState(spec=spec)

    async def cancel_soon() -> None:
        await anyio.sleep(0.5)
        token.cancel()

    cancelled: RunCancelled | None = None
    async with anyio.create_task_group() as tg:
        tg.start_soon(cancel_soon)
        try:
            await agent.run(spec.user_prompt, deps=state, cancellation_token=token)
        except RunCancelled as exc:
            cancelled = exc
    await client.aclose()
    assert cancelled is not None
    assert cancelled.usage.requests >= 2, "usage so far survives the cancel"
    assert len(cancelled.all_messages()) >= 3, "and so does the history"


async def test_per_call_usage_is_on_every_response(gateway: Any) -> None:
    spec = make_spec(gateway)
    client = build_http_client(spec)
    usages = iter(
        [
            RequestUsage(input_tokens=1200, output_tokens=80, cache_read_tokens=1000),
            RequestUsage(input_tokens=1500, output_tokens=40, cache_write_tokens=300),
        ]
    )

    def step(parts: list[Any]) -> Any:
        return lambda m, i: ModelResponse(parts=parts, usage=next(usages), model_name="claude-sonnet-5-6")

    agent = build_agent(
        spec,
        [],
        model=scripted(step([call("get_stats", dataset="x")]), step([finish()])),
        toolset=build_toolset(spec, client),
    )
    state = RunState(spec=spec)
    result = await agent.run(spec.user_prompt, deps=state)
    await client.aclose()
    responses = [m for m in result.all_messages() if isinstance(m, ModelResponse)]
    assert [r.usage.cache_read_tokens for r in responses] == [1000, 0]
    assert [r.usage.cache_write_tokens for r in responses] == [0, 300]
    assert [c.input_tokens for c in state.calls] == [1200, 1500]
    assert result.usage.input_tokens == 2700
    assert all(c.cost_usd is not None for c in state.calls)
