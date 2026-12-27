"""S3 rows: MCP over streamable HTTP with an auth header, gateway denials, structured
content, and wrapping a tool call for job polling."""

from __future__ import annotations

from typing import Any

import pytest
from mcp.shared.exceptions import MCPError
from pydantic_ai.exceptions import ModelRetry
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.messages import ToolReturnPart

from adapter import RunState, build_agent, build_http_client, build_toolset, poll_jobs, run_phase
from conftest import call, finish, make_spec, scripted
from fake_gateway import DENIAL_CODE, STATE, VALID_TOKEN

pytestmark = pytest.mark.anyio


async def test_header_auth_reaches_every_mcp_request(gateway: Any) -> None:
    toolset = MCPToolset(f"{gateway.base_url}/mcp", headers={"Authorization": f"Bearer {VALID_TOKEN}"})
    async with toolset:
        names = {t.name for t in await toolset.list_tools()}
        assert {"get_stats", "fit_realmlp", "get_job_status"} <= names
        assert await toolset.direct_call_tool("get_stats", {"dataset": "train"}) == (
            "train: 100 rows x 10 columns, 0 nulls"
        )
    assert STATE.mcp_requests, "the toolset made no requests"
    assert all(r["headers"]["authorization"] == f"Bearer {VALID_TOKEN}" for r in STATE.mcp_requests)


async def test_shared_httpx2_client_carries_the_token(gateway: Any) -> None:
    """`headers` and `http_client` are exclusive, so the token goes on the shared client."""
    spec = make_spec(gateway)
    client = build_http_client(spec)
    async with build_toolset(spec, client) as toolset:
        await toolset.list_tools()
    await client.aclose()
    assert all(r["headers"]["authorization"] == f"Bearer {VALID_TOKEN}" for r in STATE.mcp_requests)


async def test_wrong_token_fails_at_connect(gateway: Any) -> None:
    toolset = MCPToolset(f"{gateway.base_url}/mcp", headers={"Authorization": "Bearer wrong"})
    with pytest.raises(MCPError):
        async with toolset:
            pass


async def test_per_run_headers_function(gateway: Any) -> None:
    """A headers function of the run context gives each run its own session and token."""
    toolset: MCPToolset[RunState] = MCPToolset(
        f"{gateway.base_url}/mcp",
        headers=lambda ctx: {"Authorization": f"Bearer {ctx.deps.spec.phase_token}"},
    )
    spec = make_spec(gateway)
    agent = build_agent(spec, [], model=scripted([call("get_stats", dataset="train")], [finish()]), toolset=toolset)
    result = await agent.run(spec.user_prompt, deps=RunState(spec=spec))
    assert result.output["trigger"] == "success"
    assert all(r["headers"]["authorization"] == f"Bearer {VALID_TOKEN}" for r in STATE.mcp_requests)


async def test_structured_content_replaces_text_for_the_model(gateway: Any) -> None:
    """Finding: when a result has structured content and only text blocks, Pydantic AI gives the
    model the structured content, not the text. The reference runtime gives it the text."""
    spec = make_spec(gateway)
    model = scripted([call("drop_columns", columns=["a", "b"])], [finish()])
    outcome = await run_phase(spec, [], model=model)
    assert outcome.trigger == "success"
    returns = [
        p for m, _ in model.seen for msg in m for p in getattr(msg, "parts", []) if isinstance(p, ToolReturnPart)
    ]
    assert returns[0].content == {"shape": [100, 8], "refusal": None}
    assert "Dropped 2 columns" not in str(returns[0].content)


async def test_raw_403_loses_its_status_in_the_mcp_client(gateway: Any) -> None:
    """Finding: the MCP SDK keeps a JSON-RPC error body's code at 403, but a non-JSON-RPC body
    becomes a generic INTERNAL_ERROR with no status. The engine's typed 403 needs one or the other."""
    toolset = MCPToolset(f"{gateway.base_url}/mcp", headers={"Authorization": f"Bearer {VALID_TOKEN}"})
    async with toolset:
        with pytest.raises(ModelRetry) as with_body:
            await toolset.direct_call_tool("train_final_model", {})
        with pytest.raises(ModelRetry) as opaque:
            await toolset.direct_call_tool("optuna_search", {})
    coded = with_body.value.__cause__
    assert isinstance(coded, MCPError) and coded.code == DENIAL_CODE
    generic = opaque.value.__cause__
    assert isinstance(generic, MCPError) and generic.code == -32603
    assert str(generic) == "Server returned an error response"


@pytest.mark.parametrize("shared_client", [False, True])
@pytest.mark.parametrize("tool", ["train_final_model", "optuna_search"])
async def test_gateway_denial_is_detected_and_explained(gateway: Any, tool: str, shared_client: bool) -> None:
    """The wrapper detects a denial by JSON-RPC code, or by the 403 an httpx2 response hook saw,
    also when the caller supplies the HTTP client."""
    spec = make_spec(gateway)
    model = scripted([call(tool)], [finish()])
    client = build_http_client(spec) if shared_client else None
    outcome = await run_phase(spec, [], model=model, http_client=client)
    if client is not None:
        await client.aclose()
    assert outcome.trigger == "success"
    assert [e.denied for e in outcome.tool_events if e.name == tool] == [True]
    assert tool not in [name for name, _ in STATE.tool_calls], "the gateway must stop it"
    retry_text = str(model.seen[1][0][-1].parts[0].content)
    assert f"denied {tool}" in retry_text


async def test_job_handles_are_polled_inside_one_tool_call(gateway: Any) -> None:
    """process_tool_call wraps the call: the model sees the final result, polls cost no model
    turns and do not count as tool calls in RunUsage."""
    spec = make_spec(gateway)
    client = build_http_client(spec)
    toolset = build_toolset(spec, client)
    assert toolset.process_tool_call is poll_jobs
    model = scripted([call("fit_realmlp", n_cv=1)], [finish()])
    agent = build_agent(spec, [], model=model, toolset=toolset)
    state = RunState(spec=spec)
    result = await agent.run(spec.user_prompt, deps=state)
    await client.aclose()

    polls = [name for name, _ in STATE.tool_calls if name == "get_job_status"]
    assert len(polls) == 3 and state.polls == 3
    assert result.usage.tool_calls == 1, "only the model-issued call counts"
    assert result.usage.requests == 2, "polling cost no model turns"
    tool_return = next(
        p for m in result.all_messages() for p in getattr(m, "parts", []) if isinstance(p, ToolReturnPart)
    )
    assert tool_return.content == {"message": "RealMLP fit: roc_auc=0.912", "metrics": {"roc_auc": 0.912}}
