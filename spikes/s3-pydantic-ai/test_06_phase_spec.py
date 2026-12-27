"""S3: every PhaseSpec field in one end-to-end visit over the wire, with gates, job polling,
budgets and the finish tool's schema."""

from __future__ import annotations

from typing import Any

import pytest

from adapter import run_phase
from conftest import FINISH_SCHEMA, SECTIONS, make_spec
from fake_gateway import STATE, VALID_TOKEN, anthropic_reply, tool_use
from port import BaseGate, Budgets, Continue, GateDecision, Inject, ToolCall, ToolOutcome

pytestmark = pytest.mark.anyio


class ProgressGate(BaseGate):
    async def after_tool(self, call: ToolCall, outcome: ToolOutcome) -> GateDecision:
        metrics = (outcome.structured or {}).get("metrics")
        if metrics:
            return Inject(f"Scorecard: new best roc_auc={metrics['roc_auc']}.")
        return Continue()


async def test_one_visit_uses_every_phase_spec_field(gateway: Any) -> None:
    STATE.llm_script[:] = [
        anthropic_reply([tool_use("fit_realmlp", {"n_cv": 1})], stop_reason="tool_use"),
        anthropic_reply(
            [tool_use("signal_transition", {"trigger": "success", "reasoning": "beat target", "directive": None})],
            stop_reason="tool_use",
        ),
    ]
    spec = make_spec(gateway, budgets=Budgets(max_turns=5, max_tool_calls=5, max_cost_usd=1.0, deadline_s=30))
    outcome = await run_phase(spec, [ProgressGate()])

    # signal_transition is the structured output; its schema reaches the model unchanged.
    assert (outcome.exit_reason, outcome.trigger, outcome.reasoning) == ("signal", "success", "beat target")
    tools = {t["name"]: t for t in STATE.llm_requests[0]["body"]["tools"]}
    finish_schema = tools["signal_transition"]["input_schema"]
    assert finish_schema["properties"] == FINISH_SCHEMA["properties"]
    assert finish_schema["required"] == FINISH_SCHEMA["required"]

    # model tier -> model id from run configuration; base URL -> the LLM listener.
    assert STATE.llm_requests[0]["body"]["model"] == "claude-sonnet-5-6"

    # prompt sections -> instructions, unchanged.
    assert STATE.llm_requests[0]["body"]["system"][0]["text"] == "\n\n".join(s.text for s in SECTIONS)

    # MCP URL and phase token -> one authenticated session; the job was polled inside one call.
    assert all(r["headers"]["authorization"] == f"Bearer {VALID_TOKEN}" for r in STATE.mcp_requests)
    assert [n for n, _ in STATE.tool_calls].count("get_job_status") == 3
    assert [e.name for e in outcome.tool_events] == ["fit_realmlp"]

    # The gate read the job's structured result and injected a scorecard after the tool result.
    second = STATE.llm_requests[1]["body"]["messages"][-1]["content"]
    assert second[-1] == {"type": "text", "text": "Scorecard: new best roc_auc=0.912."}

    # Per-call usage and catalog cost for both calls.
    assert len(outcome.calls) == 2 and all(c.cost_usd for c in outcome.calls)
