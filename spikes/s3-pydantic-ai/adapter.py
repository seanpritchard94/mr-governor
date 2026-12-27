"""A throwaway Pydantic AI runtime adapter for spike S3.

It maps the sketch port in `port.py` onto Pydantic AI 2.84:

* `PhaseHooks` (a chain of `PhaseGate`s) becomes one capability, `GateCapability`,
  using `before_model_request`, `after_model_request`, `before_tool_execute`,
  `after_tool_execute` and, for the finish tool, `before_output_validate`.
* `Inject` becomes `RunContext.enqueue(...)`; `Exit` becomes `RunContext.cancel()`
  with the decision kept in the run's deps, so the adapter can turn the
  `RunCancelled` into a `PhaseOutcome`.
* Job polling wraps MCP tool calls with `MCPToolset(process_tool_call=...)`.
* Budgets become `UsageLimits` plus the run's `timeout`.
* Cost per call comes from our own catalog, written into `response.usage.cost` in
  `after_model_request`, so `UsageLimits.cost_limit` binds on it.
* Trace context goes out on every HTTP request through an `httpx2` request hook that
  calls the OpenTelemetry propagator, on one client shared by the model provider and
  the MCP toolset.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

import anyio
import httpx2
from anthropic import AsyncAnthropic
from mcp.shared.exceptions import MCPError
from opentelemetry import context as otel_context
from opentelemetry import propagate
from pydantic_ai import Agent, RunContext, StructuredDict, ToolOutput
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import (
    ModelAPIError,
    ModelRetry,
    RunCancelled,
    RunTimedOut,
    SkipModelRequest,
    SkipToolExecution,
    UnexpectedModelBehavior,
    UsageLimitExceeded,
)
from pydantic_ai.mcp import CallToolFunc, MCPToolset
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturn
from pydantic_ai.models import Model, ModelRequestContext
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.usage import UsageLimits

from port import (
    CallUsage,
    Continue,
    Exit,
    GateDecision,
    Inject,
    ModelTurn,
    PhaseGate,
    PhaseOutcome,
    PhaseSpec,
    ToolCall,
    ToolEvent,
    ToolOutcome,
)

# A stand-in for the model catalog (architecture 7.4), the only price list: USD per million tokens.
CATALOG_PRICES: dict[str, dict[str, Decimal]] = {
    "claude-sonnet-5-6": {
        "input": Decimal("3"),
        "output": Decimal("15"),
        "cache_read": Decimal("0.3"),
        "cache_write": Decimal("3.75"),
    },
}
TIER_TO_MODEL = {"standard": "claude-sonnet-5-6"}
JOB_STATUS_TOOL = "get_job_status"
DENIAL_CODE = -32001  # whatever JSON-RPC code agentgateway uses for a denial (spike S1)
POLL_INTERVALS_S = (0.01, 0.02, 0.05)
GATE_RETRY_HEADROOM = 20


@dataclass
class RunState:
    """Per-visit state, passed as the run's deps so every hook can reach it."""

    spec: PhaseSpec
    denials: DenialRecorder = field(default_factory=lambda: DenialRecorder())
    exit: Exit | None = None
    calls: list[CallUsage] = field(default_factory=list)
    tool_events: list[ToolEvent] = field(default_factory=list)
    polls: int = 0
    # Sections a before_tool gate injected, held until that call's result is in (keyed by call id).
    pending: dict[str, str] = field(default_factory=dict)
    gates: list[PhaseGate] = field(default_factory=list)


def catalog_cost(model: str | None, response: ModelResponse) -> Decimal | None:
    prices = CATALOG_PRICES.get(model or "")
    if prices is None:
        return None
    u = response.usage
    uncached_input = u.input_tokens - u.cache_read_tokens - u.cache_write_tokens
    per_token = Decimal(1_000_000)
    return (
        Decimal(uncached_input) * prices["input"]
        + Decimal(u.cache_read_tokens) * prices["cache_read"]
        + Decimal(u.cache_write_tokens) * prices["cache_write"]
        + Decimal(u.output_tokens) * prices["output"]
    ) / per_token


def response_model(ctx: RunContext[RunState]) -> str:
    return ctx.model.model_name


def outcome_from_result(result: Any) -> ToolOutcome:
    """Turn what Pydantic AI hands `after_tool_execute` into what gates read."""
    # `get_mcp_tool_result_metadata(result)` would also give the result's `_meta`, if the kit used it.
    value = result.return_value if isinstance(result, ToolReturn) else result
    if isinstance(value, dict):
        return ToolOutcome(structured=value, text=None)
    return ToolOutcome(structured=None, text=str(value))


async def run_chain(ctx: RunContext[RunState], ask: Callable[[PhaseGate], Awaitable[GateDecision]]) -> str | None:
    """Ask the run's gates in order. The first Exit ends the chain (later gates are not asked, as
    in governor_core.hooks); otherwise returns the joined injected messages, if any."""
    injected: list[str] = []
    for gate in ctx.deps.gates:
        decision = await ask(gate)
        if isinstance(decision, Exit):
            ctx.deps.exit = decision
            ctx.cancel()
            return None
        if isinstance(decision, Inject):
            injected.append(decision.message)
    return "\n\n".join(injected) or None


async def tool_failed(ctx: RunContext[RunState], name: str, args: dict[str, Any], error: str, denied: bool) -> None:
    """Run after_tool for a call that ends in a retry. MCPToolset turns an isError result into
    ModelRetry, and Pydantic AI then skips after_tool_execute and on_tool_execute_error."""
    ctx.deps.tool_events.append(ToolEvent(name=name, args=args, refusal=None, is_error=True, denied=denied))
    outcome = ToolOutcome(structured=None, text=error, is_error=True)
    view = ToolCall(name=name, args=dict(args))
    after = await run_chain(ctx, lambda g: g.after_tool(view, outcome))
    # Same order as the success path: this call's held before_tool sections first.
    held = ctx.deps.pending.pop(ctx.tool_call_id, None) if ctx.tool_call_id else None
    message = "\n\n".join(m for m in (held, after) if m)
    if message:
        ctx.enqueue(message)


class GateCapability(AbstractCapability[RunState]):
    """Runs the `PhaseGate` chain at Pydantic AI's hook points."""

    def __init__(self, finish_tool_name: str) -> None:
        # The gates live on the run's deps (RunState.gates), the one place every hook, and the
        # call wrapper's error path, read them from.
        self.finish_tool_name = finish_tool_name

    # before_model / after_model ---------------------------------------------------------

    async def before_model_request(
        self, ctx: RunContext[RunState], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        # Injections held from a before_tool whose call ended in a retry (a denial, a failed job)
        # never reached after_tool; they still go before this model call.
        for held in ctx.deps.pending.values():
            ctx.enqueue(held)
        ctx.deps.pending.clear()
        turn = ModelTurn(turn=ctx.run_step)
        message = await run_chain(ctx, lambda g: g.before_model(turn))
        if ctx.deps.exit is not None:
            # From before_model the call is not made (governor_core.hooks): answer it with an empty
            # response instead; the cancellation then ends the run before anything acts on it.
            raise SkipModelRequest(ModelResponse(parts=[TextPart("")], model_name=response_model(ctx)))
        if message:
            ctx.enqueue(message)  # lands in the request being prepared
        return request_context

    async def after_model_request(
        self,
        ctx: RunContext[RunState],
        *,
        request_context: ModelRequestContext,
        response: ModelResponse,
    ) -> ModelResponse:
        cost = catalog_cost(response.model_name, response)
        if cost is not None:
            response.usage.cost = cost
        u = response.usage
        ctx.deps.calls.append(
            CallUsage(
                model=response.model_name,
                input_tokens=u.input_tokens,
                output_tokens=u.output_tokens,
                cache_read_tokens=u.cache_read_tokens,
                cache_write_tokens=u.cache_write_tokens,
                cost_usd=float(cost) if cost is not None else None,
            )
        )
        turn = ModelTurn(
            turn=ctx.run_step,
            tool_calls=[p.tool_name for p in response.parts if isinstance(p, ToolCallPart)],
            text="".join(p.content for p in response.parts if isinstance(p, TextPart)),
        )
        message = await run_chain(ctx, lambda g: g.after_model(turn))
        if message:
            ctx.enqueue(message)
        return response

    # before_tool / after_tool -------------------------------------------------------------

    async def before_tool_execute(
        self,
        ctx: RunContext[RunState],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
    ) -> dict[str, Any]:
        view = ToolCall(name=call.tool_name, args=dict(args))
        message = await run_chain(ctx, lambda g: g.before_tool(view))
        if ctx.deps.exit is not None:
            # The run is cancelled at the next await; don't run the tool.
            raise SkipToolExecution("phase ended by a gate")
        if message:
            # Inject from before_tool does not skip the call (governor_core.hooks): hold the
            # sections and add them after this call's result.
            ctx.deps.pending[call.tool_call_id] = message
        return args

    async def after_tool_execute(
        self,
        ctx: RunContext[RunState],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
        result: Any,
    ) -> Any:
        outcome = outcome_from_result(result)
        refusal = (outcome.structured or {}).get("refusal")
        ctx.deps.tool_events.append(ToolEvent(name=call.tool_name, args=dict(args), refusal=refusal, is_error=False))
        view = ToolCall(name=call.tool_name, args=dict(args))
        after = await run_chain(ctx, lambda g: g.after_tool(view, outcome))
        message = "\n\n".join(m for m in (ctx.deps.pending.pop(call.tool_call_id, None), after) if m)
        if message:
            ctx.enqueue(message)  # goes right after this call's tool return, as GOVERNOR does
        return result

    async def on_tool_execute_error(
        self,
        ctx: RunContext[RunState],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
        error: Exception,
    ) -> Any:
        ctx.deps.tool_events.append(ToolEvent(name=call.tool_name, args=dict(args), refusal=None, is_error=True))
        held = ctx.deps.pending.pop(call.tool_call_id, None)
        if held:
            ctx.enqueue(held)
        raise error

    # The finish tool is an output tool in Pydantic AI, so before_tool for it runs here.

    async def before_output_validate(self, ctx: RunContext[RunState], *, output_context: Any, output: Any) -> Any:
        if output_context.tool_call is None or output_context.tool_call.tool_name != self.finish_tool_name:
            return output
        args = output if isinstance(output, dict) else output_context.tool_call.args_as_dict()
        view = ToolCall(name=self.finish_tool_name, args=dict(args))
        message = await run_chain(ctx, lambda g: g.before_tool(view))
        if ctx.deps.exit is not None:
            return output  # the cancellation ends the run; run_phase reports the gate's exit
        # The frozen hooks give a gate no way to refuse a call, so the runtime itself rejects a
        # trigger outside the phase's set (GOVERNOR's invalid-trigger gate keeps only its count).
        allowed = ctx.deps.spec.finish_tool_schema["properties"]["trigger"].get("enum")
        if allowed and args.get("trigger") not in allowed:
            if message:
                ctx.enqueue(message)  # the gate's sections still precede the next model call
            raise ModelRetry(f"signal_transition rejected: '{args.get('trigger')}' is not valid here ({allowed}).")
        if message:
            ctx.enqueue(message)  # an Inject here has no next model call; kept only for symmetry
        return output


class DenialRecorder:
    """An httpx2 response hook that notes which tools/call requests the gateway answered with 403.

    Needed because the MCP SDK (2.4) turns a non-JSON-RPC error body into a generic
    INTERNAL_ERROR ("Server returned an error response") and drops the HTTP status.
    """

    def __init__(self) -> None:
        self.denied: list[str] = []

    async def __call__(self, response: httpx2.Response) -> None:
        if response.status_code != 403 or response.request.method != "POST":
            return
        try:
            rpc = json.loads(response.request.content or b"{}")
        except ValueError, httpx2.RequestNotRead:
            return
        if isinstance(rpc, dict) and rpc.get("method") == "tools/call":
            self.denied.append(str(rpc.get("params", {}).get("name")))


def _mcp_error(exc: BaseException) -> MCPError | None:
    seen: set[int] = set()
    stack: list[BaseException | None] = [exc]
    while stack:
        e = stack.pop()
        if e is None or id(e) in seen:
            continue
        seen.add(id(e))
        if isinstance(e, MCPError):
            return e
        stack.extend((e.__cause__, e.__context__))
    return None


async def poll_jobs(ctx: RunContext[RunState], call_tool: CallToolFunc, name: str, args: dict[str, Any]) -> Any:
    """Wrap every MCP tool call: resolve job handles by polling, so polls cost no model turns."""
    try:
        result = await call_tool(name, args)
    except ModelRetry as exc:
        mcp_error = _mcp_error(exc)
        by_code = mcp_error is not None and mcp_error.code == DENIAL_CODE
        by_status = name in ctx.deps.denials.denied
        if by_code or by_status:
            reason = f"The gateway denied {name}: it is outside this phase's role."
            await tool_failed(ctx, name, args, reason, denied=True)
            raise ModelRetry(reason) from exc
        await tool_failed(ctx, name, args, str(exc), denied=False)
        raise
    value = result.return_value if isinstance(result, ToolReturn) else result
    if name == JOB_STATUS_TOOL or not (isinstance(value, dict) and "job_id" in value):
        return result
    job_id = value["job_id"]
    i = 0
    while True:
        await anyio.sleep(POLL_INTERVALS_S[min(i, len(POLL_INTERVALS_S) - 1)])
        i += 1
        ctx.deps.polls += 1
        try:
            status = await call_tool(JOB_STATUS_TOOL, {"job_id": job_id})
        except ModelRetry as exc:
            reason = f"{name}: polling job {job_id} failed: {exc}"
            await tool_failed(ctx, name, args, reason, denied=False)
            raise ModelRetry(reason) from exc
        status_value = status.return_value if isinstance(status, ToolReturn) else status
        if not isinstance(status_value, dict):
            status_value = {"status": "failed", "error": f"unexpected job status {status_value!r}"}
        if status_value.get("status") == "completed":
            return status_value["result"]
        if status_value.get("status") == "failed":
            reason = f"{name} failed: {status_value.get('error')}"
            await tool_failed(ctx, name, args, reason, denied=False)
            raise ModelRetry(reason)


class TracePropagation:
    """An httpx2 request hook that writes the current OTel context into each request."""

    async def __call__(self, request: httpx2.Request) -> None:
        carrier: dict[str, str] = {}
        propagate.inject(carrier)
        request.headers.update(carrier)


def build_http_client(spec: PhaseSpec, denials: DenialRecorder | None = None) -> httpx2.AsyncClient:
    return httpx2.AsyncClient(
        headers={"Authorization": f"Bearer {spec.phase_token}"},
        event_hooks={"request": [TracePropagation()], "response": [denials or DenialRecorder()]},
        timeout=30,
    )


def build_model(spec: PhaseSpec, http_client: httpx2.AsyncClient) -> Model:
    # The phase token goes out as `Authorization: Bearer`, which the gateway's JWT check reads.
    # The SDK retries 408, 409, 429 and 5xx twice by default; LLM retries belong to the gateway.
    client = AsyncAnthropic(
        base_url=spec.llm_base_url, auth_token=spec.phase_token, http_client=http_client, max_retries=0
    )
    return AnthropicModel(TIER_TO_MODEL[spec.model_tier], provider=AnthropicProvider(anthropic_client=client))


def build_toolset(spec: PhaseSpec, http_client: httpx2.AsyncClient) -> MCPToolset[RunState]:
    return MCPToolset(spec.mcp_url, http_client=http_client, process_tool_call=poll_jobs, max_retries=3)


def build_agent(
    spec: PhaseSpec,
    *,
    model: Model,
    toolset: MCPToolset[RunState],
) -> Agent[RunState, dict[str, Any]]:
    finish = StructuredDict(spec.finish_tool_schema, name=spec.finish_tool_name)
    return Agent(
        model,
        deps_type=RunState,
        # Pydantic AI's own retry budgets (default 1 output retry) must sit above the gates' limits,
        # or a text-only answer ends the run before the silence gate can decide.
        retries={"tools": GATE_RETRY_HEADROOM, "output": GATE_RETRY_HEADROOM},
        output_type=ToolOutput(finish, name=spec.finish_tool_name, max_retries=GATE_RETRY_HEADROOM),
        instructions=[s.text for s in spec.system_sections],
        toolsets=[toolset],
        capabilities=[GateCapability(spec.finish_tool_name)],
    )


def usage_limits(spec: PhaseSpec) -> UsageLimits:
    b = spec.budgets
    return UsageLimits(
        request_limit=b.max_turns,
        tool_calls_limit=b.max_tool_calls,
        cost_limit=Decimal(str(b.max_cost_usd)) if b.max_cost_usd is not None else None,
    )


async def run_phase(
    spec: PhaseSpec,
    gates: list[PhaseGate],
    *,
    model: Model | None = None,
    http_client: httpx2.AsyncClient | None = None,
) -> PhaseOutcome:
    """`AgentRuntime.run_phase` for Pydantic AI."""
    state = RunState(spec=spec, gates=list(gates))
    client = http_client or build_http_client(spec, state.denials)
    if http_client is not None:
        # A shared client still needs this visit's denial recorder on its responses.
        hooks = client.event_hooks
        client.event_hooks = {**hooks, "response": [*hooks.get("response", []), state.denials]}
    model = model or build_model(spec, client)
    toolset = build_toolset(spec, client)
    agent = build_agent(spec, model=model, toolset=toolset)

    # Run under the engine's phase span: extract the W3C carrier from the spec.
    token = otel_context.attach(propagate.extract(spec.span_context))
    try:
        try:
            result = await agent.run(
                spec.user_prompt,
                deps=state,
                usage_limits=usage_limits(spec),
                timeout=spec.budgets.deadline_s,
            )
        except RunTimedOut:
            return PhaseOutcome("deadline", None, None, "deadline passed", state.calls, state.tool_events, "deadline")
        except RunCancelled:
            if state.exit is None:
                return PhaseOutcome("cancelled", None, None, "cancelled", state.calls, state.tool_events)
            e = state.exit
            return PhaseOutcome("gate", e.trigger, e.directive, e.reasoning, state.calls, state.tool_events)
        except UsageLimitExceeded as exc:
            return PhaseOutcome("budget", None, None, str(exc), state.calls, state.tool_events, str(exc))
        except UnexpectedModelBehavior as exc:
            # Pydantic AI's own retry budget ran out (OutputRetriesExceeded, ToolRetriesExceeded).
            return PhaseOutcome("budget", None, None, str(exc), state.calls, state.tool_events, type(exc).__name__)
        except ModelAPIError as exc:
            # The LLM listener failed the call (after the gateway's own retries): end the visit, no retry here.
            return PhaseOutcome("model_error", None, None, str(exc), state.calls, state.tool_events)
    finally:
        otel_context.detach(token)
        if http_client is None:
            await client.aclose()
        else:
            client.event_hooks = hooks
    out = result.output
    return PhaseOutcome(
        "signal", out.get("trigger"), out.get("directive"), out.get("reasoning", ""), state.calls, state.tool_events
    )


__all__ = ["Continue", "Exit", "Inject", "RunState", "build_agent", "run_phase"]
