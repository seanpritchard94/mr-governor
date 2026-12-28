"""ScriptedRuntime replays each phase's visits in order on the runtime it wraps."""

import asyncio
import urllib.request

import pytest
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import PlainTextResponse
from starlette.routing import Route

from governor_core.hooks import PhaseHooks, RuntimeCapability
from governor_core.ports.model import ModelClient, ModelRequest
from governor_core.ports.runtime import PhaseOutcome, PhaseSpec
from governor_core.types.messages import Message, Role
from governor_testkit.contracts.runtime import contract_spec
from governor_testkit.gateway.http import serve_asgi
from governor_testkit.scripted_llm import FINISH_TOOL, ScriptError, finish
from governor_testkit.scripted_runtime import ScriptedRuntime, ScriptedVisit, VisitScripts


class FinishingRuntime:
    """Asks its model once and ends the visit with the trigger the model's finish call names."""

    capabilities = frozenset(RuntimeCapability)

    def __init__(self, model: ModelClient) -> None:
        self._model = model

    async def run_phase(self, spec: PhaseSpec, hooks: PhaseHooks) -> PhaseOutcome:
        response = await self._model.complete(
            ModelRequest(
                model=spec.model,
                messages=(Message(role=Role.USER, content=spec.system),),
                tools=(spec.finish_tool,),
                max_tokens=10,
            )
        )
        (done,) = response.message.tool_calls
        assert done.name == FINISH_TOOL
        trigger = done.arguments["trigger"]
        assert isinstance(trigger, str)
        return PhaseOutcome(trigger=trigger)


def spec(phase: str, visit: int = 0) -> PhaseSpec:
    return contract_spec().model_copy(update={"phase": phase, "visit": visit})


def test_each_phase_gets_its_own_scripts_in_order() -> None:
    scripts = VisitScripts(
        [
            ScriptedVisit("Contract", (finish("data_issue"),)),
            ScriptedVisit("Other", (finish("success"),)),
            ScriptedVisit("Contract", (finish("success"),)),
        ]
    )
    runtime = ScriptedRuntime(scripts, FinishingRuntime)
    hooks = PhaseHooks(())

    first = asyncio.run(runtime.run_phase(spec("Contract"), hooks))
    second = asyncio.run(runtime.run_phase(spec("Contract", 1), hooks))
    assert (first.trigger, second.trigger) == ("data_issue", "success")
    assert scripts.phases() == ["Contract", "Contract"]
    assert scripts.remaining() == {"Other": 1}
    assert [entry.unused for entry in scripts.log] == [0, 0]
    assert all(len(entry.requests) == 1 for entry in scripts.log)
    assert runtime.capabilities == frozenset(RuntimeCapability)


def test_a_visit_with_no_script_left_fails_loudly() -> None:
    runtime = ScriptedRuntime(VisitScripts([]), FinishingRuntime)
    with pytest.raises(ScriptError, match="'Contract' was entered 1 time"):
        asyncio.run(runtime.run_phase(spec("Contract"), PhaseHooks(())))


def test_serve_asgi_serves_an_app_on_a_free_port() -> None:
    async def ping(request: Request) -> PlainTextResponse:
        return PlainTextResponse("pong")

    app = Starlette(routes=[Route("/ping", ping)])
    with serve_asgi(app, name="ping app") as url, urllib.request.urlopen(f"{url}/ping") as response:
        assert response.read() == b"pong"
