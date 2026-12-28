"""``PydanticAIRuntime`` against the ``AgentRuntime`` contract.

The model is Pydantic AI's ``FunctionModel``, scripted to call the
contract's tool and then finish; the session is the core's stub. The
contract's model id is not in the default catalog, so the runtime gets a
catalog that prices it.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from decimal import Decimal

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models import Model
from pydantic_ai.models.function import AgentInfo, FunctionModel

from governor_core.events import EventBus
from governor_core.model_catalog import ModelCatalog, ModelEntry, ModelPrice
from governor_core.ports.runtime import AgentRuntime, PhaseSpec
from governor_core.ports.tools import StubToolSession, ToolSession
from governor_runtime_pydantic_ai import PydanticAIRuntime
from governor_testkit.contracts.runtime import AgentRuntimeContract, contract_spec
from governor_testkit.contracts.tools import stub_results

CATALOG = ModelCatalog(
    as_of="2026-12-27",
    source="contract test",
    models=(
        ModelEntry(
            id=contract_spec().model,
            provider="contract",
            price=ModelPrice(input=Decimal(1), output=Decimal(2)),
        ),
    ),
)


def _script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len([m for m in messages if isinstance(m, ModelResponse)]) == 0:
        return ModelResponse(parts=[ToolCallPart("contract__echo", {"text": "hello"})])
    return ModelResponse(parts=[ToolCallPart("signal_transition", {"trigger": "success"})])


@asynccontextmanager
async def _model(spec: PhaseSpec, entry: ModelEntry) -> AsyncIterator[Model]:
    yield FunctionModel(_script, model_name=entry.id)


@asynccontextmanager
async def _stub_session(spec: PhaseSpec) -> AsyncIterator[ToolSession]:
    yield StubToolSession(stub_results())


class TestPydanticAIRuntime(AgentRuntimeContract):
    @pytest.fixture
    def runtime(self) -> AgentRuntime:
        return PydanticAIRuntime(_model, _stub_session, EventBus(), catalog=CATALOG)
