"""``PydanticAIRuntime`` against the ``AgentRuntime`` contract.

The contract's scripted ``ModelClient`` drives Pydantic AI's loop through
:func:`~governor_runtime_pydantic_ai.client_models`, so both runtimes run the
same scripts. The contract's model id is not in the default catalog, so the
runtime gets a catalog that prices it.
"""

from decimal import Decimal

import pytest

from governor_core.events import EventBus
from governor_core.model_catalog import ModelCatalog, ModelEntry, ModelPrice
from governor_core.ports.model import ModelClient
from governor_core.ports.runtime import AgentRuntime
from governor_runtime_pydantic_ai import PydanticAIRuntime, client_models
from governor_testkit.contracts.runtime import (
    AgentLoopContract,
    RuntimeFactory,
    SessionOpener,
    contract_spec,
)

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


def _pydantic_ai(model: ModelClient, open_session: SessionOpener, bus: EventBus) -> AgentRuntime:
    return PydanticAIRuntime(client_models(model), open_session, bus, catalog=CATALOG)


class TestPydanticAIRuntime(AgentLoopContract):
    @pytest.fixture
    def build_runtime(self) -> RuntimeFactory:
        return _pydantic_ai
