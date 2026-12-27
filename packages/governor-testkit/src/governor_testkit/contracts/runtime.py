"""The ``AgentRuntime`` contract.

The ``runtime`` fixture is a runtime that can run :func:`contract_spec`'s
visit to an end. For the reference runtime and Pydantic AI (plan 1.5, 7.1)
that means a scripted model and the fake gateway; the contract checks only
what the engine relies on: a valid ``PhaseOutcome`` whose trigger is one the
phase declares, and declared capabilities.
"""

from __future__ import annotations

import pytest
from pydantic import HttpUrl, SecretStr

from governor_core.hooks import PhaseHooks, RuntimeCapability
from governor_core.ports.runtime import AgentRuntime, PhaseOutcome, PhaseSpec
from governor_core.types.messages import Section, Source
from governor_core.types.tools import ToolSpec
from governor_testkit.contracts._support import run
from governor_testkit.scripted_llm import FINISH_TOOL

__all__ = ["CONTRACT_TRIGGERS", "AgentRuntimeContract", "contract_spec"]

CONTRACT_TRIGGERS = ("success", "data_issue")


def contract_spec() -> PhaseSpec:
    """One phase visit, with no budgets and no deadline."""
    return PhaseSpec(
        run_id="contract-run",
        phase="Contract",
        visit=0,
        system=(Section(text="Finish the phase.", source=Source.INSTRUCTION),),
        mcp_url=HttpUrl("http://gateway.invalid/runs/contract-run/mcp"),
        token=SecretStr("contract-token"),
        model_tier="standard",
        model="contract-model",
        triggers=CONTRACT_TRIGGERS,
        finish_tool=ToolSpec(
            name=FINISH_TOOL,
            input_schema={
                "type": "object",
                "properties": {"trigger": {"type": "string", "enum": list(CONTRACT_TRIGGERS)}},
                "required": ["trigger"],
            },
        ),
    )


class AgentRuntimeContract:
    @pytest.fixture
    def runtime(self) -> AgentRuntime:
        raise NotImplementedError("override runtime")

    def test_satisfies_the_protocol(self, runtime: AgentRuntime) -> None:
        assert isinstance(runtime, AgentRuntime)

    def test_declares_capabilities(self, runtime: AgentRuntime) -> None:
        capabilities = runtime.capabilities
        assert isinstance(capabilities, frozenset)
        assert all(isinstance(c, RuntimeCapability) for c in capabilities)

    def test_a_visit_ends_with_a_declared_trigger_or_a_spent_budget(
        self, runtime: AgentRuntime
    ) -> None:
        spec = contract_spec()
        outcome = run(runtime.run_phase(spec, PhaseHooks()))
        assert isinstance(outcome, PhaseOutcome)
        if outcome.trigger is not None:
            assert outcome.trigger in spec.triggers
        else:
            assert outcome.exhausted is not None
        assert outcome.cost.usd >= 0
