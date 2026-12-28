"""A scripted ``AgentRuntime``: replays canned visits through a real runtime (plan 1.8).

GOVERNOR's e2e harness swapped the LLM specialist for a
``ScriptedOrchestrator`` that replayed canned tool calls per phase visit.
:class:`ScriptedRuntime` is its port. Each visit's script is a list of model
turns (:mod:`governor_testkit.scripted_llm`); the runtime hands them to a
:class:`~governor_testkit.scripted_llm.ScriptedModelClient` and runs the
visit on a real runtime built by ``runtime`` (the reference runtime, in the
parity suite), so the calls go through the visit's ``ToolSession`` with the
visit's token, the gates are asked, the directive and the budgets are
honoured and every call is reported, exactly as a model-driven visit would
be. Only the model is scripted.

Scripts are consumed per phase, in order: the second visit to a phase gets
that phase's second script. A visit with no script left fails loudly with
:class:`~governor_testkit.scripted_llm.ScriptError`, as GOVERNOR's harness
did, so a scenario cannot pass by landing in a phase it never planned for.
Because the scripted model is strict about tools, a scripted call to a tool
the phase's role does not list fails too.

:class:`VisitScripts` is shared by every visit of a run (and may be shared
across the worker's per-visit runtimes), and keeps a :class:`VisitLog` of
what each visit received and how it ended, for assertions on the directive
and the open findings the engine sent (GOVERNOR's ``received_inbound``).
"""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from governor_core.hooks import PhaseHooks, RuntimeCapability
from governor_core.ports.model import ModelClient, ModelRequest
from governor_core.ports.runtime import AgentRuntime, PhaseOutcome, PhaseSpec
from governor_testkit.scripted_llm import ScriptedModelClient, ScriptError, ScriptStep

__all__ = ["RuntimeBuilder", "ScriptedRuntime", "ScriptedVisit", "VisitLog", "VisitScripts"]

type RuntimeBuilder = Callable[[ModelClient], AgentRuntime]
"""Builds the runtime one visit runs on, around that visit's scripted model."""


@dataclass(frozen=True, slots=True)
class ScriptedVisit:
    """The model turns of one visit to ``phase``.

    ``strict_tools`` is the scripted model's check that every call names a
    tool the visit was offered; turn it off to script a call the gateway must
    refuse.
    """

    phase: str
    steps: tuple[ScriptStep, ...]
    strict_tools: bool = True


@dataclass(frozen=True, slots=True)
class VisitLog:
    """What one scripted visit was sent and how it ended.

    ``unused`` counts the script's turns the visit never asked for: a gate's
    exit or a spent budget ends a visit before its script does.
    """

    spec: PhaseSpec
    outcome: PhaseOutcome
    unused: int
    requests: tuple[ModelRequest, ...]


@dataclass
class VisitScripts:
    """Each phase's queue of scripted visits, and the log of the visits run so far."""

    visits: Iterable[ScriptedVisit]
    log: list[VisitLog] = field(default_factory=list, init=False)
    _queues: dict[str, deque[ScriptedVisit]] = field(init=False)

    def __post_init__(self) -> None:
        self._queues = defaultdict(deque)
        for visit in self.visits:
            self._queues[visit.phase].append(visit)

    def take(self, spec: PhaseSpec) -> ScriptedVisit:
        """The next script for ``spec.phase``, or :class:`ScriptError` if there is none."""
        queue = self._queues.get(spec.phase)
        if not queue:
            entered = 1 + sum(1 for entry in self.log if entry.spec.phase == spec.phase)
            raise ScriptError(
                f"phase {spec.phase!r} was entered {entered} time(s) but has no script left "
                "for this visit: add one, or remove the transition that lands here"
            )
        return queue.popleft()

    def remaining(self) -> dict[str, int]:
        """Scripts never used, by phase."""
        return {phase: len(queue) for phase, queue in self._queues.items() if queue}

    def phases(self) -> list[str]:
        """The phases of the visits run, in order."""
        return [entry.spec.phase for entry in self.log]


class ScriptedRuntime:
    """Runs each visit's script on a runtime from ``runtime``. Satisfies ``AgentRuntime``.

    ``capabilities`` are the wrapped runtime's (the reference runtime honours
    every one, the default). The scripted model checks each call against the
    tools the visit's request offered, so a script cannot call what the
    gateway did not list.
    """

    def __init__(
        self,
        scripts: VisitScripts,
        runtime: RuntimeBuilder,
        *,
        capabilities: frozenset[RuntimeCapability] = frozenset(RuntimeCapability),
    ) -> None:
        self._scripts = scripts
        self._runtime = runtime
        self._capabilities = capabilities

    @property
    def capabilities(self) -> frozenset[RuntimeCapability]:
        return self._capabilities

    async def run_phase(self, spec: PhaseSpec, hooks: PhaseHooks) -> PhaseOutcome:
        visit = self._scripts.take(spec)
        model = ScriptedModelClient(visit.steps, strict_tools=visit.strict_tools)
        outcome = await self._runtime(model).run_phase(spec, hooks)
        self._scripts.log.append(
            VisitLog(
                spec=spec,
                outcome=outcome,
                unused=model.remaining,
                requests=tuple(model.requests),
            )
        )
        return outcome
