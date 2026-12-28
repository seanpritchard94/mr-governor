"""What the engine needs from a domain pack beyond the frozen ``EnginePolicy``.

``DomainPack`` is not frozen (review queue, 0.4 item 2). The engine reads
one more part from it, :meth:`DomainPack.engine_profile`, so a pack adds
the engine's needs in one place instead of as many protocol members.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from governor_core.engine.progress import ProgressSignal
from governor_core.policy.catalog import ToolCatalog
from governor_core.policy.names import TARGET_PATTERN, QualifiedTool

__all__ = [
    "CANCEL_JOBS",
    "OPEN_VISIT",
    "LOAD_CHECKPOINT",
    "SAVE_CHECKPOINT",
    "EngineProfile",
    "PhaseBrief",
    "control_plane_tools",
]

CANCEL_JOBS = "cancel_jobs"
"""The MCP kit's engine-only tool that ends a visit on a tool server: it
cancels the run's unfinished jobs and returns once they have stopped and the
visit's in-flight calls have drained (plan 1.1, the visit fence)."""

OPEN_VISIT = "open_visit"
"""The MCP kit's engine-only tool that opens a visit on a tool server, so its
fenced tools accept calls until ``cancel_jobs`` closes it (plan 1.1)."""

SAVE_CHECKPOINT = "save_checkpoint"
LOAD_CHECKPOINT = "load_checkpoint"


@dataclass(frozen=True, slots=True)
class PhaseBrief:
    """What a phase is for and when it is done, in a line or two each (``EngineProfile.phase_briefs``).

    Only the transition check reads it, as the input's ``Purpose`` and
    ``Exit criteria`` lines. A phase with no brief leaves both lines out.
    """

    purpose: str = ""
    exit_criteria: str = ""


@dataclass(frozen=True, slots=True)
class EngineProfile:
    """The engine's view of a domain.

    - ``tool_servers``: the per-run targets the engine launches, in order,
      each through the ``ToolServerLauncher`` (ds-tools for data science).
      Every one is built on the MCP kit, so each serves ``open_visit`` and
      ``cancel_jobs``.
    - ``tool_catalog``: every tool the domain's targets serve, with the
      ``engine_only`` marks of the domain manifest.
    - ``checkpoint_target``: the launched target whose ledger is
      checkpointed (it serves ``save_checkpoint`` and ``load_checkpoint``),
      or ``None`` for a domain that keeps no checkpoints.
    - ``restore_skip_keys``: the ledger keys a restore must not bring back,
      because the start-up load, the launch options and the seeding tool set
      them for the new run (plan 1.4 and 1.9, review queue open finding 13).
    - ``prompts``: prompt text by the name a phase's ``prompt`` gives.
    - ``goal_prompts``: per goal, the phases whose prompt the goal replaces,
      mapped to the replacement's name in ``prompts`` (GOVERNOR's
      ``specialist_prompts``, such as the forecasting goal's). A phase or goal
      not listed keeps the phase's own prompt.
    - ``progress_signal``: the domain's fitness measure, if it has one.
    - ``phase_briefs``: per phase, what it is for and when it is done
      (:class:`PhaseBrief`), which the transition check puts in its input
      (plan 5.5). A phase with none is judged from its tool log alone.
    """

    tool_catalog: ToolCatalog
    tool_servers: tuple[str, ...] = ()
    checkpoint_target: str | None = None
    restore_skip_keys: frozenset[str] = frozenset()
    prompts: Mapping[str, str] = field(default_factory=dict)
    goal_prompts: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    progress_signal: ProgressSignal | None = None
    phase_briefs: Mapping[str, PhaseBrief] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for target in self.tool_servers:
            if not TARGET_PATTERN.fullmatch(target):
                raise ValueError(f"tool server {target!r} is not a valid target name")
        if len(set(self.tool_servers)) != len(self.tool_servers):
            raise ValueError(f"tool servers repeat: {list(self.tool_servers)}")
        if self.checkpoint_target is not None and self.checkpoint_target not in self.tool_servers:
            raise ValueError(
                f"checkpoint target {self.checkpoint_target!r} is not one of the "
                f"launched tool servers {list(self.tool_servers)}"
            )
        for goal, overrides in self.goal_prompts.items():
            missing = sorted(name for name in overrides.values() if name not in self.prompts)
            if missing:
                raise ValueError(f"goal {goal!r} overrides prompts with unknown names {missing}")

    def prompt_text(self, name: str) -> str:
        try:
            return self.prompts[name]
        except KeyError:
            raise KeyError(f"the domain has no prompt named {name!r}") from None

    def phase_prompt_name(self, phase: str, default: str, goal: str | None = None) -> str:
        """The prompt name a visit to ``phase`` uses: the goal's override, else ``default``.

        ``default`` is the phase's own ``prompt`` from the lifecycle.
        """
        if goal is None:
            return default
        return self.goal_prompts.get(goal, {}).get(phase, default)


def control_plane_tools(profile: EngineProfile) -> frozenset[QualifiedTool]:
    """The core's control-plane tools for ``profile``: pass them to ``EngineGrants``."""
    tools = {
        QualifiedTool(target=t, tool=name)
        for t in profile.tool_servers
        for name in (OPEN_VISIT, CANCEL_JOBS)
    }
    if profile.checkpoint_target is not None:
        for tool in (SAVE_CHECKPOINT, LOAD_CHECKPOINT):
            tools.add(QualifiedTool(target=profile.checkpoint_target, tool=tool))
    return frozenset(tools)
