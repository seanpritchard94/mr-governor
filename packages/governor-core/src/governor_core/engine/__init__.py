"""The workflow engine: state machine, backtrack cap, checkpoints and the run (plan 1.4).

The engine service (``services/engine``) hosts it behind the run API; tests
and the in-process parity suite drive :class:`WorkflowEngine` directly.
"""

from governor_core.engine.backtrack import BacktrackCap, BacktrackLimitError
from governor_core.engine.checkpoints import (
    CHECKPOINT_INDEX_ENTRY,
    Boundary,
    CheckpointIndex,
    CheckpointRef,
    PrunePlan,
    RestartError,
    StartKind,
    StartPoint,
    plan_prune,
    plan_start,
)
from governor_core.engine.dispatch import (
    DispatchError,
    EventCallback,
    InProcessDispatcher,
    PhaseDispatcher,
)
from governor_core.engine.pricing import (
    ModelPrice,
    UnpricedModelError,
    bind_models,
)
from governor_core.engine.profile import (
    CANCEL_JOBS,
    LOAD_CHECKPOINT,
    SAVE_CHECKPOINT,
    EngineProfile,
    control_plane_tools,
)
from governor_core.engine.progress import (
    GLOBAL_STAGNATION,
    PLATEAU_CEILING,
    Better,
    Progress,
    ProgressSignal,
    StagnationRule,
    StagnationTracker,
    is_plateau_at_ceiling,
)
from governor_core.engine.prompting import FINISH_TOOL, OpenFinding, finish_tool_spec
from governor_core.engine.provenance import NoProvenance, ProvenanceRegistrar, trusted_texts
from governor_core.engine.run import (
    CANCELLED,
    FAILED,
    INVALID_TRANSITION,
    LOOP_GUARD,
    MAX_ITERATIONS,
    TERMINAL_SUCCESS,
    RunRequest,
    RunResult,
)
from governor_core.engine.tokens import (
    CATALOG_TOKEN_TTL,
    ENGINE_AUDIENCE,
    PHASE_AUDIENCE,
    RefreshRefusal,
    TokenRefreshError,
    TokenRefreshResponse,
    VisitTokens,
    catalog_sub,
    engine_sub,
    phase_sub,
)
from governor_core.engine.transitions import (
    Direction,
    InvalidTransitionError,
    resolve_transition,
    transition_direction,
)
from governor_core.engine.workflow import (
    DEFAULT_MAX_ITERATIONS,
    SUMMARY_ENTRY,
    ToolSessionFactory,
    WorkflowEngine,
    resolve_domain,
)

__all__ = [
    "NoProvenance",
    "ProvenanceRegistrar",
    "trusted_texts",
    "CANCELLED",
    "CANCEL_JOBS",
    "CATALOG_TOKEN_TTL",
    "CHECKPOINT_INDEX_ENTRY",
    "ENGINE_AUDIENCE",
    "DEFAULT_MAX_ITERATIONS",
    "FAILED",
    "FINISH_TOOL",
    "GLOBAL_STAGNATION",
    "INVALID_TRANSITION",
    "LOAD_CHECKPOINT",
    "LOOP_GUARD",
    "MAX_ITERATIONS",
    "PHASE_AUDIENCE",
    "PLATEAU_CEILING",
    "SAVE_CHECKPOINT",
    "SUMMARY_ENTRY",
    "TERMINAL_SUCCESS",
    "BacktrackCap",
    "BacktrackLimitError",
    "Better",
    "Boundary",
    "CheckpointIndex",
    "CheckpointRef",
    "Direction",
    "DispatchError",
    "EngineProfile",
    "EventCallback",
    "InProcessDispatcher",
    "InvalidTransitionError",
    "ModelPrice",
    "OpenFinding",
    "PhaseDispatcher",
    "Progress",
    "ProgressSignal",
    "RefreshRefusal",
    "RestartError",
    "RunRequest",
    "RunResult",
    "StagnationRule",
    "StagnationTracker",
    "StartKind",
    "StartPoint",
    "PrunePlan",
    "TokenRefreshError",
    "TokenRefreshResponse",
    "ToolSessionFactory",
    "UnpricedModelError",
    "VisitTokens",
    "catalog_sub",
    "engine_sub",
    "phase_sub",
    "WorkflowEngine",
    "bind_models",
    "control_plane_tools",
    "finish_tool_spec",
    "is_plateau_at_ceiling",
    "plan_prune",
    "plan_start",
    "resolve_domain",
    "resolve_transition",
    "transition_direction",
]
