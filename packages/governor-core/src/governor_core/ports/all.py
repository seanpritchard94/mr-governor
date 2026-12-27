"""Every port, in the order of architecture section 6's table."""

from typing import Any

from governor_core.ports.call_log import CALL_LOG_PORT
from governor_core.ports.credentials import CREDENTIAL_ISSUER_PORT
from governor_core.ports.decisions import DECISIONS_PORT
from governor_core.ports.domain import DOMAIN_PORT
from governor_core.ports.guard import GUARD_PORT
from governor_core.ports.launcher import TOOL_SERVER_LAUNCHER_PORT
from governor_core.ports.memory import MEMORY_PORT
from governor_core.ports.model import MODEL_PORT
from governor_core.ports.monitor import MONITOR_PORT
from governor_core.ports.policy_compiler import POLICY_COMPILER_PORT
from governor_core.ports.run_store import RUN_STORE_PORT
from governor_core.ports.runtime import AGENT_RUNTIME_PORT
from governor_core.ports.tools import TOOL_SESSION_PORT
from governor_core.registry import Port

__all__ = [
    "AGENT_RUNTIME_PORT",
    "ALL_PORTS",
    "CALL_LOG_PORT",
    "CREDENTIAL_ISSUER_PORT",
    "DECISIONS_PORT",
    "DOMAIN_PORT",
    "GUARD_PORT",
    "MEMORY_PORT",
    "MODEL_PORT",
    "MONITOR_PORT",
    "POLICY_COMPILER_PORT",
    "RUN_STORE_PORT",
    "TOOL_SERVER_LAUNCHER_PORT",
    "TOOL_SESSION_PORT",
]

# Any: the ports have different protocol types, and Port[T] is invariant in T.
ALL_PORTS: tuple[Port[Any], ...] = (
    AGENT_RUNTIME_PORT,
    MODEL_PORT,
    TOOL_SESSION_PORT,
    TOOL_SERVER_LAUNCHER_PORT,
    RUN_STORE_PORT,
    CREDENTIAL_ISSUER_PORT,
    POLICY_COMPILER_PORT,
    CALL_LOG_PORT,
    DECISIONS_PORT,
    MEMORY_PORT,
    GUARD_PORT,
    MONITOR_PORT,
    DOMAIN_PORT,
)
"""In the order of architecture section 6's table."""
