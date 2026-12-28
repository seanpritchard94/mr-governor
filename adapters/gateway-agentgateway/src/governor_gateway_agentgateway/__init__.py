"""mr-governor's agentgateway adapter: the policy compiler, the gateway's wire knowledge and its access log as the call log (plans 2.2 to 2.4)."""

from importlib.metadata import version

from governor_gateway_agentgateway.access_log import (
    ACCESS_LOG_FIELDS,
    AccessLogDecodeError,
    AccessLogEntry,
    call_record,
    decode_export,
)
from governor_gateway_agentgateway.call_log import AccessLogCallLog, CallLogFileError
from governor_gateway_agentgateway.compiler import (
    POLICIES_FILE,
    AgentgatewayPolicyCompiler,
    PolicyCompileError,
)
from governor_gateway_agentgateway.denials import AGENTGATEWAY_DENIALS

__version__ = version("governor-gateway-agentgateway")

__all__ = [
    "ACCESS_LOG_FIELDS",
    "AGENTGATEWAY_DENIALS",
    "POLICIES_FILE",
    "AccessLogCallLog",
    "AccessLogDecodeError",
    "AccessLogEntry",
    "AgentgatewayPolicyCompiler",
    "CallLogFileError",
    "PolicyCompileError",
    "__version__",
    "call_record",
    "decode_export",
]
