"""mr-governor's ``AgentRuntime`` on Pydantic AI (architecture 7.7, plan 7.1, record 0003)."""

from importlib.metadata import version

from governor_runtime_pydantic_ai.model import (
    AnthropicGateway,
    GatewayModel,
    ModelFactory,
    PydanticAIModelError,
    PydanticAIModelRefused,
)
from governor_runtime_pydantic_ai.runtime import (
    KICKOFF,
    PYDANTIC_AI_CAPABILITIES,
    RETRY_HEADROOM,
    PydanticAIRuntime,
    SessionOpener,
)

__version__ = version("governor-runtime-pydantic-ai")

__all__ = [
    "KICKOFF",
    "PYDANTIC_AI_CAPABILITIES",
    "RETRY_HEADROOM",
    "AnthropicGateway",
    "GatewayModel",
    "ModelFactory",
    "PydanticAIModelError",
    "PydanticAIModelRefused",
    "PydanticAIRuntime",
    "SessionOpener",
    "__version__",
]
