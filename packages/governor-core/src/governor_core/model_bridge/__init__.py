"""The ``ModelClient`` Bridge (architecture 7.4, plan 3.1).

A model call has three parts that vary independently:

- the **client** (:class:`BridgeModelClient`), which takes mr-governor's
  canonical :class:`~governor_core.ports.model.ModelRequest`, looks the model
  up in the catalog, meters the call's cost inline and returns a canonical
  :class:`~governor_core.ports.model.ModelResponse`;
- the **wire protocol** (:class:`WireProtocol`), which translates a canonical
  request into one vendor's request body and the vendor's reply back, with no
  I/O. ``AnthropicMessages`` (adapter ``llm-anthropic``) and ``OpenAIChat``
  (adapter ``llm-openai``) implement it;
- the **endpoint** (:class:`Endpoint`), the LLM gateway's base URL and any
  fixed headers. It never holds a provider key: the gateway attaches that
  (architecture principle 1).

Each call may carry its caller's credential (plan 3.3): the client asks the
:class:`~governor_core.ports.model.CallerAuth` it was bound to
(:meth:`BridgeModelClient.for_caller`) for the ``Authorization`` value of
every request, so a visit's phase token, renewed as it ages, reaches the
gateway, which checks it. The endpoint itself never holds a credential.

The HTTP transport is injected as an :class:`HttpPost`, so the core needs no
HTTP library and the client is tested with no network. An adapter pairs one
protocol with an ``HttpPost`` over its HTTP library, and its loader is the
only place the three meet.
"""

from governor_core.model_bridge.client import (
    BridgeModelClient,
    ModelCallError,
    ModelCallRefused,
    is_refusal_status,
)
from governor_core.model_bridge.endpoint import (
    Endpoint,
    HttpPost,
    HttpReply,
    ReplySignature,
    TransportError,
)
from governor_core.model_bridge.names import ToolNames
from governor_core.model_bridge.protocol import (
    WireFormatError,
    WireProtocol,
    WireReply,
    WireRequest,
)

__all__ = [
    "BridgeModelClient",
    "Endpoint",
    "HttpPost",
    "HttpReply",
    "ModelCallError",
    "ModelCallRefused",
    "ReplySignature",
    "ToolNames",
    "TransportError",
    "WireFormatError",
    "WireProtocol",
    "WireReply",
    "WireRequest",
    "is_refusal_status",
]
