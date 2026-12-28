"""A mock LLM provider on both wire protocols (plan 3.6; first built in 1.7).

The compose stack and the tests run no real model by default: agentgateway's
LLM listener forwards to this server, which answers each call with the next
turn of a script, in the provider's wire format. So the worker's model
adapter, the gateway and the agent runtime all run for real, and no token is
spent.

- **Two protocols.** ``POST /v1/messages`` answers in Anthropic's Messages
  shape and ``POST /v1/chat/completions`` in OpenAI's Chat Completions
  shape, from the same script (:mod:`~governor_testkit.mock_llm.wire`).
- **The provider key.** Every call must carry the key the mock was started
  with, in the protocol's own header (``x-api-key``, or ``Authorization:
  Bearer``): the gateway attaches it, the worker never holds it. A call
  without it gets 401, as the provider would answer. A call that also
  carries the caller's token is refused with 400 (the gateway must not
  forward the worker's credentials). Each call's record says which it had.
- **The script** is a list of turns, consumed one per call across the whole
  stack (one run at a time). A turn has text, tool calls, or both, an
  optional stop reason, or a provider error in their place (status and error
  type, for fault tests). A call names its tool as the runtime does
  (``notes/add_note``, or the finish tool ``signal_transition``); the mock
  sends it under the wire name the request offered for it
  (:func:`~governor_testkit.mock_llm.wire.resolve_tool`), and refuses with
  400 a call to a tool the request did not offer, as a model sees only the
  tools it is given. A call past the end of the script also gets 400.
- **Control** (``PUT /_mock/script``, ``GET /_mock/state``) is for the
  compose-layer tests, from the host's loopback only.
  :func:`~governor_testkit.mock_llm.server.serve_provider` serves the
  provider side in process, for adapter tests.

Run it with ``python -m governor_testkit.mock_llm``: it serves HTTPS on
``MRG_MOCK_LLM_PORT`` (8443) with ``MRG_MOCK_LLM_TLS_CERT_FILE`` and
``MRG_MOCK_LLM_TLS_KEY_FILE``, plus a plain-HTTP control port
(``MRG_MOCK_LLM_CONTROL_PORT``, 8080) that compose publishes on the host's
loopback, so the test driver needs no certificate.
"""

from governor_testkit.mock_llm.script import (
    CallRecord,
    MockCall,
    MockError,
    MockProtocol,
    MockScript,
    MockState,
    MockStop,
    MockTurn,
    mock_turns,
)
from governor_testkit.mock_llm.server import (
    MockLlm,
    MockLlmSettings,
    control_app,
    main,
    provider_app,
    serve_provider,
)
from governor_testkit.mock_llm.wire import resolve_tool

__all__ = [
    "CallRecord",
    "MockCall",
    "MockError",
    "MockLlm",
    "MockLlmSettings",
    "MockProtocol",
    "MockScript",
    "MockState",
    "MockStop",
    "MockTurn",
    "control_app",
    "main",
    "mock_turns",
    "provider_app",
    "resolve_tool",
    "serve_provider",
]
