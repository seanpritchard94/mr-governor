"""The visit's model: Pydantic AI's Anthropic model, pointed at the gateway's LLM listener.

The worker holds no provider key (architecture principle 1). The Anthropic
SDK client is built per visit with:

- ``base_url``: the gateway's LLM listener, from worker configuration
  (``PhaseSpec`` carries no LLM URL, decision record 0003);
- ``auth_token``: the visit's phase token, sent as ``Authorization: Bearer``,
  which is the caller credential the listener checks (3.3);
- ``max_retries=0``: LLM retries belong to the gateway (record 0003, "No
  client retries"), so one model turn is one HTTP call;
- a request hook that drops any ``x-api-key`` header, because the SDK reads
  ``ANTHROPIC_API_KEY`` from the environment when it is given no key, and a
  worker must never send a provider key even if one leaks into its
  environment; and that writes the current trace context into the request
  (W3C ``traceparent``), so the gateway's span nests under the visit's.

Model settings come from the model catalog: cache markers on the system
text and tools only for a model whose entry accepts them, and the
``thinking`` setting the entry names, if any.

:class:`GatewayModel` wraps whichever model a factory returns. It runs the
worker's interceptors (a per-call timeout inside a circuit breaker, plan 3.5)
around each request and translates Pydantic AI's model errors into the
core's :class:`~governor_core.ports.model.ModelError`, so no vendor error
leaves the adapter.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from typing import cast

import httpx2
from anthropic import AsyncAnthropic
from opentelemetry import propagate
from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError
from pydantic_ai.messages import ModelMessage
from pydantic_ai.messages import ModelResponse as PaiResponse
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.models.anthropic import AnthropicModel, AnthropicModelSettings
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.settings import ModelSettings

from governor_core.decorators.base import CallNext, Interceptor, PortCall
from governor_core.model_catalog import ModelEntry
from governor_core.ports.model import MODEL_PORT, ModelError, ModelRequestRefused
from governor_core.ports.runtime import PhaseSpec

__all__ = [
    "AnthropicGateway",
    "GatewayModel",
    "ModelFactory",
    "PydanticAIModelError",
    "PydanticAIModelRefused",
    "model_settings",
]

type ModelFactory = Callable[[PhaseSpec, ModelEntry], AbstractAsyncContextManager[Model]]
"""Opens the visit's Pydantic AI model for ``spec.model`` (whose catalog entry is given)."""

type HttpClientFactory = Callable[[], httpx2.AsyncClient]


class PydanticAIModelError(ModelError):
    """A model call failed. ``status`` is the HTTP status, if a reply came."""

    def __init__(self, message: str, *, status: int | None = None) -> None:
        self.status = status
        super().__init__(message)


class PydanticAIModelRefused(PydanticAIModelError, ModelRequestRefused):
    """The gateway or provider refused the request itself (4xx but 408), or the
    catalog cannot price the model: not a sign the listener is unhealthy, so the
    worker's circuit breaker does not count it (review queue, 3.5 item 9)."""


def _refused(status: int) -> bool:
    return 400 <= status < 500 and status != 408


def translate(error: ModelAPIError) -> PydanticAIModelError:
    """Pydantic AI's model error as the core's."""
    if isinstance(error, ModelHTTPError):
        kind = PydanticAIModelRefused if _refused(error.status_code) else PydanticAIModelError
        return kind(
            f"the model call returned HTTP {error.status_code}: {error}", status=error.status_code
        )
    return PydanticAIModelError(f"the model call failed: {error}")


def model_settings(entry: ModelEntry, *, max_tokens: int) -> AnthropicModelSettings:
    """The request settings the catalog allows for this model."""
    settings = AnthropicModelSettings(max_tokens=max_tokens)
    if entry.capabilities.prompt_caching:
        settings["anthropic_cache_instructions"] = True
        settings["anthropic_cache_tool_definitions"] = True
    thinking = entry.capabilities.thinking_type()
    if thinking is not None:
        # The catalog names only settings the provider accepts for the model.
        settings["anthropic_thinking"] = cast("dict[str, str]", {"type": thinking})  # type: ignore[typeddict-item]  # the SDK's TypedDict lists only some of the thinking types the API takes
    return settings


async def _outbound(request: httpx2.Request) -> None:
    # Never a provider key from the worker, whatever its environment holds.
    request.headers.pop("x-api-key", None)
    carrier: dict[str, str] = {}
    propagate.inject(carrier)
    request.headers.update(carrier)


class AnthropicGateway:
    """A :data:`ModelFactory`: Pydantic AI's Anthropic model over the gateway's LLM listener.

    ``verify`` is the CA bundle (or ``True`` for the system store) that
    verifies the listener. ``http_client`` builds the client the SDK uses;
    tests pass one with a transport that stands in for the gateway.
    """

    def __init__(
        self,
        base_url: str,
        *,
        verify: str | bool = True,
        max_tokens: int = 4096,
        timeout_seconds: float = 300.0,
        http_client: HttpClientFactory | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._max_tokens = max_tokens
        self._client = http_client or (
            lambda: httpx2.AsyncClient(verify=verify, timeout=timeout_seconds)
        )

    def __call__(self, spec: PhaseSpec, entry: ModelEntry) -> AbstractAsyncContextManager[Model]:
        return self._open(spec, entry)

    @asynccontextmanager
    async def _open(self, spec: PhaseSpec, entry: ModelEntry) -> AsyncIterator[Model]:
        http = self._client()
        http.event_hooks["request"] = [*http.event_hooks.get("request", []), _outbound]
        try:
            client = AsyncAnthropic(
                base_url=self._base_url,
                auth_token=spec.token.get_secret_value(),
                max_retries=0,
                http_client=http,
            )
            yield AnthropicModel(
                entry.id,
                provider=AnthropicProvider(anthropic_client=client),
                settings=model_settings(entry, max_tokens=self._max_tokens),
            )
        finally:
            await http.aclose()


class GatewayModel(WrapperModel):
    """``wrapped`` with the worker's interceptors around each request, and the
    core's errors in place of Pydantic AI's."""

    def __init__(self, wrapped: Model, interceptors: Sequence[Interceptor] = ()) -> None:
        super().__init__(wrapped)
        self._interceptors = tuple(interceptors)

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> PaiResponse:
        async def call() -> object:
            try:
                return await self.wrapped.request(
                    messages, model_settings, model_request_parameters
                )
            except ModelAPIError as exc:
                raise translate(exc) from exc

        port_call = PortCall(port=MODEL_PORT.name, method="complete")
        proceed: CallNext = call
        for interceptor in reversed(self._interceptors):
            proceed = _bind(interceptor, port_call, proceed)
        return cast(PaiResponse, await proceed())


def _bind(interceptor: Interceptor, call: PortCall, proceed: CallNext) -> CallNext:
    async def next_call() -> object:
        return await interceptor(call, proceed)

    return next_call
