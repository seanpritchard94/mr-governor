"""The Bridge's client side: catalog refusal, transport and status errors, inline cost."""

import asyncio
from collections.abc import Mapping
from decimal import Decimal

import pytest

from governor_core.model_bridge import (
    BridgeModelClient,
    Endpoint,
    HttpReply,
    ModelCallError,
    ModelCallRefused,
    ReplySignature,
    ToolNames,
    TransportError,
    WireFormatError,
    WireReply,
    WireRequest,
)
from governor_core.model_catalog import (
    ModelCapabilities,
    ModelCatalog,
    ModelEntry,
    ModelKind,
    ModelPrice,
)
from governor_core.ports.model import (
    ModelClient,
    ModelError,
    ModelRequest,
    ModelRequestRefused,
    StopReason,
)
from governor_core.types.cost import Usage
from governor_core.types.messages import Message, Role, Section, Source

CATALOG = ModelCatalog(
    as_of="test",
    source="test",
    models=(
        ModelEntry(
            id="m",
            provider="test",
            price=ModelPrice(input=Decimal(1), output=Decimal(2)),
            capabilities=ModelCapabilities(prompt_caching=True),
        ),
        ModelEntry(
            id="d",
            provider="test",
            kind=ModelKind.DECISIONS,
            price=ModelPrice(input=Decimal(1), output=Decimal(0)),
        ),
    ),
)

REQUEST = ModelRequest(
    model="m",
    messages=(Message(role=Role.USER, content=(Section(text="hi", source=Source.INSTRUCTION),)),),
    max_tokens=10,
)


class _Protocol:
    name = "fake-protocol"
    path = "/v1/fake"
    headers: Mapping[str, str] = {"x-version": "1"}

    def __init__(self) -> None:
        self.capabilities: list[ModelCapabilities] = []

    def encode(self, request: ModelRequest, capabilities: ModelCapabilities) -> WireRequest:
        self.capabilities.append(capabilities)
        return WireRequest(body={"model": request.model}, names=ToolNames([], max_length=64))

    def decode(self, content: bytes, sent: WireRequest) -> WireReply:
        if content == b"bad":
            raise WireFormatError("not a reply")
        return WireReply(
            message=Message(
                role=Role.ASSISTANT, content=(Section(text="ok", source=Source.MODEL),)
            ),
            stop_reason=StopReason.END_TURN,
            model="m-2026",
            usage=Usage(input_tokens=1_000_000, output_tokens=500_000),
        )

    def error_text(self, content: bytes) -> str:
        return f"said {content.decode()}"


class _Post:
    def __init__(self, reply: HttpReply | None) -> None:
        self.reply = reply
        self.calls: list[tuple[str, bytes, dict[str, str]]] = []

    async def __call__(self, url: str, body: bytes, headers: Mapping[str, str]) -> HttpReply:
        self.calls.append((url, body, dict(headers)))
        if self.reply is None:
            raise TransportError("connection refused")
        return self.reply


def _client(post: _Post, protocol: _Protocol | None = None) -> BridgeModelClient:
    return BridgeModelClient(
        protocol or _Protocol(),
        Endpoint(base_url="https://gateway.invalid:4443/", headers={"x-trace": "t"}),
        post,
        catalog=CATALOG,
    )


def test_a_call_goes_to_the_protocol_path_and_is_priced_from_the_catalog() -> None:
    post = _Post(HttpReply(status=200, content=b"{}"))
    protocol = _Protocol()
    client = _client(post, protocol)
    assert isinstance(client, ModelClient)
    response = asyncio.run(client.complete(REQUEST))
    url, body, headers = post.calls[0]
    assert url == "https://gateway.invalid:4443/v1/fake"
    assert body == b'{"model":"m"}'
    assert headers == {"x-trace": "t", "x-version": "1"}
    assert protocol.capabilities == [CATALOG.models[0].capabilities]
    assert response.model == "m-2026"
    assert response.cost.usd == Decimal(2)  # 1M input at $1, 0.5M output at $2
    assert response.cost.usage == response.usage


@pytest.mark.parametrize("model", ["unknown", "d"])
def test_an_unpriced_or_non_chat_model_is_refused_before_any_call(model: str) -> None:
    post = _Post(HttpReply(status=200))
    with pytest.raises(ModelCallRefused, match="not in the model catalog") as caught:
        asyncio.run(_client(post).complete(REQUEST.model_copy(update={"model": model})))
    assert not post.calls
    assert caught.value.protocol == "fake-protocol" and caught.value.status is None


def test_no_reply_is_a_model_error() -> None:
    with pytest.raises(ModelError, match="connection refused"):
        asyncio.run(_client(_Post(None)).complete(REQUEST))


@pytest.mark.parametrize(
    ("status", "refused"), [(400, True), (404, True), (429, False), (408, False), (502, False)]
)
def test_a_4xx_but_408_and_429_is_refused_for_the_requests_own_sake(
    status: int, refused: bool
) -> None:
    with pytest.raises(ModelCallError) as caught:
        asyncio.run(_client(_Post(HttpReply(status=status))).complete(REQUEST))
    assert isinstance(caught.value, ModelRequestRefused) is refused
    assert isinstance(caught.value, ModelCallRefused) is refused


def test_no_reply_and_an_unreadable_reply_are_not_refusals() -> None:
    for post in (_Post(None), _Post(HttpReply(status=200, content=b"bad"))):
        with pytest.raises(ModelCallError) as caught:
            asyncio.run(_client(post).complete(REQUEST))
        assert not isinstance(caught.value, ModelRequestRefused)


def test_a_non_2xx_reply_carries_its_status_and_the_vendor_message() -> None:
    with pytest.raises(ModelCallError, match="HTTP 429: said slow down") as caught:
        asyncio.run(_client(_Post(HttpReply(status=429, content=b"slow down"))).complete(REQUEST))
    assert caught.value.status == 429


def test_an_unreadable_reply_is_a_model_error() -> None:
    with pytest.raises(ModelCallError, match="could not be read: not a reply"):
        asyncio.run(_client(_Post(HttpReply(status=200, content=b"bad"))).complete(REQUEST))


@pytest.mark.parametrize("header", ["Authorization", "x-api-key", "Cookie", "api-key"])
def test_an_endpoint_refuses_credential_headers(header: str) -> None:
    with pytest.raises(ValueError, match="credential headers"):
        Endpoint(base_url="https://gateway.invalid", headers={header: "secret"})


def test_an_endpoint_needs_an_http_url() -> None:
    with pytest.raises(ValueError):
        Endpoint(base_url="gateway:4443")


@pytest.mark.parametrize("max_length", [64, 128])
def test_names_that_collide_or_are_long_stay_distinct(max_length: int) -> None:
    long = "x/" + "t" * 140
    names = ToolNames(["a.b/c", "a-b/c", "a_b/c", long, "a.b/c"], max_length=max_length)
    wires = [names.to_wire(n) for n in ("a.b/c", "a-b/c", "a_b/c", long)]
    assert len(set(wires)) == 4
    assert all(len(w) <= max_length for w in wires)
    assert all(names.from_wire(names.to_wire(n)) == n for n in ("a.b/c", "a-b/c", long))
    assert names.to_wire("ds-tools/get_stats") == "ds-tools__get_stats"
    assert names.from_wire("made_up") == "made_up"


def test_a_tiny_name_limit_is_refused() -> None:
    with pytest.raises(ValueError):
        ToolNames([], max_length=9)


def test_a_tool_results_model_text_falls_back_to_its_structured_content() -> None:
    from governor_core.types.tools import ToolResult

    assert ToolResult(text="t", structured_content={"a": 1}).model_text == "t"
    assert ToolResult(structured_content={"b": 2, "a": 1}).model_text == '{"a": 1, "b": 2}'
    assert ToolResult().model_text == ""


LIMIT = ReplySignature(
    status=429, body="rate limit exceeded", header="x-ratelimit-remaining", header_value="0"
)


@pytest.mark.parametrize(
    ("reply", "refused"),
    [
        # The gateway's own refusal of the caller's next call: the caller's limit.
        (
            HttpReply(
                status=429, content=b"rate limit exceeded", headers={"X-RateLimit-Remaining": "0"}
            ),
            True,
        ),
        # A provider's 429 passed through: a provider-wide limit, which counts.
        (
            HttpReply(
                status=429,
                content=b'{"type":"error","error":{"type":"rate_limit_error"}}',
                headers={"x-ratelimit-remaining": "0"},
            ),
            False,
        ),
        (
            HttpReply(
                status=429, content=b"rate limit exceeded", headers={"x-ratelimit-remaining": "3"}
            ),
            False,
        ),
    ],
)
def test_a_429_is_refused_only_when_it_is_the_gateways_limit(
    reply: HttpReply, refused: bool
) -> None:
    client = _client(_Post(reply)).with_limit_refusal(LIMIT)
    with pytest.raises(ModelCallError) as caught:
        asyncio.run(client.complete(REQUEST))
    assert isinstance(caught.value, ModelRequestRefused) is refused
    assert caught.value.status == 429


class _Caller:
    def __init__(self) -> None:
        self.tokens = iter(["Bearer one", "Bearer two"])

    async def authorization(self) -> str:
        return next(self.tokens)


def test_a_client_bound_to_a_caller_sends_its_current_credential_on_every_call() -> None:
    post = _Post(HttpReply(status=200, content=b"{}"))
    base = _client(post)
    bound = base.for_caller(_Caller())
    asyncio.run(bound.complete(REQUEST))
    asyncio.run(bound.complete(REQUEST))
    asyncio.run(base.complete(REQUEST))
    sent = [headers.get("authorization") for _, _, headers in post.calls]
    assert sent == ["Bearer one", "Bearer two", None]


def test_a_caller_that_has_no_credential_refuses_before_any_request() -> None:
    class _Empty:
        async def authorization(self) -> str:
            raise ModelCallRefused("no token", protocol="none")

    post = _Post(HttpReply(status=200, content=b"{}"))
    with pytest.raises(ModelRequestRefused):
        asyncio.run(_client(post).for_caller(_Empty()).complete(REQUEST))
    assert post.calls == []


def test_the_catalog_digest_is_the_same_for_equal_catalogs_and_differs_otherwise() -> None:
    same = ModelCatalog.model_validate(CATALOG.model_dump())
    other = CATALOG.model_copy(update={"as_of": "another day"})
    assert CATALOG.digest() == same.digest()
    assert CATALOG.digest() != other.digest()
    assert _client(_Post(None)).catalog is CATALOG
