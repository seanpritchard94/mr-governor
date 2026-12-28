"""Entry point ``governor.decisions`` = ``decisions-keys``: wraps another decision adapter.

``client`` selects the wrapped ``governor.decisions`` adapter by name, with
its own options (for example ``decisions-api`` with the gateway's LLM
listener as ``base_url``), and the loader builds it through the decisions
port's registry, from installed entry points. So this adapter imports no
other adapter and holds no key.

``model`` is the decision model the wrapped client binds. A caller that sets
it (the engine's composition root adds each source's model to its adapter's
options) passes it on to the wrapped client's options; a different model
named there stops start-up. The wrapped adapter keeps its own circuit
breaker, and this decorator adds none: a failure it raises before a call is
a :class:`~governor_core.ports.decisions.DecisionRequestError`, which no
breaker counts.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from governor_core.config import AdapterSelection
from governor_core.errors import ConfigurationError
from governor_core.ports.decisions import DECISIONS_PORT, DecisionClient
from governor_core.registry import (
    AdapterOptions,
    EntryPointSource,
    Registry,
    installed_entry_points,
    parse_options,
)
from governor_decisions_keys.client import SafeKeyDecisionClient

__all__ = ["SafeKeyOptions", "build", "load"]

ADAPTER_NAME = "decisions-keys"


class SafeKeyOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    client: AdapterSelection
    """The wrapped decision adapter (``governor.decisions``) and its options."""
    model: str | None = Field(default=None, min_length=1)
    """The wrapped client's decision model, passed on to its options when set."""


def load(options: AdapterOptions) -> DecisionClient:
    return build(options)


def build(
    options: AdapterOptions, *, entry_points: EntryPointSource = installed_entry_points
) -> DecisionClient:
    """:func:`load`, with the decision adapters' entry points injectable for tests."""
    parsed = parse_options(SafeKeyOptions, options)
    if parsed.client.adapter == ADAPTER_NAME:
        raise ConfigurationError(f"{ADAPTER_NAME} cannot wrap itself")
    inner_options = dict(parsed.client.options)
    if parsed.model is not None:
        named = inner_options.get("model", parsed.model)
        if named != parsed.model:
            raise ConfigurationError(
                f"{ADAPTER_NAME} names model {parsed.model!r} but its client names {named!r}"
            )
        inner_options["model"] = parsed.model
    decisions = Registry(DECISIONS_PORT, entry_points=entry_points)
    inner = decisions.create(parsed.client.adapter, inner_options)
    return SafeKeyDecisionClient(inner)
