"""Supported Anthropic models: pricing and per-model request settings.

Ported from GOVERNOR's ``orchestration/models.py``, with prices as
:class:`~decimal.Decimal` so a run's sums are exact. The adapter prices each
call from this table inline (CLAUDE.md, Security and Audit) and refuses a
model it cannot price before making any call. Subphase 3.2 turns this table
into the core's model catalog, the only price list; until then it lives
with the adapter that reads it.

Prices are USD per million tokens and mirror Anthropic's published rates.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from governor_core.types.cost import Usage
from governor_core.types.json import JsonObject

__all__ = ["MODELS", "ModelSpec", "UnknownModelError", "get_model_spec", "supported_models"]

_PER_M = Decimal(1_000_000)


class UnknownModelError(KeyError):
    """The catalog has no price for this model, so no call may be made with it."""

    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        known = ", ".join(MODELS)
        super().__init__(f"Unsupported model {model_id!r}. Supported models: {known}.")

    def __str__(self) -> str:
        return str(self.args[0])


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Pricing and request settings for one model."""

    model_id: str
    input_per_m: Decimal
    output_per_m: Decimal
    cache_write_multiplier: Decimal = Decimal("1.25")
    """Cache writes (5-minute TTL), as a multiple of the input rate."""
    cache_read_multiplier: Decimal = Decimal("0.10")
    long_prompt_threshold: int | None = None
    """Above this many prompt tokens (all three input buckets) the long rates
    apply to the whole request."""
    long_input_per_m: Decimal | None = None
    long_output_per_m: Decimal | None = None
    thinking: str | None = None
    """The request's ``thinking.type``, or ``None`` to omit the field."""

    def request_settings(self) -> JsonObject:
        """Model-specific fields for the Messages request."""
        if self.thinking is None:
            return {}
        return {"thinking": {"type": self.thinking}}

    def cost_usd(self, usage: Usage) -> Decimal:
        """Price one call. The three input buckets are disjoint."""
        input_rate, output_rate = self.input_per_m, self.output_per_m
        if (
            self.long_prompt_threshold is not None
            and usage.total_input_tokens > self.long_prompt_threshold
            and self.long_input_per_m is not None
            and self.long_output_per_m is not None
        ):
            input_rate, output_rate = self.long_input_per_m, self.long_output_per_m
        return (
            usage.input_tokens * input_rate
            + usage.cache_write_tokens * input_rate * self.cache_write_multiplier
            + usage.cache_read_tokens * input_rate * self.cache_read_multiplier
            + usage.output_tokens * output_rate
        ) / _PER_M


# Thinking stays off on the models that think by default, so responses carry
# only text and tool_use blocks, which is all the runtime replays.
_THINKING_DISABLED = "disabled"
# Claude Sonnet 5.5 rejects "disabled"; "between_tools" is its lowest setting.
_THINKING_BETWEEN_TOOLS = "between_tools"

MODELS: dict[str, ModelSpec] = {
    spec.model_id: spec
    for spec in (
        ModelSpec("claude-haiku-4-5", input_per_m=Decimal("1.0"), output_per_m=Decimal("5.0")),
        ModelSpec(
            "claude-haiku-5-5",
            input_per_m=Decimal("0.10"),
            output_per_m=Decimal("0.50"),
            long_prompt_threshold=100_000,
            long_input_per_m=Decimal("0.50"),
            long_output_per_m=Decimal("2.50"),
            thinking=_THINKING_DISABLED,
        ),
        ModelSpec("claude-sonnet-4-6", input_per_m=Decimal("3.0"), output_per_m=Decimal("15.0")),
        ModelSpec(
            "claude-sonnet-5-5",
            input_per_m=Decimal("2.0"),
            output_per_m=Decimal("10.0"),
            cache_read_multiplier=Decimal("0.05"),  # $0.10 per million on a $2 input rate
            thinking=_THINKING_BETWEEN_TOOLS,
        ),
    )
}


def supported_models() -> list[str]:
    return list(MODELS)


def get_model_spec(model_id: str) -> ModelSpec:
    """Look up a model, failing loudly rather than guessing its price."""
    try:
        return MODELS[model_id]
    except KeyError:
        raise UnknownModelError(model_id) from None
