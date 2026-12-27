"""The run's first start-up step: every model the run may call has a price.

The model catalog (plan 3.2) becomes the only price list. Until then the
engine takes a :class:`ModelPricing` from its configuration, and rejects a
run whose lifecycle names a tier with no bound model, or binds a model the
pricing cannot price, as GOVERNOR's runner rejects an unpriced model.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol, runtime_checkable

from pydantic import Field

from governor_core.lifecycle.schema import LifecycleSchema
from governor_core.types.base import FrozenModel

__all__ = ["ModelPrice", "ModelPricing", "PriceTable", "UnpricedModelError", "bind_models"]


class UnpricedModelError(ValueError):
    """A tier has no bound model, or its model has no price. The run does not start."""


class ModelPrice(FrozenModel):
    """USD per million tokens."""

    input: float = Field(ge=0)
    output: float = Field(ge=0)
    cache_write: float = Field(default=0, ge=0)
    cache_read: float = Field(default=0, ge=0)


@runtime_checkable
class ModelPricing(Protocol):
    def price(self, model: str) -> ModelPrice | None: ...


class PriceTable:
    """Prices from configuration, by model id."""

    def __init__(self, prices: Mapping[str, ModelPrice]) -> None:
        self._prices = dict(prices)

    def price(self, model: str) -> ModelPrice | None:
        return self._prices.get(model)


def bind_models(
    schema: LifecycleSchema, models: Mapping[str, str], pricing: ModelPricing
) -> dict[str, str]:
    """Each phase's model id, after checking every tier the phases use is bound and priced."""
    problems: list[str] = []
    bound: dict[str, str] = {}
    for phase in schema.phases:
        tier = schema.phase_model_tier(phase.id)
        model = models.get(tier)
        if model is None:
            problems.append(f"phase {phase.id!r} uses tier {tier!r}, which binds no model")
            continue
        if pricing.price(model) is None:
            problems.append(f"tier {tier!r} binds model {model!r}, which has no price")
            continue
        bound[phase.id] = model
    if problems:
        raise UnpricedModelError("; ".join(sorted(set(problems))))
    return bound
