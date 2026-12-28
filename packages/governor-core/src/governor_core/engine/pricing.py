"""The run's first start-up step: every model the run may call has a price.

The model catalog (:mod:`governor_core.model_catalog`, plan 3.2) is the only
price list. The engine rejects a run whose lifecycle names a tier with no
bound model, binds a tier the lifecycle does not declare, or binds a model
the catalog cannot price, as GOVERNOR's runner rejects an unpriced model,
before any paid call.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol, runtime_checkable

from governor_core.lifecycle.schema import LifecycleSchema
from governor_core.model_catalog import ModelPrice

__all__ = ["ModelPrice", "ModelPricing", "UnpricedModelError", "bind_models"]


class UnpricedModelError(ValueError):
    """A tier binding is wrong, or its model has no price. The run does not start."""


@runtime_checkable
class ModelPricing(Protocol):
    """What preflight needs of the catalog. :class:`~governor_core.model_catalog.ModelCatalog` is the implementation."""

    def price(self, model: str) -> ModelPrice | None: ...


def bind_models(
    schema: LifecycleSchema, models: Mapping[str, str], pricing: ModelPricing
) -> dict[str, str]:
    """Each phase's model id, after checking every tier the phases use is bound and priced.

    ``models`` is the run's tier binding (run configuration: the engine's
    defaults, then the request's). A tier the lifecycle does not declare is an
    error, so a misspelt tier cannot be silently ignored.
    """
    problems: list[str] = []
    declared = set(schema.model_tiers)
    for tier in models:
        if tier not in declared:
            problems.append(
                f"the run binds tier {tier!r}, which the lifecycle does not declare "
                f"(it declares {sorted(declared)})"
            )
    bound: dict[str, str] = {}
    for phase in schema.phases:
        tier = schema.phase_model_tier(phase.id)
        model = models.get(tier)
        if model is None:
            problems.append(f"phase {phase.id!r} uses tier {tier!r}, which binds no model")
            continue
        if pricing.price(model) is None:
            problems.append(
                f"tier {tier!r} binds model {model!r}, which the model catalog cannot price"
            )
            continue
        bound[phase.id] = model
    if problems:
        raise UnpricedModelError("; ".join(sorted(set(problems))))
    return bound
