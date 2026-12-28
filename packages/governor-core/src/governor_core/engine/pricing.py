"""The run's first start-up step: every model the run may call has a price.

The model catalog (:mod:`governor_core.model_catalog`, plan 3.2) is the only
price list. The engine rejects a run whose lifecycle names a tier with no
bound model, whose request binds a tier the lifecycle does not declare, or
that binds a model the catalog cannot price or that is not a chat model, as
GOVERNOR's runner rejects an unpriced model, before any paid call.

The engine's default binding is deployment configuration, shared by every
domain a deployment may serve, so it may bind tiers a lifecycle does not
declare: those are unused, not errors (decision record 0025, leak 1). A
deployment that had to bind exactly one domain's tiers would have to know
each domain's lifecycle.
"""

from __future__ import annotations

from collections.abc import Mapping

from governor_core.lifecycle.schema import LifecycleSchema
from governor_core.model_catalog import ModelCatalog, ModelKind, ModelPrice

__all__ = ["ModelPrice", "UnpricedModelError", "bind_models"]


class UnpricedModelError(ValueError):
    """A tier binding is wrong, or its model has no price. The run does not start."""


def bind_models(
    schema: LifecycleSchema,
    models: Mapping[str, str],
    catalog: ModelCatalog,
    *,
    defaults: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Each phase's model id, after checking every tier the phases use is bound and priced.

    ``models`` is the run's own tier binding (the request's), over
    ``defaults`` (the engine's, for every run). A tier in ``models`` that the
    lifecycle does not declare is an error, so a misspelt tier cannot be
    silently ignored. A tier in ``defaults`` that it does not declare is
    another domain's and is skipped; a misspelt default still leaves the
    declared tier unbound, which is an error.
    """
    problems: list[str] = []
    declared = set(schema.model_tiers)
    shared = {tier: model for tier, model in (defaults or {}).items() if tier in declared}
    for tier in models:
        if tier not in declared:
            problems.append(
                f"the run binds tier {tier!r}, which the lifecycle does not declare "
                f"(it declares {sorted(declared)})"
            )
    bound: dict[str, str] = {}
    for phase in schema.phases:
        tier = schema.phase_model_tier(phase.id)
        model = models.get(tier, shared.get(tier))
        if model is None:
            problems.append(f"phase {phase.id!r} uses tier {tier!r}, which binds no model")
            continue
        entry = catalog.get(model)
        if entry is None:
            problems.append(
                f"tier {tier!r} binds model {model!r}, which the model catalog cannot price"
            )
            continue
        if entry.kind is not ModelKind.CHAT:
            problems.append(
                f"tier {tier!r} binds model {model!r}, a {entry.kind.value} model, not a chat model"
            )
            continue
        bound[phase.id] = model
    if problems:
        raise UnpricedModelError("; ".join(sorted(set(problems))))
    return bound
