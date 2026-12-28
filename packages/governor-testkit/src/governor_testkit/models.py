"""A small model catalog for tests that bind made-up model ids.

Production code reads the core's default catalog or a deployment's file
(:mod:`governor_core.model_catalog`). Tests whose scripted models have ids
such as ``model-a`` build a catalog that prices just those.
"""

from __future__ import annotations

from collections.abc import Mapping

from governor_core.model_catalog import ModelCatalog, ModelEntry, ModelPrice

__all__ = ["stub_model_catalog"]


def stub_model_catalog(prices: Mapping[str, ModelPrice]) -> ModelCatalog:
    """A catalog listing each model in ``prices``, with no optional capabilities."""
    return ModelCatalog(
        as_of="test",
        source="governor_testkit.models",
        models=tuple(
            ModelEntry(id=model_id, provider="test", price=price)
            for model_id, price in prices.items()
        ),
    )
