"""The ``OutcomeTelemetry`` contract: a domain's run-span attributes (span contract, plan 1.6).

``OutcomeTelemetry`` is a domain pack's part, not a port, so it is not in
:data:`~governor_testkit.contracts.CONTRACTS`. Override ``outcome_telemetry``
with the domain's mapping and ``outcomes`` with ``domain_outcome`` values its
outcome builder produces (an empty one is always checked too).
"""

from __future__ import annotations

import pytest

from governor_core.telemetry import OutcomeTelemetry
from governor_core.types.json import JsonObject, JsonValue

__all__ = ["OutcomeTelemetryContract"]


def _storable(value: JsonValue) -> bool:
    """A value every monitor keeps as it is: a scalar, or a list of strings."""
    if isinstance(value, bool | int | float | str):
        return True
    return isinstance(value, list) and all(isinstance(v, str) for v in value)


class OutcomeTelemetryContract:
    @pytest.fixture
    def outcome_telemetry(self) -> OutcomeTelemetry:
        raise NotImplementedError("override outcome_telemetry")

    @pytest.fixture
    def outcomes(self) -> list[JsonObject]:
        raise NotImplementedError("override outcomes with sample domain_outcome values")

    def test_satisfies_the_protocol(self, outcome_telemetry: OutcomeTelemetry) -> None:
        assert isinstance(outcome_telemetry, OutcomeTelemetry)

    def test_attributes_are_governor_names_with_storable_values(
        self, outcome_telemetry: OutcomeTelemetry, outcomes: list[JsonObject]
    ) -> None:
        for outcome in [{}, *outcomes]:
            attributes = outcome_telemetry.run_span_attributes(outcome)
            for key, value in attributes.items():
                assert key.startswith("governor."), key
                assert value is None or _storable(value), (key, value)

    def test_malformed_outcomes_do_not_raise(
        self, outcome_telemetry: OutcomeTelemetry, outcomes: list[JsonObject]
    ) -> None:
        """Observability fails open: every field the samples use, with each
        value of the wrong shape, still maps without raising."""
        wrong: list[JsonValue] = [None, "x", 1.5, True, [], {}, {"k": None}]
        for outcome in outcomes:
            for key in outcome:
                for value in wrong:
                    attributes = outcome_telemetry.run_span_attributes({**outcome, key: value})
                    for name, mapped in attributes.items():
                        assert mapped is None or _storable(mapped), (key, value, name, mapped)

    def test_the_mapping_is_deterministic(
        self, outcome_telemetry: OutcomeTelemetry, outcomes: list[JsonObject]
    ) -> None:
        for outcome in outcomes:
            first = dict(outcome_telemetry.run_span_attributes(outcome))
            assert dict(outcome_telemetry.run_span_attributes(outcome)) == first
