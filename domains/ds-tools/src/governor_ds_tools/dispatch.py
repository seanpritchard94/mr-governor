"""Run one ds-tools tool and turn its result into the kit's ``ToolOutput``.

Every mode (inline, thread job, child job, engine-only) goes through
:func:`run_tool`, so a tool's structured content is the same however it
ran. The fields are the ones the domain pack reads
(``governor_data_science.pack.results``; architecture 7.8), so gates read
fields, never message text:

- **Scores**: a result with metrics carries ``metrics``, the run's
  ``target_metric`` and ``target_score`` (from the seeded configuration),
  ``historic_best`` (``_historic_best_config.target_score``, read after the
  call, as GOVERNOR's specialist did), and the ``model`` and ``target_col``
  that were scored.
- **Shape changes**: when a call writes the dataset it names (or the primary
  ``dataset``), ``shape`` and ``previous_shape`` as ``{"rows", "cols"}``,
  and ``primary`` when that is the primary training frame. GOVERNOR's gate
  parsed ``New shape: (r, c)`` from the message instead.
- **Refusals**: the core's ``refusal_code`` key, from
  :attr:`ToolResult.refusal_code`.
- **Dataset listings**: ``list_datasets`` adds ``datasets``, a list of
  ``{"name", "rows", "cols"}``.

A refusal is not an error result, as in GOVERNOR, where it was an ordinary
message: it must not count toward the consecutive-errors gate.

:func:`run_in_child` is the kit's child-job function for every
:attr:`~governor_ds_tools.registry.Mode.CHILD` tool. It finds the tool by its
parameter model, runs it over a copy of the ledger, and returns the copy's
writes, which the kit applies when the job completes.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Callable, Mapping
from typing import Any

from governor_core.types.json import JsonObject, JsonValue
from governor_core.types.tools import REFUSAL_CODE_KEY
from governor_ds_tools.ledger import DictLedger, Ledger
from governor_ds_tools.registry import TOOLS_BY_PARAMS, DsTool
from governor_ds_tools.results import METRICS_KEY, ToolResult
from governor_mcp_kit.child import ChildOutput
from governor_mcp_kit.schemas import ToolOutput

__all__ = ["PRIMARY_DATASET", "RecordingLedger", "dataset_listing", "run_in_child", "run_tool"]

PRIMARY_DATASET = "dataset"
"""The ledger key of the run's primary training frame (GOVERNOR's convention)."""

# Any, throughout: ledger values are arbitrary Python objects.


class RecordingLedger:
    """A ledger view that remembers which keys a call wrote."""

    def __init__(self, inner: Ledger) -> None:
        self._inner = inner
        self.written: set[str] = set()

    async def get(self, key: str) -> Any:
        return await self._inner.get(key)

    async def put(self, key: str, value: Any) -> None:
        await self._inner.put(key, value)
        self.written.add(key)

    async def list_keys(self) -> list[str]:
        return await self._inner.list_keys()


def _is_table(value: Any) -> bool:
    shape = getattr(value, "shape", None)
    return hasattr(value, "columns") and isinstance(shape, tuple) and len(shape) == 2


async def _value(ledger: Ledger, key: str) -> Any:
    try:
        return await ledger.get(key)
    except KeyError:
        return None


async def _shape(ledger: Ledger, key: str) -> JsonObject | None:
    value = await _value(ledger, key)
    if not _is_table(value):
        return None
    return {"rows": int(value.shape[0]), "cols": int(value.shape[1])}


def _subject(params: Any) -> str | None:
    dataset = getattr(params, "dataset", None)
    return dataset if isinstance(dataset, str) and dataset else None


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


async def _score_fields(ledger: RecordingLedger, params: Any, result: ToolResult) -> JsonObject:
    metrics: dict[str, JsonValue] = {}
    for name, value in (result.metrics or {}).items():
        number = _number(value)
        if number is not None:
            metrics[str(name)] = number
    if not metrics:
        return {}
    fields: JsonObject = {METRICS_KEY: metrics}
    target_metric = await _value(ledger, "_config_target_metric")
    if isinstance(target_metric, str) and target_metric:
        fields["target_metric"] = target_metric
    target_score = _number(await _value(ledger, "_config_target_score"))
    if target_score is not None:
        fields["target_score"] = target_score
    historic = await _value(ledger, "_historic_best_config")
    if isinstance(historic, Mapping):
        best = _number(historic.get("target_score"))
        if best is not None:
            fields["historic_best"] = best
    model = getattr(params, "model", None)
    if isinstance(model, str) and model:
        fields["model"] = model
    elif "model" in ledger.written:
        fields["model"] = "model"
    target_col = getattr(params, "target_col", None)
    if isinstance(target_col, str) and target_col:
        fields["target_col"] = target_col
    return fields


async def _shape_fields(
    ledger: RecordingLedger, subject: str | None, before: Mapping[str, JsonObject | None]
) -> JsonObject:
    written = [key for key in (subject, PRIMARY_DATASET) if key and key in ledger.written]
    if not written:
        return {}
    key = written[0]
    shape = await _shape(ledger, key)
    if shape is None:
        return {}
    fields: JsonObject = {"shape": shape, "dataset": key, "primary": key == PRIMARY_DATASET}
    previous = before.get(key)
    if previous is not None:
        fields["previous_shape"] = previous
    return fields


async def dataset_listing(ledger: Ledger) -> list[JsonValue]:
    """``[{"name", "rows", "cols"}]`` for every frame ``list_datasets`` shows."""
    listing: list[JsonValue] = []
    for key in sorted(await ledger.list_keys()):
        if key.startswith("_config"):
            continue
        shape = await _shape(ledger, key)
        if shape is not None:
            listing.append({"name": key, **shape})
    return listing


async def run_tool(
    tool: DsTool, ledger: Ledger, params: Any, progress: Callable[[str], None]
) -> ToolOutput:
    """Run ``tool`` on ``ledger`` and return its output with its structured fields."""
    recorder = RecordingLedger(ledger)
    subject = _subject(params)
    before = {
        key: await _shape(ledger, key) for key in {subject, PRIMARY_DATASET} if key is not None
    }
    result = await tool.run(recorder, params, progress)
    data: JsonObject = dict(result.data)
    data.update(await _score_fields(recorder, params, result))
    data.update(await _shape_fields(recorder, subject, before))
    if tool.name == "list_datasets":
        data["datasets"] = await dataset_listing(recorder)
    if result.refusal_code:
        data[REFUSAL_CODE_KEY] = result.refusal_code
    return ToolOutput(message=result.message, data=data)


def run_in_child(
    inputs: Mapping[str, Any], params: Any, progress: Callable[[str], None]
) -> ChildOutput:
    """The kit's child function for every child-mode tool (decision record 0005)."""
    tool = TOOLS_BY_PARAMS[type(params)]
    ledger = DictLedger(inputs)
    output = asyncio.run(run_tool(tool, ledger, params, progress))
    return ChildOutput(output=output, writes=ledger.writes)
