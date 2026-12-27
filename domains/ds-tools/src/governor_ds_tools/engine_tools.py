"""The engine-only tools ds-tools serves (plan 1.2), named as the domain pack calls them.

The names and result fields follow ``governor_data_science.pack.tools``,
``pack.preflight`` and ``pack.runconfig`` (1.3), and a contract test pins
the served manifest against the pack's catalog. Each is marked
``engine_only`` in the kit's tool marks, so no agent role may hold it.

- Inspection, so the engine never reads the dataset (plan 1.2):
  ``inspect_dataset`` (header, target profile, content fingerprint, schema
  hash), ``check_metric`` (GOVERNOR's ``is_supported_target_metric``) and
  ``get_capabilities`` (optional extras, GOVERNOR's ``_check_goal_deps``).
- Seeding: ``seed_run_config`` writes the ``_config_*`` keys GOVERNOR's
  ``main()`` set from its command line (plan 1.9), and ``get_config`` reads
  them back.
- Ledger reads: ``get_ledger_value`` (GOVERNOR's tool of that name).
- Between-phase actions: ``set_modeling_iteration`` and ``persist_oofs``
  (GOVERNOR's ``persist_oofs_to_disk``) here, plus the two ported tools the
  registry marks engine-only (``restore_unresampled_split`` and
  ``archive_iteration_best_model``).
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import Field

from governor_core.types.json import JsonObject, JsonValue
from governor_ds_tools.ledger import Ledger
from governor_ds_tools.loading import (
    FINGERPRINT_KEY,
    PRIMARY_KEY,
    content_fingerprint,
    schema_hash,
)
from governor_ds_tools.settings import LaunchSettings
from governor_ds_tools.tools._helpers import is_supported_target_metric
from governor_mcp_kit.schemas import ToolFailure, ToolOutput, ToolParams
from governor_mcp_kit.server import KitServer, ToolContext

__all__ = ["ENGINE_TOOL_NAMES", "OPTIONAL_CAPABILITIES", "config_entries", "register_engine_tools"]

OPTIONAL_CAPABILITIES: dict[str, tuple[str, ...]] = {"forecasting": ("prophet", "pmdarima")}
"""Capability name to the modules it needs (GOVERNOR's ``_GOAL_DEPS``)."""

ENGINE_TOOL_NAMES: tuple[str, ...] = (
    "inspect_dataset",
    "check_metric",
    "get_capabilities",
    "seed_run_config",
    "get_config",
    "get_ledger_value",
    "set_modeling_iteration",
    "persist_oofs",
)

# Any, throughout: ledger values are arbitrary Python objects.


class InspectDatasetParams(ToolParams):
    target_col: str | None = Field(default=None, min_length=1)


class CheckMetricParams(ToolParams):
    metric: str = Field(min_length=1, max_length=128)


class NoParams(ToolParams):
    pass


class SeedRunConfigParams(ToolParams):
    """The run's configuration (the pack's ``RunConfig``)."""

    target_col: str = Field(min_length=1)
    group_col: str | None = None
    goal: str = Field(min_length=1)
    metric: str = Field(min_length=1)
    metric_supported: bool = True
    target_score: float | None = None
    report_metrics: list[str] = Field(default_factory=list)


class GetLedgerValueParams(ToolParams):
    key: str = Field(min_length=1, max_length=256)


class SetModelingIterationParams(ToolParams):
    iteration: int = Field(ge=0)


async def _get(ledger: Ledger, key: str) -> Any:
    try:
        return await ledger.get(key)
    except KeyError:
        return None


def _jsonable(value: Any) -> JsonValue:
    """``value`` as JSON, as GOVERNOR's ``json.dumps(value, default=str)`` rendered it."""
    loaded: JsonValue = json.loads(json.dumps(value, default=str))
    return loaded


def target_profile(frame: pd.DataFrame, target_col: str) -> JsonObject | None:
    """The target's non-null values: numeric or not, row and distinct counts."""
    if target_col not in frame.columns:
        return None
    column = frame[target_col]
    # A duplicated column name gives a DataFrame, which pandas-stubs do not allow for.
    if isinstance(column, pd.DataFrame):  # type: ignore[unreachable]  # see above
        return None  # type: ignore[unreachable]  # see above
    values = column.dropna()
    return {
        "numeric": bool(pd.api.types.is_numeric_dtype(values)),
        "n_rows": len(values),
        "n_unique": int(values.nunique()),
    }


def config_entries(params: SeedRunConfigParams) -> dict[str, Any]:
    """The ``_config_*`` keys GOVERNOR's ``main()`` set, from the seeded configuration.

    ``_config_goal`` is new: GOVERNOR's server took ``--goal`` but kept it in
    a global, and plan 1.9 lists the goal among the seeded keys.
    """
    entries: dict[str, Any] = {
        "_config_target_metric": params.metric,
        "_config_target_metric_supported": params.metric_supported,
        "_config_target_col": params.target_col,
        "_config_goal": params.goal,
        # GOVERNOR's _resolve_report_metrics: the goal's list, else the metric.
        "_config_report_metrics": list(params.report_metrics) or [params.metric],
    }
    if params.target_score is not None:
        entries["_config_target_score"] = params.target_score
    if params.group_col:
        entries["_config_group_col"] = params.group_col
    return entries


async def _persist_oofs(ledger: Ledger) -> ToolOutput:
    """GOVERNOR's ``persist_oofs_to_disk``, into the run's results directory."""
    manifest = await _get(ledger, "_oof_manifest")
    if not isinstance(manifest, dict):
        return ToolOutput(message="No OOF predictions to persist.", data={"n_models": 0})
    results_dir = await _get(ledger, "_config_results_dir")
    if not results_dir:
        raise ToolFailure(
            "persist_oofs: this run has no results directory (the container sets it from "
            "MRG_RUN_STORE_ROOT).",
            code="no_results_dir",
        )
    oofs_dir = Path(results_dir) / "oofs"
    oofs_dir.mkdir(parents=True, exist_ok=True)
    saved: list[JsonValue] = []
    for name in manifest.get("models", {}):
        oof_data = await _get(ledger, f"_oof_{name}")
        if not isinstance(oof_data, dict):
            continue
        slug = str(name).replace(" ", "_")
        for array_key in ("y_pred", "y_test", "y_proba", "pred_pred", "pred_proba"):
            if array_key in oof_data:
                np.save(oofs_dir / f"{slug}_{array_key}.npy", np.asarray(oof_data[array_key]))
        saved.append(str(name))
    (oofs_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    return ToolOutput(
        message=f"Persisted OOF arrays for {len(saved)} models to {oofs_dir}",
        data={"n_models": len(saved), "models": saved},
    )


async def _fingerprint(ledger: Ledger, settings: LaunchSettings) -> str:
    stored = await _get(ledger, FINGERPRINT_KEY)
    if isinstance(stored, str) and stored:
        return stored
    # Not loaded through load(), as in some tests: read the files off the event loop.
    return await asyncio.to_thread(content_fingerprint, settings)


def register_engine_tools(kit: KitServer, settings: LaunchSettings) -> None:
    """Add the engine-only tools to ``kit``."""

    @kit.engine_tool(
        params=InspectDatasetParams,
        description="Engine only. The loaded dataset's header, a profile of the target "
        "column, the content fingerprint and the schema hash.",
    )
    async def inspect_dataset(ctx: ToolContext, params: InspectDatasetParams) -> ToolOutput:
        frame = await _get(ctx.ledger, PRIMARY_KEY)
        if not isinstance(frame, pd.DataFrame):
            raise ToolFailure("No primary dataset is loaded.", code="no_dataset")
        profile = target_profile(frame, params.target_col) if params.target_col else None
        columns: list[JsonValue] = [str(c) for c in frame.columns]
        return ToolOutput(
            message=f"dataset: {frame.shape[0]} rows x {frame.shape[1]} columns.",
            data={
                "columns": columns,
                "target": profile,
                "fingerprint": await _fingerprint(ctx.ledger, settings),
                "schema_hash": schema_hash(frame),
                "rows": int(frame.shape[0]),
            },
        )

    @kit.engine_tool(
        params=CheckMetricParams,
        description="Engine only. Whether ds-tools can compute a target metric.",
    )
    async def check_metric(ctx: ToolContext, params: CheckMetricParams) -> ToolOutput:
        supported = is_supported_target_metric(params.metric)
        return ToolOutput(
            message=f"{params.metric} is {'' if supported else 'not '}supported.",
            data={"metric": params.metric, "supported": supported},
        )

    @kit.engine_tool(
        params=NoParams,
        description="Engine only. The optional capabilities this container has installed.",
    )
    async def get_capabilities(ctx: ToolContext, params: NoParams) -> ToolOutput:
        present: list[JsonValue] = []
        missing: JsonObject = {}
        for name, modules in OPTIONAL_CAPABILITIES.items():
            absent: list[JsonValue] = [m for m in modules if importlib.util.find_spec(m) is None]
            if absent:
                missing[name] = absent
            else:
                present.append(name)
        return ToolOutput(
            message=f"Capabilities: {present or 'none'}.",
            data={"capabilities": present, "missing": missing},
        )

    @kit.engine_tool(
        params=SeedRunConfigParams,
        description="Engine only. Write the run's configuration (the _config_* keys).",
    )
    async def seed_run_config(ctx: ToolContext, params: SeedRunConfigParams) -> ToolOutput:
        entries = config_entries(params)
        for key, value in entries.items():
            await ctx.ledger.put(key, value)
        keys: list[JsonValue] = list(entries)
        return ToolOutput(message=f"Seeded {len(keys)} configuration keys.", data={"keys": keys})

    @kit.engine_tool(
        params=NoParams,
        description="Engine only. The run's configuration, as seed_run_config wrote it.",
    )
    async def get_config(ctx: ToolContext, params: NoParams) -> ToolOutput:
        metric = await _get(ctx.ledger, "_config_target_metric")
        target_col = await _get(ctx.ledger, "_config_target_col")
        if not metric or not target_col:
            raise ToolFailure("The run's configuration has not been seeded.", code="not_seeded")
        supported = await _get(ctx.ledger, "_config_target_metric_supported")
        report = await _get(ctx.ledger, "_config_report_metrics")
        config: JsonObject = {
            "target_col": target_col,
            "group_col": await _get(ctx.ledger, "_config_group_col"),
            "goal": await _get(ctx.ledger, "_config_goal"),
            "metric": metric,
            "metric_supported": True if supported is None else bool(supported),
            "target_score": await _get(ctx.ledger, "_config_target_score"),
            "report_metrics": [str(m) for m in report] if isinstance(report, list) else [],
        }
        return ToolOutput(message=json.dumps(config), data=config)

    @kit.engine_tool(
        params=GetLedgerValueParams,
        description="Engine only. A ledger value as JSON; value is null for a missing key.",
    )
    async def get_ledger_value(ctx: ToolContext, params: GetLedgerValueParams) -> ToolOutput:
        keys = await ctx.ledger.list_keys()
        if params.key not in keys:
            return ToolOutput(
                message=f"Key {params.key!r} not found.",
                data={"key": params.key, "found": False, "value": None},
            )
        value = _jsonable(await ctx.ledger.get(params.key))
        return ToolOutput(
            message=json.dumps(value), data={"key": params.key, "found": True, "value": value}
        )

    @kit.engine_tool(
        params=SetModelingIterationParams,
        description="Engine only. Set the Modeling iteration that keys OOF predictions.",
    )
    async def set_modeling_iteration(
        ctx: ToolContext, params: SetModelingIterationParams
    ) -> ToolOutput:
        await ctx.ledger.put("_modeling_iteration", params.iteration)
        return ToolOutput(
            message=f"Modeling iteration set to {params.iteration}",
            data={"iteration": params.iteration},
        )

    @kit.engine_tool(
        params=NoParams,
        description="Engine only. Write OOF prediction arrays and their manifest to the "
        "run's results directory, for cross-run stacking.",
    )
    async def persist_oofs(ctx: ToolContext, params: NoParams) -> ToolOutput:
        return await _persist_oofs(ctx.ledger)
