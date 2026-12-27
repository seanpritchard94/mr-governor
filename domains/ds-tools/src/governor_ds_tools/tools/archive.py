"""Per-iteration best-model archive.

The engine snapshots ``best_model`` into a versioned ``_iteration_best_model_N``
slot at every Modeling-phase exit. The Tuning phase later blends those
snapshots via ``blend_iteration_models`` — each was fit on a different
feature set, so the blend captures decorrelation the within-iteration
``stack_models`` can't reach. See ``designs/cross-iteration-blending.md``.
"""

from __future__ import annotations

import contextlib
import re
from typing import TYPE_CHECKING, Any

from governor_ds_tools.results import ToolResult
from governor_ds_tools.schemas import ArchiveIterationBestModelParams

if TYPE_CHECKING:
    from governor_ds_tools.ledger import Ledger

# Versioned archive slots are named ``_iteration_best_model_<n>``. The
# companion config snapshot is ``_iteration_best_model_<n>_config``.
_ITER_SLOT_RE = re.compile(r"^_iteration_best_model_(\d+)$")


async def archive_iteration_best_model(
    ledger: Ledger,
    params: ArchiveIterationBestModelParams,
) -> ToolResult:
    """Copy the current ``best_model`` (+ its config) into *params.slot*.

    No-op when no ``best_model`` exists yet (an early Modeling exit that
    never produced a fit). Idempotent: re-archiving the same slot just
    overwrites it, which is what a backtrack-then-rerun of the same
    Modeling iteration should do.
    """
    try:
        best = await ledger.get("best_model")
    except KeyError:
        return ToolResult(message="No best_model to archive at this exit.")
    if best is None:
        return ToolResult(message="No best_model to archive at this exit.")

    config: dict[str, Any] | None = None
    with contextlib.suppress(KeyError):
        config = await ledger.get("_best_config")

    await ledger.put(params.slot, best)
    await ledger.put(params.slot + "_config", config)

    score_note = ""
    if isinstance(config, dict):
        score = config.get("target_score")
        metric = config.get("target_metric")
        if isinstance(score, (int, float)) and isinstance(metric, str):
            score_note = f" ({metric}={float(score):.4f})"
    return ToolResult(message=f"Archived best_model -> {params.slot}{score_note}.")


async def discover_iteration_archives(
    ledger: Ledger,
) -> list[tuple[int, Any, dict[str, Any] | None]]:
    """Return ``(iteration_n, model, config)`` for every archived slot.

    Sorted ascending by iteration number. Slots whose model is missing /
    None are skipped — a snapshot taken before any fit landed has no
    usable model. The config may be ``None`` when ``_best_config`` wasn't
    set at archive time; callers that need feature columns must tolerate
    that.
    """
    keys = await ledger.list_keys()
    out: list[tuple[int, Any, dict[str, Any] | None]] = []
    for key in keys:
        m = _ITER_SLOT_RE.match(key)
        if m is None:
            continue
        iter_n = int(m.group(1))
        try:
            model = await ledger.get(key)
        except KeyError:
            continue
        if model is None:
            continue
        config: dict[str, Any] | None = None
        with contextlib.suppress(KeyError):
            raw = await ledger.get(key + "_config")
            if isinstance(raw, dict):
                config = raw
        out.append((iter_n, model, config))
    out.sort(key=lambda t: t[0])
    return out
