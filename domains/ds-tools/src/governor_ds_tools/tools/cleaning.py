"""Cleaning tool implementations."""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from governor_ds_tools.results import ToolResult
from governor_ds_tools.schemas import (
    AddPercentileIndicatorParams,
    AugmentWithExternalParams,
    BinarizeTargetParams,
    CastDtypeParams,
    ConcatTrainTestParams,
    DropColsParams,
    ImputeKnnParams,
    ImputeNullsParams,
    ReConcatParams,
    ReplaceValuesParams,
    SplitOffUnlabelledParams,
    WinsorizeColumnsParams,
)

if TYPE_CHECKING:
    from governor_ds_tools.ledger import Ledger


async def impute_nulls(ledger: Ledger, params: ImputeNullsParams) -> ToolResult:
    """Impute missing values in the dataset.

    When ``treat_values_as_null`` is supplied, each listed value is
    coerced to NaN in the target columns before the imputation strategy
    runs. This is the single-shot fix for sentinels that survived
    ``cast_dtype(errors='coerce')``, e.g. a numeric ``0`` meaning
    "missing" in cholesterol, or a stray ``-9`` the README warned about.
    """
    from governor_ds_tools.tools._helpers import record_dataset_mutation

    df: pd.DataFrame = (await ledger.get(params.dataset)).copy()
    cols = params.columns if params.columns else df.columns[df.isnull().any()].tolist()

    pre_nulls_added = 0
    if params.treat_values_as_null:
        for c in cols:
            if c not in df.columns:
                continue
            before = int(df[c].isna().sum())
            orig_kind = df[c].dtype.kind
            # Use pd.Series.replace so both numeric literals and string
            # sentinels are matched against the raw column values, even
            # when the column is object-typed.
            df[c] = df[c].replace(params.treat_values_as_null, pd.NA)
            # replace can yield object dtype when pd.NA is inserted
            # into a previously-numeric column. Cast back so downstream
            # strategies see a numeric column.
            if df[c].dtype == "object" and orig_kind in ("i", "u", "f"):
                df[c] = pd.to_numeric(df[c], errors="coerce")
            after = int(df[c].isna().sum())
            pre_nulls_added += max(0, after - before)

    if params.strategy == "drop_rows":
        before = len(df)
        df = df.dropna(subset=cols)
        after = len(df)
        msg = f"Dropped {before - after} rows with nulls in {cols}."
    elif params.strategy == "mode":
        for c in cols:
            mode_val = df[c].mode()
            if len(mode_val) > 0:
                df[c] = df[c].fillna(mode_val.iloc[0])
        msg = f"Imputed nulls with mode in {cols}."
    elif params.strategy == "constant":
        if params.fill_value is None:
            return ToolResult(
                message=(
                    "Error: strategy='constant' requires fill_value "
                    "(e.g. fill_value='No_Holiday' for a categorical "
                    "column where NaN means 'not applicable')."
                ),
            )
        for c in cols:
            df[c] = df[c].fillna(params.fill_value)
        msg = f"Imputed nulls with constant {params.fill_value!r} in {cols}."
    else:
        for c in cols:
            if df[c].dtype.kind in ("f", "i"):
                fill_val = df[c].mean() if params.strategy == "mean" else df[c].median()
                df[c] = df[c].fillna(fill_val)
        msg = f"Imputed nulls with {params.strategy} in {cols}."

    await ledger.put(params.dataset, df)
    await record_dataset_mutation(
        ledger,
        "impute_nulls",
        params,
        reason=f"impute_nulls rewrote {cols} with {params.strategy!r}",
    )
    # Report nulls remaining in the columns we actually operated on:
    # not the dataset-wide aggregate, which is what the old "Remaining
    # nulls: N" message returned. The 2026-04-22 run's log showed a
    # column-targeted impute reporting ~1.1M remaining nulls (the
    # dataset-wide total), which read as a failed imputation when it
    # had actually succeeded on the requested column.
    remaining_in_cols = int(df[cols].isnull().sum().sum())
    coerced_note = (
        f" Coerced {pre_nulls_added} value(s) to NaN via "
        f"treat_values_as_null={params.treat_values_as_null} before imputing."
        if pre_nulls_added
        else ""
    )
    return ToolResult(
        message=f"{msg}{coerced_note} Remaining nulls in {cols}: {remaining_in_cols}.",
    )


# sklearn's KNNImputer is O(n²) in compute (chunked pairwise distances),
# so the cost climbs fast. 50K × ~10 features runs in ~25s on modern
# hardware, comfortably under the MCP client's 5-min read timeout.
# 100K starts to approach that limit; larger sizes reliably trip it.
_IMPUTE_KNN_MAX_ROWS = 50_000


async def impute_knn(ledger: Ledger, params: ImputeKnnParams) -> ToolResult:
    """Impute missing values using k-nearest-neighbors on the other columns.

    Preserves local structure where mode/median collapses the column
    onto a single statistic, particularly valuable for high-
    missingness medical columns (e.g. heart-disease ``ca`` at 66%,
    ``thal`` at 53%) where the observed-value distribution carries
    signal that simple imputation erases.
    """
    from sklearn.impute import KNNImputer

    from governor_ds_tools.tools._helpers import record_dataset_mutation

    df: pd.DataFrame = (await ledger.get(params.dataset)).copy()

    # Row-count guard. KNNImputer.fit_transform computes an O(n²)
    # pairwise-distance matrix, on the 2026-04-22 store-sales run
    # (3,000,888 rows × ~10 numeric columns) it stalled past the MCP
    # client's 5-minute read timeout, which tore down the whole
    # session mid-workflow. At this scale KNN also stops being useful:
    # neighborhoods dissolve into noise. Gate at 100K rows and point
    # callers to impute_nulls for larger frames.
    if len(df) > _IMPUTE_KNN_MAX_ROWS:
        return ToolResult(
            message=(
                f"Error: impute_knn refuses {len(df):,} rows (max: "
                f"{_IMPUTE_KNN_MAX_ROWS:,}). KNN distance computation is "
                f"O(n²), it stalls the tool server on large frames and the "
                f"neighborhoods become meaningless at this scale. Use "
                f"impute_nulls(strategy='median') for numeric columns or "
                f"impute_nulls(strategy='mode') for categoricals instead."
            ),
        )

    # Convert sentinel literals to NaN in place so the imputer sees them.
    pre_nulls_added = 0
    target_cols = params.columns
    if params.treat_values_as_null:
        scan_cols = target_cols or list(df.columns)
        for c in scan_cols:
            if c not in df.columns:
                continue
            before = int(df[c].isna().sum())
            orig_kind = df[c].dtype.kind
            df[c] = df[c].replace(params.treat_values_as_null, pd.NA)
            if df[c].dtype == "object" and orig_kind in ("i", "u", "f"):
                df[c] = pd.to_numeric(df[c], errors="coerce")
            after = int(df[c].isna().sum())
            pre_nulls_added += max(0, after - before)

    # KNNImputer requires fully-numeric input. Collect the numeric
    # columns that actually have NaN; non-numeric columns can't be
    # imputed this way and should route through impute_nulls(mode).
    # The reserved _row_uid identity column is excluded: a monotone
    # 0..n int64 column dominates the unscaled Euclidean distances and
    # would degenerate "nearest neighbors" toward file-order adjacency.
    from governor_ds_tools.tools._helpers import _ROW_UID_COLUMN

    numeric_df = df.select_dtypes(include="number").drop(
        columns=[_ROW_UID_COLUMN],
        errors="ignore",
    )
    if numeric_df.shape[1] == 0:
        return ToolResult(
            message=(
                "Error: impute_knn needs numeric columns. The dataset has "
                "none, cast string columns first with cast_dtype."
            ),
        )

    if target_cols:
        missing_cols = [c for c in target_cols if c not in df.columns]
        if missing_cols:
            return ToolResult(
                message=(
                    f"Error: columns not found in {params.dataset!r}: "
                    f"{missing_cols}. Available: {list(df.columns)}"
                ),
            )
        non_numeric = [c for c in target_cols if c not in numeric_df.columns]
        if non_numeric:
            return ToolResult(
                message=(
                    f"Error: impute_knn cannot impute non-numeric "
                    f"columns: {non_numeric}. Cast them first with "
                    f"cast_dtype or route through impute_nulls(mode)."
                ),
            )

    imputer = KNNImputer(
        n_neighbors=params.n_neighbors,
        weights=params.weights,
    )
    # Fit on the entire numeric frame so the neighborhood is informed
    # by all available signal, not just the columns being imputed.
    imputed = imputer.fit_transform(numeric_df)
    imputed_df = pd.DataFrame(
        imputed,
        columns=numeric_df.columns,
        index=numeric_df.index,
    )

    # Write back only the target columns (or every numeric column with
    # NaN when columns=None). Preserves untouched columns' dtypes:
    # KNNImputer returns float64 universally.
    cols_to_write = (
        target_cols
        if target_cols is not None
        else [c for c in numeric_df.columns if numeric_df[c].isna().any()]
    )
    imputed_counts: list[tuple[str, int]] = []
    for c in cols_to_write:
        if c not in imputed_df.columns:
            continue
        filled = int(df[c].isna().sum())
        df[c] = imputed_df[c].astype(df[c].dtype, errors="ignore")
        imputed_counts.append((c, filled))

    await ledger.put(params.dataset, df)
    await record_dataset_mutation(
        ledger,
        "impute_knn",
        params,
        reason=(
            f"impute_knn filled {sum(n for _, n in imputed_counts)} value(s) "
            f"across {len(imputed_counts)} column(s)"
        ),
    )

    total_filled = sum(n for _, n in imputed_counts)
    detail = ", ".join(f"{c}={n}" for c, n in imputed_counts) or "(none)"
    coerced = (
        f" Coerced {pre_nulls_added} sentinel value(s) to NaN via "
        f"treat_values_as_null={params.treat_values_as_null} first."
        if pre_nulls_added
        else ""
    )
    return ToolResult(
        message=(
            f"KNN-imputed {total_filled} value(s) using k={params.n_neighbors}, "
            f"weights={params.weights!r}. Per-column fills: {detail}.{coerced}"
        ),
    )


async def replace_values(
    ledger: Ledger,
    params: ReplaceValuesParams,
) -> ToolResult:
    """Replace literal values in a column with NaN (default) or a target value.

    Use for sentinel cleanup the typing path can't reach, e.g. ``chol=0``
    in the heart-disease dataset, where the value is physiologically
    impossible but numerically valid. For remapping labels, pass an
    explicit ``to`` value instead of leaving it null.
    """
    import numpy as np

    from governor_ds_tools.tools._helpers import record_dataset_mutation

    df: pd.DataFrame = (await ledger.get(params.dataset)).copy()

    if params.column not in df.columns:
        return ToolResult(
            message=(
                f"Error: column {params.column!r} not found in "
                f"{params.dataset!r}. Available: {list(df.columns)}"
            ),
        )

    # Validate that exactly one call shape was used.
    if params.mapping is not None and params.values is not None:
        return ToolResult(
            message=(
                "Error: replace_values accepts either `values`+`to` OR "
                "`mapping`, not both. Use `values`/`to` for sentinel "
                "cleanup (one replacement value); use `mapping` for "
                "ordinal remapping with per-original targets."
            ),
        )
    if params.mapping is None and params.values is None:
        return ToolResult(
            message=(
                "Error: replace_values needs either `values`=[...] (with "
                "optional `to=...`) for sentinel cleanup, or "
                "`mapping`={original: replacement, ...} for ordinal remapping."
            ),
        )

    series = df[params.column]
    before_nulls = int(series.isna().sum())
    orig_kind = series.dtype.kind

    if params.mapping is not None:
        # Multi-target remapping. Build the replace() input so pandas
        # maps each original to its distinct target in a single pass.
        # Unmapped values are preserved untouched (not coerced to NaN),
        # which is the useful default for ordinal encoding.
        mapping_input: dict[Any, Any] = dict(params.mapping)
        before_matches = int(series.isin(mapping_input.keys()).sum())
        replaced_series = series.replace(mapping_input)
        change_desc = f"per `mapping` ({len(mapping_input)} keys)"
    else:
        # Sentinel cleanup shape: values[] with a single `to` (or NaN).
        # The earlier validation guaranteed values is not None here, but
        # narrow explicitly for the type checker.
        values_list = params.values or []
        target: Any = np.nan if params.to is None else params.to
        before_matches = int(series.isin(values_list).sum())
        replaced_series = series.replace(values_list, target)
        change_desc = (
            f"with NaN (+{max(0, int(replaced_series.isna().sum()) - before_nulls)} "
            f"new nulls, call impute_nulls next to fill them)"
            if params.to is None
            else f"with {params.to!r}"
        )

    # Preserve numeric dtype when NaN is the target, pandas' replace
    # upgrades to object if the original was an integer column, which
    # would break downstream numeric tools.
    dtype_promoted = False
    if replaced_series.dtype == "object" and orig_kind in ("i", "u", "f"):
        replaced_series = pd.to_numeric(replaced_series, errors="coerce")
    elif (
        params.mapping is not None
        and replaced_series.dtype == "object"
        and params.mapping
        and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) for v in params.mapping.values()
        )
    ):
        # String → numeric remap. pandas.Series.replace leaves these as
        # object dtype, which then no-ops impute_nulls(mean) and burns
        # a follow-up cast_dtype call. If every mapping target is
        # numeric AND nothing in the column is non-numeric after the
        # remap, promote to float64 here. The no-new-NaNs check guards
        # against silently turning unmapped string categories into
        # NaN, if any survive, we leave the column as object and let
        # the caller decide.
        before_na = int(replaced_series.isna().sum())
        numeric = pd.to_numeric(replaced_series, errors="coerce")
        if int(numeric.isna().sum()) == before_na:
            replaced_series = numeric
            dtype_promoted = True
    elif (
        params.mapping is not None
        and orig_kind not in ("i", "u", "f")
        and pd.api.types.is_numeric_dtype(replaced_series)
    ):
        # pandas 2 infers the numeric dtype inside replace itself (pandas 3,
        # which GOVERNOR ran, leaves object dtype for the branch above), so
        # the remap promoted the column all the same: say so (record 0007).
        dtype_promoted = True
    df[params.column] = replaced_series

    await ledger.put(params.dataset, df)
    await record_dataset_mutation(
        ledger,
        "replace_values",
        params,
        reason=f"replace_values rewrote {params.column!r} ({before_matches} rows)",
    )

    promoted_note = f" Dtype promoted to {df[params.column].dtype}." if dtype_promoted else ""
    if params.mapping is not None:
        return ToolResult(
            message=(
                f"Remapped {before_matches} row(s) in {params.column!r} "
                f"{change_desc}. Unmapped values preserved.{promoted_note}"
            ),
        )
    return ToolResult(
        message=(
            f"Replaced {before_matches} occurrence(s) of {params.values} "
            f"in {params.column!r} {change_desc}."
        ),
    )


async def add_percentile_indicator(
    ledger: Ledger,
    params: AddPercentileIndicatorParams,
) -> ToolResult:
    """Add a binary 0/1 flag column marking rows above/below a threshold.

    Pairs with ``winsorize_columns``: run this FIRST to preserve the
    extreme-tail signal as a feature, then winsorize to clip the same
    values out of the source column. Without the indicator, winsorize
    erases the safety-car / red-flag signal entirely.

    Percentile mode (``quantile``) computes the threshold from the
    column itself; hard-limit mode (``threshold``) uses an explicit
    value. The two modes are mutually exclusive.
    """
    from governor_ds_tools.tools._helpers import record_dataset_mutation

    df: pd.DataFrame = (await ledger.get(params.dataset)).copy()

    if params.column not in df.columns:
        return ToolResult(
            message=(
                f"Error: column {params.column!r} not found in "
                f"{params.dataset!r}. Available: {list(df.columns)}"
            ),
        )

    has_quantile = params.quantile is not None
    has_threshold = params.threshold is not None
    if has_quantile and has_threshold:
        return ToolResult(
            message=(
                "Error: add_percentile_indicator accepts either "
                "`quantile` (percentile mode) OR `threshold` (hard-limit "
                "mode), not both. Pick one per call."
            ),
        )
    if not has_quantile and not has_threshold:
        return ToolResult(
            message=(
                "Error: add_percentile_indicator needs either `quantile` "
                "in (0, 1) for percentile mode, or `threshold` for hard-"
                "limit mode."
            ),
        )

    series = df[params.column]
    if series.dtype.kind not in ("i", "u", "f"):
        return ToolResult(
            message=(
                f"Error: column {params.column!r} has dtype "
                f"{series.dtype}, add_percentile_indicator only operates "
                f"on numeric columns. Cast it with cast_dtype first if "
                f"appropriate."
            ),
        )

    if has_quantile:
        q = params.quantile
        if q is None or not (0.0 < q < 1.0):
            return ToolResult(
                message=(
                    f"Error: quantile={params.quantile} must be in "
                    f"(0.0, 1.0). 0.99 names the 99th percentile; 0.01 "
                    f"names the 1st."
                ),
            )
        bound = float(series.quantile(q))
        pct_int = round(q * 100)
        bound_desc = f"p{pct_int}={bound:.4f}"
        default_suffix = f"{params.direction}_p{pct_int}"
    else:
        bound = float(params.threshold)  # type: ignore[arg-type]  # validated as numeric above, as GOVERNOR
        bound_desc = f"threshold={bound:.4f}"
        default_suffix = f"{params.direction}_{params.threshold}"

    output_name = (
        params.output_name
        if params.output_name is not None
        else f"{params.column}_{default_suffix}"
    )
    if output_name in df.columns:
        return ToolResult(
            message=(
                f"Error: output_name {output_name!r} already exists in "
                f"the dataset. Pass an explicit ``output_name`` to "
                f"override or drop the existing column first."
            ),
        )

    # Inclusive on the threshold matches what the LLM expects from
    # the README's "top 1%" framing, a row exactly at the p99 cut
    # should be in the indicator set, not just-below it.
    mask = series >= bound if params.direction == "above" else series <= bound

    # NaN cells default to 0, Series comparisons return False on NaN
    # already, but make the intent explicit so the indicator dtype
    # stays integer.
    indicator = mask.fillna(False).astype(int)
    df[output_name] = indicator

    await ledger.put(params.dataset, df)
    await record_dataset_mutation(
        ledger,
        "add_percentile_indicator",
        params,
        reason=(
            f"add_percentile_indicator added {output_name!r} ({params.direction} {bound_desc})"
        ),
    )

    n_flagged = int(indicator.sum())
    pct_flagged = (n_flagged / len(df)) if len(df) else 0.0
    return ToolResult(
        message=(
            f"Added binary indicator {output_name!r}: "
            f"{n_flagged:,} of {len(df):,} rows ({pct_flagged:.1%}) "
            f"flagged where {params.column!r} is {params.direction} "
            f"{bound_desc}."
        ),
    )


async def winsorize_columns(
    ledger: Ledger,
    params: WinsorizeColumnsParams,
) -> ToolResult:
    """Clip numeric column tails by percentile or hard limits.

    Percentile mode: ``lower_quantile`` / ``upper_quantile`` compute the
    matching quantile per column and clip values outside the band to
    the band edge. Hard-limit mode: ``clip_min`` / ``clip_max`` apply
    fixed bounds directly. The two modes are mutually exclusive, pass
    one pair per call. Either bound is optional within a mode (e.g.
    only ``upper_quantile=0.99`` clips the right tail only).

    Use when extreme outliers distort tree-model split candidates or
    log_transform's distribution, replace_values can't match a range,
    and dropping rows costs class-balance signal. The 2026-05-17 F1
    pit-stop run hit this on LapTime (s) (max 2507s vs mean 91s, from
    safety-car / red-flag laps) and surfaced it as a tool_request.
    """
    from governor_ds_tools.tools._helpers import (
        record_dataset_mutation,
        reserved_column_refusal,
    )

    refusal = reserved_column_refusal(params.columns, "winsorize_columns")
    if refusal:
        return ToolResult(message=refusal)

    df: pd.DataFrame = (await ledger.get(params.dataset)).copy()

    missing = [c for c in params.columns if c not in df.columns]
    if missing:
        return ToolResult(
            message=(
                f"Error: columns {missing} not found in {params.dataset!r}. "
                f"Available: {list(df.columns)}"
            ),
        )

    has_pct = params.lower_quantile is not None or params.upper_quantile is not None
    has_hard = params.clip_min is not None or params.clip_max is not None
    if has_pct and has_hard:
        return ToolResult(
            message=(
                "Error: winsorize_columns accepts either percentile bounds "
                "(lower_quantile/upper_quantile) OR hard limits "
                "(clip_min/clip_max), not both. Pick one mode per call."
            ),
        )
    if not has_pct and not has_hard:
        return ToolResult(
            message=(
                "Error: winsorize_columns needs at least one bound. Pass "
                "lower_quantile/upper_quantile (percentile mode, e.g. "
                "0.01/0.99) or clip_min/clip_max (hard-limit mode, e.g. "
                "-100/200)."
            ),
        )

    if has_pct:
        if params.lower_quantile is not None and not (0.0 <= params.lower_quantile < 1.0):
            return ToolResult(
                message=(
                    f"Error: lower_quantile={params.lower_quantile} must be "
                    f"in [0.0, 1.0). It names the bottom clip point, e.g. "
                    f"0.01 clips values below the 1st percentile."
                ),
            )
        if params.upper_quantile is not None and not (0.0 < params.upper_quantile <= 1.0):
            return ToolResult(
                message=(
                    f"Error: upper_quantile={params.upper_quantile} must be "
                    f"in (0.0, 1.0]. It names the top clip point, e.g. "
                    f"0.99 clips values above the 99th percentile."
                ),
            )
        if (
            params.lower_quantile is not None
            and params.upper_quantile is not None
            and params.lower_quantile >= params.upper_quantile
        ):
            return ToolResult(
                message=(
                    f"Error: lower_quantile={params.lower_quantile} >= "
                    f"upper_quantile={params.upper_quantile} would produce "
                    f"an empty or inverted band. lower_quantile must be "
                    f"strictly less than upper_quantile."
                ),
            )

    if has_hard and (
        params.clip_min is not None
        and params.clip_max is not None
        and params.clip_min >= params.clip_max
    ):
        return ToolResult(
            message=(
                f"Error: clip_min={params.clip_min} >= clip_max="
                f"{params.clip_max}. clip_min must be strictly less than "
                f"clip_max."
            ),
        )

    per_col_changes: dict[str, int] = {}
    for col in params.columns:
        series = df[col]
        if series.dtype.kind not in ("i", "u", "f"):
            return ToolResult(
                message=(
                    f"Error: column {col!r} has dtype {series.dtype}, "
                    f"winsorize_columns only operates on numeric columns. "
                    f"Cast it with cast_dtype first if appropriate."
                ),
            )

        if has_pct:
            lower = (
                float(series.quantile(params.lower_quantile))
                if params.lower_quantile is not None
                else None
            )
            upper = (
                float(series.quantile(params.upper_quantile))
                if params.upper_quantile is not None
                else None
            )
        else:
            lower = params.clip_min
            upper = params.clip_max

        clipped = series.clip(lower=lower, upper=upper)
        # Count only the rows where the value actually moved; equality on
        # NaN returns NaN, which we want to treat as "unchanged".
        moved = int(((series != clipped) & series.notna()).sum())
        per_col_changes[col] = moved
        df[col] = clipped

    await ledger.put(params.dataset, df)
    await record_dataset_mutation(
        ledger,
        "winsorize_columns",
        params,
        reason=(f"winsorize_columns clipped tails of {list(params.columns)}"),
    )

    mode_desc = (
        f"percentile mode (lower={params.lower_quantile}, upper={params.upper_quantile})"
        if has_pct
        else f"hard-limit mode (min={params.clip_min}, max={params.clip_max})"
    )
    total = sum(per_col_changes.values())
    return ToolResult(
        message=(
            f"Winsorized {len(params.columns)} column(s) in {mode_desc}. "
            f"Clipped {total} cell(s) total (per-column: {per_col_changes})."
        ),
    )


async def drop_columns(ledger: Ledger, params: DropColsParams) -> ToolResult:
    """Drop columns from the dataset."""
    # Refuse to touch reserved bookkeeping columns (`_split` marks the
    # transductive train/test halves; `_row_uid` pins holdout row
    # identity). One refusal names every reserved column requested so
    # the caller fixes the list in a single round-trip.
    from governor_ds_tools.tools._helpers import (
        record_dataset_mutation,
        reserved_column_refusal,
    )

    refusal = reserved_column_refusal(params.columns, "drop_columns")
    if refusal:
        return ToolResult(message=refusal)

    df: pd.DataFrame = (await ledger.get(params.dataset)).copy()
    df = df.drop(columns=params.columns, errors="ignore")
    await ledger.put(params.dataset, df)
    await record_dataset_mutation(
        ledger,
        "drop_columns",
        params,
        reason=f"drop_columns removed {params.columns}",
    )
    return ToolResult(
        message=f"Dropped columns {params.columns}. Remaining columns: {list(df.columns)}.",
    )


async def binarize_target(
    ledger: Ledger,
    params: BinarizeTargetParams,
) -> ToolResult:
    """Collapse a multi-class target into a 0/1 column in place.

    Preserves the original column as ``{column}_orig`` so the agent can
    inspect or revert if the binary framing underperforms.
    """
    from governor_ds_tools.tools._helpers import record_dataset_mutation

    df: pd.DataFrame = (await ledger.get(params.dataset)).copy()

    if params.column not in df.columns:
        return ToolResult(
            message=(f"Error: column {params.column!r} not found. Available: {list(df.columns)}"),
        )

    original = df[params.column]
    orig_classes = sorted(original.dropna().unique().tolist())

    if params.rule == "gt_zero":
        try:
            numeric = pd.to_numeric(original, errors="raise")
        except (TypeError, ValueError) as exc:
            return ToolResult(
                message=(
                    f"Error: rule='gt_zero' requires a numeric target but "
                    f"{params.column!r} is {original.dtype}. Cast it first "
                    f"with cast_dtype(errors='coerce'), or use rule='custom' "
                    f"with an explicit mapping. Details: {exc}"
                ),
            )
        binarized = (numeric > 0).astype(int)
    else:  # custom
        if not params.mapping:
            return ToolResult(
                message=(
                    "Error: rule='custom' requires a non-empty mapping "
                    "from original label → 0 or 1."
                ),
            )

        # params.mapping is typed dict[str, object] through OptionalDict;
        # values are 0/1 but may arrive as Python int/float/str. Narrow
        # to a single int per value via a typed coercion helper.
        def _to_int(v: object) -> int:
            if isinstance(v, bool):
                return int(v)
            if isinstance(v, (int, float)):
                return int(v)
            if isinstance(v, str):
                return int(float(v))
            raise TypeError(
                f"Mapping value must be int/float/str, got {type(v).__name__}",
            )

        mapping: dict[str, int] = {k: _to_int(v) for k, v in params.mapping.items()}

        # Keys in JSON always arrive as strings; allow the mapping to use
        # either the string or native type of the underlying values.
        def _lookup(val: object) -> int | float:
            if isinstance(val, str) and val in mapping:
                return mapping[val]
            str_key = str(val)
            if str_key in mapping:
                return mapping[str_key]
            return float("nan")

        binarized = original.map(_lookup)
        if binarized.isna().any():
            unmapped = sorted({v for v in original.unique() if _lookup(v) != _lookup(v)})
            return ToolResult(
                message=(
                    f"Error: rule='custom' mapping missing entries for "
                    f"value(s) {unmapped}. Mapping must cover every label "
                    f"that appears in {params.column!r}."
                ),
            )
        binarized = binarized.astype(int)

    orig_key = f"{params.column}_orig"
    df[orig_key] = original
    df[params.column] = binarized
    await ledger.put(params.dataset, df)
    # training_only: the target column doesn't exist on prediction-time
    # rows, so binarize is not replayed at inference. The model itself
    # already emits 0/1 predictions.
    await record_dataset_mutation(
        ledger,
        "binarize_target",
        params,
        reason=f"binarize_target collapsed {params.column!r} to 0/1",
        training_only=True,
    )

    counts = binarized.value_counts().to_dict()
    return ToolResult(
        message=(
            f"Binarized '{params.column}' with rule={params.rule!r}. "
            f"Original preserved as {orig_key!r}. "
            f"Original classes: {orig_classes}. "
            f"New distribution: {dict(sorted(counts.items()))}."
        ),
    )


async def cast_dtype(ledger: Ledger, params: CastDtypeParams) -> ToolResult:
    """Cast a column to a different dtype (datetime, int, float, str, category).

    When ``errors='coerce'`` is set on a numeric or datetime target, this
    routes through ``pd.to_numeric`` / ``pd.to_datetime`` so sentinel
    strings like ``'?'`` become ``NaN`` instead of crashing the cast.
    The resulting column can then be imputed with ``impute_nulls``. For
    ``str`` / ``category`` targets the ``errors`` setting has no effect
    because those casts never raise on the inputs we see.
    """
    from governor_ds_tools.tools._helpers import record_dataset_mutation

    df: pd.DataFrame = (await ledger.get(params.dataset)).copy()

    if params.column not in df.columns:
        return ToolResult(
            message=f"Error: column {params.column!r} not found. Available: {list(df.columns)}"
        )

    coerced_count = 0
    if params.dtype == "datetime":
        if params.errors == "coerce":
            before_na = int(df[params.column].isna().sum())
            df[params.column] = pd.to_datetime(df[params.column], errors="coerce")
            coerced_count = int(df[params.column].isna().sum()) - before_na
        else:
            df[params.column] = pd.to_datetime(df[params.column])
    elif params.dtype == "category":
        df[params.column] = df[params.column].astype("category")
    elif params.dtype in ("int", "float") and params.errors == "coerce":
        # pd.to_numeric handles the coercion; the astype below normalises
        # to the user-requested dtype. For integer targets we use the
        # nullable Int64 so NaN survives, the caller can then impute.
        before_na = int(df[params.column].isna().sum())
        numeric = pd.to_numeric(df[params.column], errors="coerce")
        coerced_count = int(numeric.isna().sum()) - before_na
        if params.dtype == "int":
            df[params.column] = numeric.astype("Int64")
        else:
            df[params.column] = numeric.astype("float64")
    else:
        df[params.column] = df[params.column].astype(params.dtype)

    await ledger.put(params.dataset, df)
    await record_dataset_mutation(
        ledger,
        "cast_dtype",
        params,
        reason=f"cast_dtype changed {params.column!r} to {params.dtype}",
    )
    coerce_note = (
        f" {coerced_count} unparseable value(s) coerced to NaN, "
        f"call impute_nulls next to handle them."
        if coerced_count > 0
        else ""
    )
    return ToolResult(
        message=(
            f"Cast '{params.column}' to {params.dtype}. "
            f"Dtype is now {df[params.column].dtype}.{coerce_note}"
        ),
    )


# ---------------------------------------------------------------------------
# Transductive-FE support: unify labelled train + unlabelled holdout into one
# panel, do FE once, then split apart before Modeling. Motivated by the
# 2026-05-28 s6e5 run that demonstrated "spray every FE op on both frames"
# produces incompatible encoder mappings, mismatched percentile thresholds,
# and lag features that miss interleaved siblings.
# ---------------------------------------------------------------------------


_SPLIT_MARKER_COLUMN = "_split"
# Third ``_split`` value, alongside 'train' / 'test'. Marks labelled rows
# from an external augmentation source that must enrich training but never
# enter the evaluation holdout. Written by ``augment_with_external`` and
# consumed by ``build_augmented_split``.
_AUGMENT_SPLIT_VALUE = "augment"
# Optional 0/1 feature column emitted by ``augment_with_external`` so models
# can separate the competition and external domains.
_AUGMENT_INDICATOR_COLUMN = "is_external"


async def concat_train_test(
    ledger: Ledger,
    params: ConcatTrainTestParams,
) -> ToolResult:
    """Combine a labelled train frame with an unlabelled holdout frame.

    See :class:`ConcatTrainTestParams` for when this applies. The
    result is a single frame at ``output_name`` (default
    ``"dataset"``) with:

    * the target column NaN on the holdout half
    * a ``_split`` marker column distinguishing 'train' from 'test'

    The original ``test`` key is left in the ledger (the ledger has
    no delete) but should not be used after this call, the combined
    frame is now canonical. The marker column is reserved; downstream
    FE tools shouldn't reference it explicitly. ``resample`` refuses
    to run while the marker is present, which forces the caller
    through ``split_off_unlabelled`` first.
    """
    from governor_ds_tools.tools._helpers import (
        record_dataset_mutation,
    )

    if params.train == params.test:
        return ToolResult(
            message=(
                f"Error: train and test must be distinct ledger keys (both were {params.train!r})."
            ),
        )

    try:
        train_df: pd.DataFrame = await ledger.get(params.train)
    except KeyError:
        return ToolResult(
            message=(f"Error: train dataset {params.train!r} not found in the ledger."),
        )
    try:
        test_df: pd.DataFrame = await ledger.get(params.test)
    except KeyError:
        return ToolResult(
            message=(
                f"Error: test dataset {params.test!r} not found in the ledger. "
                'Re-launch the runner with --ignore-files="sample_submission.csv" '
                "so test.csv is preloaded as the 'test' key."
            ),
        )

    if not isinstance(train_df, pd.DataFrame) or not isinstance(test_df, pd.DataFrame):  # type: ignore[redundant-expr]  # ledger values are untyped at run time
        return ToolResult(  # type: ignore[unreachable]  # kept: the ledger may hold any object
            message=(f"Error: both {params.train!r} and {params.test!r} must be DataFrames."),
        )

    if params.target_col not in train_df.columns:
        return ToolResult(
            message=(
                f"Error: target_col {params.target_col!r} not found in "
                f"{params.train!r}. Columns: {list(train_df.columns)}."
            ),
        )
    if _SPLIT_MARKER_COLUMN in train_df.columns or _SPLIT_MARKER_COLUMN in test_df.columns:
        return ToolResult(
            message=(
                f"Error: {_SPLIT_MARKER_COLUMN!r} is a reserved marker column "
                f"and already exists in one of the input frames. Did "
                f"concat_train_test already run? Use split_off_unlabelled "
                f"to reverse the previous operation first."
            ),
        )

    # Schema compatibility: train should equal test ∪ {target_col}. Any
    # extra columns on either side indicate the frames don't actually
    # represent the same observation schema, refuse and tell the
    # caller which side has the divergence. The reserved row-uid column
    # is exempt: a re_concat after build_augmented_split legitimately
    # carries it on both (or only one) side.
    from governor_ds_tools.tools._helpers import _ROW_UID_COLUMN

    train_features = set(train_df.columns) - {params.target_col, _ROW_UID_COLUMN}
    test_features = set(test_df.columns) - {_ROW_UID_COLUMN}
    extra_in_train = sorted(train_features - test_features)
    extra_in_test = sorted(test_features - train_features)
    if extra_in_train or extra_in_test:
        problems: list[str] = []
        if extra_in_train:
            problems.append(f"train has extras: {extra_in_train}")
        if extra_in_test:
            problems.append(f"test has extras (not present in train): {extra_in_test}")
        return ToolResult(
            message=(
                f"Error: feature column mismatch between {params.train!r} and "
                f"{params.test!r}. {'; '.join(problems)}. Concat requires train "
                f"and test to share the same feature schema (test may differ only "
                f"by missing the target column)."
            ),
        )

    # Pick the canonical dtype for the unified target column. Integer-
    # coded targets (including integer-valued floats like 0.0/1.0 from
    # CSV-loaded classification labels) are promoted to nullable
    # ``Int64`` so the holdout-half NaN survives without forcing an
    # object-dtype upcast. Non-integer floats stay float.
    canonical_target_dtype = _canonical_target_dtype(train_df[params.target_col])

    train_copy = train_df.copy()
    train_copy[params.target_col] = train_copy[params.target_col].astype(
        canonical_target_dtype,
    )
    train_copy[_SPLIT_MARKER_COLUMN] = "train"

    test_copy = test_df.copy()
    # Construct the holdout-half target as a typed series of NaNs so
    # the dtype is fixed BEFORE concat, broadcasting pd.NA into a new
    # column would default to object dtype and contaminate the union.
    # pd.NA is the right sentinel for Int64 (nullable), np.nan for
    # ordinary float64; pandas rejects pd.NA into float64.
    nan_value: Any = pd.NA if str(canonical_target_dtype) == "Int64" else np.nan
    test_copy[params.target_col] = pd.Series(
        [nan_value] * len(test_copy),
        dtype=canonical_target_dtype,
        index=test_copy.index,
    )
    test_copy[_SPLIT_MARKER_COLUMN] = "test"
    # One-sided row uids can't be unified meaningfully (e.g. a plain fit
    # assigned uids to the train frame, but the raw test CSV has none):
    # drop the column so ensure_row_uids below assigns the whole panel
    # fresh, and invalidates any pin made under the old ids. Without
    # this, `test_copy[train_copy.columns]` raises KeyError on the
    # missing column.
    if (_ROW_UID_COLUMN in train_copy.columns) != (_ROW_UID_COLUMN in test_copy.columns):
        train_copy = train_copy.drop(columns=[_ROW_UID_COLUMN], errors="ignore")
        test_copy = test_copy.drop(columns=[_ROW_UID_COLUMN], errors="ignore")
    # Match the column order of train so the unified frame's column
    # layout is deterministic for downstream code that inspects
    # df.columns (rare but real).
    test_copy = test_copy[train_copy.columns]
    unified = pd.concat([train_copy, test_copy], ignore_index=True, sort=False)

    # Stable per-row identity, assigned in concat order (train rows then
    # test rows, each in original file order). Holdout pinning and OOF
    # alignment hashes key on it; sorting the unlabelled half by uid later
    # restores the original test-file order for submission mapping.
    # ensure_row_uids keeps valid pre-existing uids (the re_concat path),
    # and regenerates on missing/NaN/duplicates, clearing every pin.
    from governor_ds_tools.tools._helpers import ensure_row_uids

    unified, _uids_created = await ensure_row_uids(ledger, unified)

    await ledger.put(params.output_name, unified)
    await record_dataset_mutation(
        ledger,
        "concat_train_test",
        params,
        reason=(
            f"concat_train_test unified {params.train!r} ({len(train_copy)} rows) "
            f"and {params.test!r} ({len(test_copy)} rows) into {params.output_name!r}"
        ),
    )

    return ToolResult(
        message=(
            f"Concatenated {params.train!r} ({len(train_copy):,} rows) and "
            f"{params.test!r} ({len(test_copy):,} rows) into {params.output_name!r} "
            f"({len(unified):,} rows). Target column {params.target_col!r} is NaN "
            f"on {len(test_copy):,} holdout rows; dtype is "
            f"{unified[params.target_col].dtype}. Added {_SPLIT_MARKER_COLUMN!r} "
            f"marker column. Subsequent FE on {params.output_name!r} will see the "
            f"full panel, encoders, group_stats, and lags will produce consistent "
            f"statistics across both halves. Call split_off_unlabelled before "
            f"signalling success out of FeatureEngineering."
        ),
    )


def _canonical_target_dtype(target: pd.Series) -> Any:
    """Pick the dtype the unified target column should carry.

    Integer-coded classification targets (including integer-valued
    floats like 0.0/1.0 from CSV-loaded labels) become nullable
    ``Int64`` so the holdout-half NaN survives. Non-integer floats
    stay float64. Categorical / object / string targets fall back to
    ``object`` so the NaN constructor below can use ``pd.NA`` /
    ``np.nan`` interchangeably without dtype-coercion errors:
    casting a categorical target to ``object`` for the unified
    duration is acceptable, since label_encode / target_encode in
    the FE phase will rebuild the proper representation downstream.
    """
    if pd.api.types.is_integer_dtype(target) or str(target.dtype) == "Int64":
        return "Int64"
    if pd.api.types.is_float_dtype(target):
        non_null = target.dropna()
        if not non_null.empty and non_null.apply(float.is_integer).all():
            return "Int64"
        return "float64"
    return "object"


async def split_off_unlabelled(
    ledger: Ledger,
    params: SplitOffUnlabelledParams,
) -> ToolResult:
    """Partition a unified frame back into labelled train + unlabelled holdout.

    See :class:`SplitOffUnlabelledParams`. Must be called before
    ``resample``, the unified frame's NaN target rows would otherwise
    break the stratified split.
    """
    from governor_ds_tools.tools._helpers import (
        record_dataset_mutation,
    )

    try:
        df: pd.DataFrame = await ledger.get(params.dataset)
    except KeyError:
        return ToolResult(
            message=f"Error: dataset {params.dataset!r} not found in the ledger.",
        )

    if _SPLIT_MARKER_COLUMN not in df.columns:
        return ToolResult(
            message=(
                f"Error: {params.dataset!r} has no {_SPLIT_MARKER_COLUMN!r} "
                f"column, either concat_train_test was never called, or "
                f"split_off_unlabelled has already run. No action taken."
            ),
        )

    train_mask = df[_SPLIT_MARKER_COLUMN] == "train"
    test_mask = df[_SPLIT_MARKER_COLUMN] == "test"
    other_mask = ~(train_mask | test_mask)
    if other_mask.any():
        unexpected = sorted(df.loc[other_mask, _SPLIT_MARKER_COLUMN].dropna().unique())
        if _AUGMENT_SPLIT_VALUE in unexpected:
            return ToolResult(
                message=(
                    f"Error: {params.dataset!r} carries external-augmentation "
                    f"rows (_split='{_AUGMENT_SPLIT_VALUE}') from "
                    f"augment_with_external. Use build_augmented_split instead of "
                    f"split_off_unlabelled, it routes the external rows into "
                    f"train_data and keeps the eval holdout on the competition "
                    f"distribution (and still peels off any unlabelled rows)."
                ),
            )
        return ToolResult(
            message=(
                f"Error: {_SPLIT_MARKER_COLUMN!r} contains unexpected values "
                f"{unexpected[:5]} (expected 'train' or 'test' only). Refusing "
                f"to split, investigate the upstream FE step that mutated this "
                f"column."
            ),
        )

    from governor_ds_tools.tools._helpers import (
        _ROW_UID_COLUMN,
        uid_indexed,
    )

    train_part = df.loc[train_mask].drop(columns=[_SPLIT_MARKER_COLUMN])
    test_part = df.loc[test_mask].drop(columns=[_SPLIT_MARKER_COLUMN])
    if _ROW_UID_COLUMN in df.columns:
        # uid order = original file order (uids are assigned at concat),
        # so this undoes any FE re-sort. The unlabelled half keeps its
        # uids as the index: generate_submission's positional id mapping
        # stays valid and OOF persistence hashes row identity in order.
        train_part = train_part.sort_values(_ROW_UID_COLUMN).reset_index(drop=True)
        test_part = uid_indexed(test_part)
    else:
        train_part = train_part.reset_index(drop=True)
        test_part = test_part.reset_index(drop=True)

    await ledger.put(params.dataset, train_part)
    await ledger.put(params.output_name, test_part)
    await record_dataset_mutation(
        ledger,
        "split_off_unlabelled",
        params,
        reason=(
            f"split_off_unlabelled restored labelled/holdout separation: "
            f"{params.dataset!r}={len(train_part)} rows, "
            f"{params.output_name!r}={len(test_part)} rows"
        ),
    )

    return ToolResult(
        message=(
            f"Split {params.dataset!r} back into labelled and unlabelled halves. "
            f"{params.dataset!r}: {len(train_part):,} train rows. "
            f"{params.output_name!r}: {len(test_part):,} unlabelled holdout rows "
            f"(target NaN, all engineered features applied). Dropped "
            f"{_SPLIT_MARKER_COLUMN!r} from both. Ready for resample / fit_*."
        ),
    )


async def augment_with_external(
    ledger: Ledger,
    params: AugmentWithExternalParams,
) -> ToolResult:
    """Row-stack a labelled external dataset onto the primary frame.

    See :class:`AugmentWithExternalParams`. External rows are appended
    to ``dataset`` tagged ``_split = 'augment'`` so they flow through all
    downstream FE and are later routed into training-only by
    ``build_augmented_split``.
    """
    from governor_ds_tools.tools._helpers import (
        record_dataset_mutation,
    )

    if params.dataset == params.external:
        return ToolResult(
            message=(
                f"Error: dataset and external must be distinct ledger keys "
                f"(both were {params.dataset!r})."
            ),
        )

    try:
        primary: pd.DataFrame = (await ledger.get(params.dataset)).copy()
    except KeyError:
        return ToolResult(
            message=f"Error: dataset {params.dataset!r} not found in the ledger.",
        )
    try:
        external: pd.DataFrame = (await ledger.get(params.external)).copy()
    except KeyError:
        return ToolResult(
            message=(
                f"Error: external dataset {params.external!r} not found in the "
                f"ledger. Place the file in the competition data directory so it "
                f"is preloaded, or call load_dataset first."
            ),
        )

    if not isinstance(primary, pd.DataFrame) or not isinstance(external, pd.DataFrame):  # type: ignore[redundant-expr]  # ledger values are untyped at run time
        return ToolResult(  # type: ignore[unreachable]  # kept: the ledger may hold any object
            message=(f"Error: both {params.dataset!r} and {params.external!r} must be DataFrames."),
        )

    target = params.target_col
    if target not in primary.columns:
        return ToolResult(
            message=(
                f"Error: target_col {target!r} not found in {params.dataset!r}. "
                f"Columns: {list(primary.columns)}."
            ),
        )
    if target not in external.columns:
        return ToolResult(
            message=(
                f"Error: external frame {params.external!r} has no {target!r} "
                f"column. augment_with_external only adds *labelled* rows, an "
                f"unlabelled auxiliary table is not training signal. If you meant "
                f"to add columns, use merge_datasets instead."
            ),
        )
    if external[target].isna().all():
        return ToolResult(
            message=(
                f"Error: {target!r} is entirely NaN in {params.external!r}; there "
                f"are no labels to learn from. augment_with_external needs real "
                f"labels on the external rows."
            ),
        )

    # Validate any pre-existing _split values (from concat_train_test) are
    # the expected 'train'/'test', refuse if augmentation already ran or
    # the column was mutated, so we don't double-append.
    if _SPLIT_MARKER_COLUMN in primary.columns:
        existing_vals = set(primary[_SPLIT_MARKER_COLUMN].dropna().unique())
        unexpected = existing_vals - {"train", "test"}
        if unexpected:
            return ToolResult(
                message=(
                    f"Error: {params.dataset!r} already has {_SPLIT_MARKER_COLUMN!r} "
                    f"values {sorted(unexpected)} (expected only 'train'/'test'). "
                    f"augment_with_external looks already-applied, refusing to "
                    f"double-append external rows."
                ),
            )
        primary_split = primary[_SPLIT_MARKER_COLUMN]
    else:
        # No transductive concat upstream: every primary row is training.
        primary_split = pd.Series("train", index=primary.index)

    # Harmonize the external frame to the primary's feature schema. Keep the
    # primary's columns (minus the reserved marker / indicator, handled
    # below); fill primary-only columns with NaN, drop external-only columns.
    reserved = {_SPLIT_MARKER_COLUMN, _AUGMENT_INDICATOR_COLUMN}
    primary_cols = [c for c in primary.columns if c not in reserved]
    filled_cols = [c for c in primary_cols if c not in external.columns]
    dropped_cols = [c for c in external.columns if c not in primary_cols and c not in reserved]
    ext_aligned = external.reindex(columns=primary_cols)

    # Match the primary's target dtype so a concat_train_test-upgraded
    # nullable Int64 target survives the row stack (and an int64 target
    # stays integer rather than upcasting to float on the NaN-free path).
    target_dtype = primary[target].dtype
    # Fall back to leaving the external target as-is on failure; pandas picks
    # a common dtype on concat. Rare, only if labels aren't castable.
    with contextlib.suppress(ValueError, TypeError):
        ext_aligned[target] = ext_aligned[target].astype(target_dtype)

    primary[_SPLIT_MARKER_COLUMN] = primary_split.to_numpy()
    ext_aligned[_SPLIT_MARKER_COLUMN] = _AUGMENT_SPLIT_VALUE

    # Assign the external rows their own row uids so the combined frame
    # keeps unique identities (reindex above left the uid column NaN on
    # the external side). External uids extend DOWNWARD from the current
    # minimum (negative for a fresh panel): original-file rows keep the
    # non-negative arange namespace, so external ids can never collide
    # with rows held elsewhere in the ledger (e.g. the unlabelled frame
    # peeled off by split_off_unlabelled, whose uids continue the primary
    # range upward). External rows never enter the pinned holdout, so
    # their uid values only need uniqueness. If the primary has no uids
    # yet, ensure_row_uids below assigns the whole frame fresh.
    from governor_ds_tools.tools._helpers import (
        _ROW_UID_COLUMN,
        ensure_row_uids,
    )

    if _ROW_UID_COLUMN in primary.columns:
        uid_numeric = pd.to_numeric(primary[_ROW_UID_COLUMN], errors="coerce")
        if uid_numeric.notna().all():
            start = min(0, int(uid_numeric.min())) - 1
            ext_aligned[_ROW_UID_COLUMN] = np.arange(
                start,
                start - len(ext_aligned),
                -1,
                dtype=np.int64,
            )

    indicator_note = ""
    if params.add_indicator:
        primary[_AUGMENT_INDICATOR_COLUMN] = 0
        ext_aligned[_AUGMENT_INDICATOR_COLUMN] = 1
        indicator_note = f" Added {_AUGMENT_INDICATOR_COLUMN!r} 0/1 feature (1 on external rows)."

    combined = pd.concat([primary, ext_aligned], ignore_index=True)
    combined, _uids_created = await ensure_row_uids(ledger, combined)
    await ledger.put(params.dataset, combined)
    # training_only: external rows are a training-time enrichment with no
    # equivalent on inference rows; a production prediction pipeline skips it.
    await record_dataset_mutation(
        ledger,
        "augment_with_external",
        params,
        reason=(
            f"augment_with_external appended {len(ext_aligned):,} external rows "
            f"to {params.dataset!r}"
        ),
        training_only=True,
    )

    ext_rate = float(pd.to_numeric(ext_aligned[target], errors="coerce").mean())
    comp_labelled = pd.to_numeric(primary[target], errors="coerce").dropna()
    comp_rate = float(comp_labelled.mean()) if len(comp_labelled) else float("nan")
    fill_note = (
        f" Filled {len(filled_cols)} primary-only column(s) with NaN on the "
        f"external rows: {filled_cols}."
        if filled_cols
        else ""
    )
    drop_note = (
        f" Dropped {len(dropped_cols)} external-only column(s) not in the "
        f"primary schema: {dropped_cols}."
        if dropped_cols
        else ""
    )
    return ToolResult(
        message=(
            f"Augmented {params.dataset!r} with {len(ext_aligned):,} labelled "
            f"rows from {params.external!r} (tagged _split='augment'). "
            f"Rows: {len(primary):,} -> {len(combined):,}. "
            f"Target rate, competition {comp_rate:.4f}, external {ext_rate:.4f}. "
            f"External rows now flow through FE with the competition rows. "
            f"Run build_augmented_split as the terminal step before fit_*, it "
            f"keeps the eval holdout on the competition distribution."
            f"{indicator_note}{fill_note}{drop_note}"
        ),
    )


async def re_concat(
    ledger: Ledger,
    params: ReConcatParams,
) -> ToolResult:
    """Re-unify labelled + unlabelled frames after a Modeling backtrack.

    See :class:`ReConcatParams` for the workflow rationale.
    Functionally identical to ``concat_train_test`` but with the
    different default parameter names (``labelled``/``unlabelled``
    instead of ``train``/``test``) and a message tailored to the
    backtrack use case. Delegates the actual work to
    ``concat_train_test`` so the dtype handling, schema validation,
    and ``_split``-marker semantics stay in one place.

    Call this **immediately** on FE re-entry, before any new FE that
    would diverge the two frames' column sets, the underlying concat
    requires their feature schemas to match. If you've already added
    new columns to one half, drop them or roll back FE first.
    """
    try:
        # Fetch purely to validate the key exists; the concat delegation
        # below re-fetches by key, so we don't need to hold the frame here.
        await ledger.get(params.labelled)
    except KeyError:
        return ToolResult(
            message=(f"Error: labelled dataset {params.labelled!r} not found in the ledger."),
        )
    try:
        unlabelled_df: pd.DataFrame = await ledger.get(params.unlabelled)
    except KeyError:
        return ToolResult(
            message=(
                f"Error: unlabelled dataset {params.unlabelled!r} not found in the "
                f"ledger. This tool is for re-unifying a previously split pair; if "
                f"you haven't run concat_train_test + split_off_unlabelled yet, use "
                f"concat_train_test directly."
            ),
        )

    # After split_off_unlabelled, the unlabelled frame carries the target
    # column (NaN-filled). concat_train_test's schema check expects the
    # test frame NOT to have it. Stage a stripped copy under a temporary
    # key so the delegation works without weakening the underlying
    # schema-mismatch guard AND without corrupting the original
    # unlabelled frame if delegation refuses (e.g. on schema drift).
    delegate_test_key = params.unlabelled
    if params.target_col in unlabelled_df.columns:
        delegate_test_key = f"__re_concat_staged_{params.unlabelled}"
        stripped = unlabelled_df.drop(columns=[params.target_col])
        await ledger.put(delegate_test_key, stripped)

    delegate_params = ConcatTrainTestParams(
        train=params.labelled,
        test=delegate_test_key,
        target_col=params.target_col,
        output_name=params.output_name,
    )
    result = await concat_train_test(ledger, delegate_params)

    # Rewrite the message: success path emphasises the re-unify framing;
    # error path swaps out the internal staged-key name for the
    # caller-facing `params.unlabelled` so refusals are actionable.
    msg = result.message or ""
    if delegate_test_key != params.unlabelled:
        msg = msg.replace(delegate_test_key, params.unlabelled)
    if msg.startswith("Concatenated "):
        return ToolResult(
            message=(
                f"Re-unified {params.labelled!r} + {params.unlabelled!r} into "
                f"{params.output_name!r} for further transductive FE. "
                f"{msg[len('Concatenated ') :]}"
            ),
        )
    return ToolResult(message=msg)
