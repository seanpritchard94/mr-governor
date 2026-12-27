"""Feature engineering tool implementations."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler, TargetEncoder

from governor_ds_tools.results import ToolResult
from governor_ds_tools.schemas import (
    AddBinnedFeatureParams,
    AddGroupStatsParams,
    AddLagFeaturesParams,
    AddMissingIndicatorParams,
    AddPolynomialFeaturesParams,
    AddTrendFeaturesParams,
    AggregateDatasetParams,
    BuildAugmentedSplitParams,
    CreateFormulaColumnParams,
    CreateInteractionTermParams,
    ExtractDateFeaturesParams,
    FrequencyEncodeParams,
    LabelEncodeParams,
    LogTransformParams,
    MergeDatasetsParams,
    OneHotEncodeParams,
    ResampleParams,
    RestoreUnresampledSplitParams,
    ScaleFeaturesParams,
    TargetEncodeParams,
)

if TYPE_CHECKING:
    from governor_ds_tools.ledger import Ledger


_OHE_NAME_SANITIZE_RE = re.compile(r"[^0-9A-Za-z_]+")


def _sanitize_ohe_column_name(name: str) -> str:
    """Replace any non-alphanumeric/underscore run with a single ``_``.

    LightGBM and XGBoost internally sanitize feature names that contain
    spaces or special characters (LightGBM raises on them outright; XGBoost
    quietly renames). When a pandas DataFrame keeps the original name but
    the stored model records the sanitized version, the schema-drift guard
    in ``calc_metrics`` sees a false mismatch and rejects evaluation. Seen
    in the 2026-04-21 CLTV run where ``qualification_High School`` (space)
    lived on the dataset but LightGBM stored ``qualification_High_School``
    (underscore), causing the re-evaluation to error with "Missing from
    dataset: qualification_High_School". Sanitizing at encode time
    produces a single canonical name that every downstream tool agrees on.
    """
    return _OHE_NAME_SANITIZE_RE.sub("_", name)


async def one_hot_encode(ledger: Ledger, params: OneHotEncodeParams) -> ToolResult:
    """One-hot encode categorical columns."""
    from governor_ds_tools.tools._helpers import (
        check_categorical_cardinality,
        get_group_col,
        record_dataset_mutation,
    )

    df: pd.DataFrame = (await ledger.get(params.dataset)).copy()

    group_col = await get_group_col(ledger)
    if group_col and group_col in params.columns:
        return ToolResult(
            message=(
                f"Error: one_hot_encode refused on the CV group column "
                f"{group_col!r}. Holdout groups are unseen, so every "
                f"resulting dummy would be 0 at inference. Drop the "
                f"column or pick a group-invariant encoding."
            ),
        )

    gate_err = check_categorical_cardinality(
        df,
        params.columns,
        params.max_cardinality,
        "one_hot_encode",
        override=params.override_cardinality_gate,
    )
    if gate_err:
        return ToolResult(message=gate_err)

    original_cols = set(df.columns)
    df = pd.get_dummies(df, columns=params.columns, drop_first=True)

    # Sanitize only the columns this call produced so we don't perturb
    # unrelated names that happened to survive from earlier steps.
    new_cols = [c for c in df.columns if c not in original_cols]
    renames = {
        c: _sanitize_ohe_column_name(c) for c in new_cols if _sanitize_ohe_column_name(c) != c
    }
    if renames:
        df = df.rename(columns=renames)

    await ledger.put(params.dataset, df)
    await record_dataset_mutation(
        ledger,
        "one_hot_encode",
        params,
        reason=f"one_hot_encode expanded {params.columns}",
    )
    rename_note = (
        f" Sanitized {len(renames)} column name(s) to underscores "
        f"(e.g. {next(iter(renames.values()))!r}) so LightGBM/XGBoost "
        f"don't silently rename them on fit."
        if renames
        else ""
    )
    return ToolResult(
        message=f"One-hot encoded {params.columns}. New shape: {df.shape}.{rename_note}",
    )


async def add_missing_indicator(
    ledger: Ledger,
    params: AddMissingIndicatorParams,
) -> ToolResult:
    """Add ``{col}_missing`` binary flags for each listed column.

    Runs BEFORE imputation. The flag captures the "was this value ever
    recorded?" signal that mode/median imputation destroys. Extra
    sentinel values can be declared via ``values_as_null``, useful
    when a column encodes missingness as ``0``, ``-9``, or ``'?'``
    rather than true NaN.
    """
    from governor_ds_tools.tools._helpers import record_dataset_mutation

    df: pd.DataFrame = (await ledger.get(params.dataset)).copy()

    missing_cols = [c for c in params.columns if c not in df.columns]
    if missing_cols:
        return ToolResult(
            message=(
                f"Error: columns not found in {params.dataset!r}: "
                f"{missing_cols}. Available: {list(df.columns)}"
            ),
        )

    extras = params.values_as_null or []
    created: list[tuple[str, int, float]] = []
    for col in params.columns:
        flag_name = f"{col}_missing"
        base_mask = df[col].isna()
        if extras:
            sentinel_mask = df[col].isin(extras)
            # Match by string form too, in case the column is numeric
            # and the sentinel was passed as a string (or vice versa).
            str_series = df[col].astype(str)
            sentinel_str_mask = str_series.isin([str(v) for v in extras])
            mask = base_mask | sentinel_mask | sentinel_str_mask
        else:
            mask = base_mask
        indicator = mask.astype(int)
        df[flag_name] = indicator
        count = int(indicator.sum())
        pct = count / len(df) if len(df) else 0.0
        created.append((flag_name, count, pct))

    await ledger.put(params.dataset, df)
    await record_dataset_mutation(
        ledger,
        "add_missing_indicator",
        params,
        reason=f"add_missing_indicator added {[n for n, _, _ in created]}",
    )

    summary = ", ".join(f"{name}={count} ({pct:.1%})" for name, count, pct in created)
    return ToolResult(
        message=(
            f"Added {len(created)} missing-indicator column(s): {summary}. "
            f"Call impute_nulls next if the source columns still need "
            f"filling, the indicators are preserved alongside."
        ),
    )


async def add_binned_feature(
    ledger: Ledger,
    params: AddBinnedFeatureParams,
) -> ToolResult:
    """Create a categorical ``{column}_binned`` feature from a numeric column.

    Emits an integer-coded bucket column alongside the source so the
    original value is preserved for other features / interactions.
    Uses pandas' ``cut`` / ``qcut`` under the hood.
    """
    import math

    from governor_ds_tools.tools._helpers import record_dataset_mutation

    df: pd.DataFrame = (await ledger.get(params.dataset)).copy()

    if params.column not in df.columns:
        return ToolResult(
            message=(
                f"Error: column {params.column!r} not found in "
                f"{params.dataset!r}. Available: {list(df.columns)}"
            ),
        )

    source = df[params.column]
    if not pd.api.types.is_numeric_dtype(source):
        return ToolResult(
            message=(
                f"Error: add_binned_feature needs a numeric column; "
                f"{params.column!r} is {source.dtype}. Cast it first with "
                f"cast_dtype(errors='coerce')."
            ),
        )

    output_name = params.output_name or f"{params.column}_binned"

    try:
        if params.strategy == "quantile":
            binned = pd.qcut(
                source,
                q=params.n_bins,
                labels=False,
                duplicates="drop",
            )
        elif params.strategy == "uniform":
            binned = pd.cut(source, bins=params.n_bins, labels=False)
        else:  # custom
            if not params.bin_edges:
                return ToolResult(
                    message=(
                        "Error: strategy='custom' requires bin_edges "
                        "(interior cut points). e.g. bin_edges=[45, 55, 65] "
                        "on an age column produces four buckets: <45, "
                        "45-55, 55-65, 65+."
                    ),
                )
            # Wrap the user's interior edges with ±inf sentinels so the
            # full numeric range is covered and no value falls outside
            # a bucket (which would produce NaN codes).
            edges = [-math.inf, *sorted(params.bin_edges), math.inf]
            binned = pd.cut(source, bins=edges, labels=False)
    except ValueError as exc:
        return ToolResult(
            message=(f"Error binning {params.column!r} with strategy={params.strategy!r}: {exc}"),
        )

    df[output_name] = binned.astype("Int64")
    await ledger.put(params.dataset, df)
    await record_dataset_mutation(
        ledger,
        "add_binned_feature",
        params,
        reason=(f"add_binned_feature added {output_name!r} (strategy={params.strategy!r})"),
    )

    counts = df[output_name].value_counts(dropna=False).sort_index().to_dict()
    return ToolResult(
        message=(
            f"Binned {params.column!r} into {output_name!r} "
            f"(strategy={params.strategy!r}, bins={len(counts)}). "
            f"Bucket sizes: {counts}."
        ),
    )


async def create_interaction_term(
    ledger: Ledger, params: CreateInteractionTermParams
) -> ToolResult:
    """Create a new feature from two existing columns.

    For ``operation='divide'`` the result is protected against
    division-by-zero: the denominator's zeros become NaN during the
    divide, then the column's NaN and ±inf values are filled with 0
    before it hits the dataset. This matches the common "ratio not
    meaningful → neutral value" convention and keeps the LLM from
    having to chase divide-by-zero with a follow-up impute_nulls, a
    pattern the 2026-04-20 CLTV runs hit repeatedly.
    """
    from governor_ds_tools.tools._helpers import record_dataset_mutation

    df: pd.DataFrame = (await ledger.get(params.dataset)).copy()
    name = f"{params.col_a}_{params.operation}_{params.col_b}"
    divide_by_zero_rows = 0
    if params.operation == "multiply":
        df[name] = df[params.col_a] * df[params.col_b]
    elif params.operation == "add":
        df[name] = df[params.col_a] + df[params.col_b]
    elif params.operation == "divide":
        denom = df[params.col_b].replace(0, float("nan"))
        result = df[params.col_a] / denom
        # ±inf leaks in whenever col_b is a float ±0.0 that ``replace(0, ...)``
        # missed, normalize both inf and the divide-by-zero NaN to 0 so
        # the column is directly model-ready.
        result = result.replace([float("inf"), float("-inf")], float("nan"))
        divide_by_zero_rows = int(result.isna().sum())
        df[name] = result.fillna(0)
    await ledger.put(params.dataset, df)
    await record_dataset_mutation(
        ledger,
        "create_interaction_term",
        params,
        reason=f"create_interaction_term added {name!r}",
    )
    fill_note = (
        f" Filled {divide_by_zero_rows} divide-by-zero row(s) with 0."
        if divide_by_zero_rows > 0
        else ""
    )

    # Binary-input warning. Tree models (XGBoost/LightGBM/CatBoost/RF/DT)
    # can already learn ``value_if_binary_is_1`` vs ``0`` from the raw
    # binary as a single split, so ``binary × continuous`` and
    # ``binary × one-hot`` interactions are redundant and usually get
    # pruned by drop_low_importance_features. Seen in the 2026-04-21
    # CLTV run where 9 of 19 interactions had a binary operand (e.g.
    # ``num_policies × claim_amount``, ``marital_status + income``) and
    # every one was dropped as <0.1% importance. The warning is
    # advisory, not a hard reject, linear models genuinely benefit from
    # these interactions and the caller may know which regime applies.
    def _is_binary_like(series: pd.Series) -> bool:
        # Treat category dtype conservatively, ``nunique`` on a
        # category counts used levels, which is what we want.
        try:
            return int(series.nunique(dropna=True)) <= 2
        except Exception:
            return False

    binary_cols = [c for c in (params.col_a, params.col_b) if _is_binary_like(df[c])]
    binary_note = ""
    if binary_cols:
        binary_note = (
            f" WARNING: {binary_cols!r} has ≤2 unique values, for tree "
            f"models, ``binary × X`` is equivalent to a split the tree "
            f"can already learn from the raw binary, so this feature is "
            f"usually pruned as low-importance. Skip unless you have a "
            f"linear model or a specific domain reason (e.g. a known "
            f"gated effect). Especially avoid ``add`` on mixed-scale "
            f"binary+continuous pairs; the sum has no interpretable "
            f"meaning."
        )

    return ToolResult(
        message=f"Created interaction term '{name}'. New shape: {df.shape}.{fill_note}{binary_note}",
    )


# Disallow constructs that turn pandas.eval() from "arithmetic on a
# DataFrame" into "Python expression evaluator". The default
# ``engine='numexpr'`` already rejects most of these, but pandas falls
# back to ``engine='python'`` on parse errors, so we surface the
# blocked names up front with a clear error.
#
# A previous version listed bare ``"="`` here, intending to block
# assignments (``output = expr``). That also rejected the comparison
# operators ``==``, ``!=``, ``>=``, ``<=``, every "indicator" feature
# like ``(Compound == 0)`` or ``(RaceProgress >= 0.25)`` got refused.
# Lone-``=`` assignment is now checked via a regex below; comparison
# operators pass through unchanged.
_FORMULA_DISALLOWED_TOKENS = (
    "__",  # any dunder
    "import",  # imports
    "lambda",  # lambdas
    "@",  # decorators / attribute access via @
    ";",  # statement separators
)


async def create_formula_column(
    ledger: Ledger,
    params: CreateFormulaColumnParams,
) -> ToolResult:
    """Compute a new column from a multi-column arithmetic formula.

    Where ``create_interaction_term`` only handles two-column binary
    ops, this evaluates a free-form arithmetic expression over the
    dataset via ``pandas.DataFrame.eval``. Filed as a request_new_tool
    by the 2026-05-22-11-03-53 F1 pit-stop run, citing the README's
    compound-normalized TyreLife ratio:

      ``TyreLife / (20*Compound_SOFT + 30*Compound_MEDIUM
        + 42*Compound_HARD + 35*Compound_INTERMEDIATE + 15*Compound_WET)``
    """
    from governor_ds_tools.tools._helpers import record_dataset_mutation

    df: pd.DataFrame = (await ledger.get(params.dataset)).copy()

    formula = params.formula
    if not formula or not formula.strip():
        return ToolResult(
            message="Error: formula is empty. Pass an arithmetic expression like 'col_a / (2 * col_b + 3 * col_c)'.",
        )
    if params.output_name in df.columns:
        return ToolResult(
            message=(
                f"Error: output_name {params.output_name!r} already "
                f"exists in {params.dataset!r}. Pick a different name "
                f"or drop the existing column first."
            ),
        )
    # Strip known column names from the formula before scanning for
    # disallowed tokens. Without this step, the ``__`` dunder-guard
    # rejects any reference to an ``add_group_stats`` output (whose
    # names are ``grp_X__Y_mean`` by design), turning a legitimate
    # formula into a wasted tool call, the 2026-05-23 F1 run lost 10
    # ``create_formula_column`` calls this way before the agent
    # gave up on group-stat features.
    #
    # Longest-first replacement so an inner-substring column doesn't
    # mask an outer one (e.g. ``Race`` inside ``Race_Year``).
    import re as _re

    formula_no_backticks = _re.sub(r"`[^`]*`", " ", formula)
    formula_stripped = formula_no_backticks
    # Custom boundary instead of ``\b``, ``\b`` requires a word/non-word
    # transition, which fails when a column name ends or starts with a
    # non-``\w`` character (e.g. ``LapTime (s)`` ends with ``)``). With
    # ``\b`` after ``)`` the strip silently no-ops and the disallowed-
    # token scan sees the bare column. ``(?<![\w])`` / ``(?![\w])``
    # accept any non-word neighbor (or string edge), correctly stripping
    # column names regardless of their surrounding characters.
    for col in sorted(df.columns, key=lambda c: -len(str(c))):
        # ``re.escape`` so column names containing regex metacharacters
        # (parens in ``LapTime (s)``, plus-signs, etc.) are treated as
        # literals.
        formula_stripped = _re.sub(
            r"(?<![\w])" + _re.escape(str(col)) + r"(?![\w])",
            " ",
            formula_stripped,
        )
    for tok in _FORMULA_DISALLOWED_TOKENS:
        if tok in formula_stripped:
            return ToolResult(
                message=(
                    f"Error: formula contains disallowed token {tok!r}. "
                    f"create_formula_column accepts only arithmetic "
                    f"operators (+ - * / **) and parentheses on column "
                    f"names and scalar constants, no function calls, "
                    f"imports, lambdas, or assignments."
                ),
            )
    # Block assignment ``=`` (which ``pandas.eval`` supports via the
    # ``target = expr`` syntax) WITHOUT blocking comparisons. A lone
    # ``=`` has no neighbouring ``<>=!`` characters; ``==``, ``!=``,
    # ``>=``, ``<=`` all do. Walrus ``:=`` is also caught here because
    # the ``=`` is preceded by ``:`` (not a comparison char), but
    # neither neighbor is ``<>=!``... actually ``:`` isn't in the
    # neighbour set, so walrus matches the "lone" pattern and is
    # blocked. Good, pandas.eval doesn't accept walrus anyway.
    if _re.search(r"(?<![<>=!]):?=(?![=])", formula_stripped):
        return ToolResult(
            message=(
                "Error: formula contains an assignment ('='). Use "
                "output_name to name the new column; the formula "
                "itself must be a pure expression (no '='). "
                "Comparison operators (==, !=, >=, <=) are allowed."
            ),
        )
    # pandas.eval matches Python identifier rules for column names,
    # plus backtick-quoted columns for names with spaces/special
    # chars. We validate the *unquoted* identifiers against df.columns
    # so a typo surfaces clearly. Backtick-quoted spans are skipped:
    # pandas resolves those itself with its own clear error.
    referenced = {m.group(0) for m in _re.finditer(r"[A-Za-z_][A-Za-z0-9_]*", formula_no_backticks)}
    # Strip Python keywords / numbers that the regex catches but
    # pandas.eval understands.
    referenced -= {"True", "False", "None", "and", "or", "not", "in", "is"}
    missing = sorted(c for c in referenced if c not in df.columns)
    if missing:
        return ToolResult(
            message=(
                f"Error: formula references unknown column(s) {missing}. "
                f"Available columns: {list(df.columns)}. For names with "
                f"spaces or special characters, wrap in backticks "
                f"(e.g. ``LapTime (s)``)."
            ),
        )

    try:
        # local_dict=None forces pandas to resolve names from the
        # frame; engine='python' is needed because numexpr can't handle
        # backtick-quoted names and trips on integer columns.
        result = df.eval(formula, engine="python", local_dict=None)
    except Exception as exc:
        return ToolResult(
            message=(
                f"Error: failed to evaluate formula {formula!r}: {exc}. "
                f"Check operator precedence, parenthesization, and "
                f"column types (string columns can't participate in "
                f"arithmetic, encode them first)."
            ),
        )

    # ``df.eval`` returns whatever the expression evaluates to. A
    # scalar result means the formula didn't reference any column;
    # that's almost certainly a user error.
    if not hasattr(result, "__len__") or len(result) != len(df):
        return ToolResult(
            message=(
                f"Error: formula {formula!r} did not produce a column-"
                f"length result. Did you forget to reference any "
                f"columns? (Got: {type(result).__name__})"
            ),
        )

    # Handle divide-by-zero / inf the same way create_interaction_term
    # does for consistency: ±inf -> NaN, leave NaN to the caller's
    # impute_nulls. Don't auto-fill with 0 here, the formula may
    # legitimately produce values that should stay NaN for downstream
    # diagnostics (and the caller is expected to call impute_nulls).
    result_series = pd.Series(result, index=df.index).replace(
        [float("inf"), float("-inf")],
        float("nan"),
    )
    nan_count = int(result_series.isna().sum())
    df[params.output_name] = result_series
    await ledger.put(params.dataset, df)
    await record_dataset_mutation(
        ledger,
        "create_formula_column",
        params,
        reason=f"create_formula_column added {params.output_name!r}",
    )
    nan_note = (
        f" Produced {nan_count} NaN cell(s) (likely divide-by-zero or "
        f"missing-input rows), call impute_nulls if the model can't "
        f"handle NaN inputs."
        if nan_count
        else ""
    )
    return ToolResult(
        message=(
            f"Computed {params.output_name!r} from formula "
            f"{formula!r}. New shape: {df.shape}.{nan_note}"
        ),
    )


async def add_polynomial_features(
    ledger: Ledger,
    params: AddPolynomialFeaturesParams,
) -> ToolResult:
    """Bulk polynomial + interaction features via sklearn's PolynomialFeatures.

    See :class:`AddPolynomialFeaturesParams` for the contract. Refuses
    when the expected new-column count exceeds ``max_new_features`` so
    a careless 30-column degree-3 call doesn't silently land 5,000
    features.
    """
    from math import comb

    from sklearn.preprocessing import PolynomialFeatures

    from governor_ds_tools.tools._helpers import record_dataset_mutation

    df: pd.DataFrame = (await ledger.get(params.dataset)).copy()

    missing = [c for c in params.columns if c not in df.columns]
    if missing:
        return ToolResult(
            message=(
                f"Error: columns {missing} not found in "
                f"'{params.dataset}'. Available: {list(df.columns)}"
            ),
        )
    if len(params.columns) < 2:
        return ToolResult(
            message=(
                "Error: add_polynomial_features needs at least 2 columns. "
                "For a single column use create_formula_column with the "
                f"explicit formula (e.g. {{output_name}}={params.columns[0]} "
                "* 2)."
            ),
        )

    # Compute the expected number of new columns before doing any work
    # so the caller learns about the cap up front. PolynomialFeatures'
    # full count is comb(n+d, d) - 1 (with bias term subtracted); with
    # interaction_only it's sum(comb(n, k) for k in 2..d).
    n = len(params.columns)
    d = params.degree
    if params.interaction_only:
        expected_new = sum(comb(n, k) for k in range(2, d + 1))
    else:
        # Full polynomial: include squared/cubed terms plus interactions,
        # excluding the bias term and the original-degree-1 features
        # (which already exist in the dataset).
        expected_new = comb(n + d, d) - 1 - n
    if expected_new > params.max_new_features:
        return ToolResult(
            message=(
                f"Error: degree={d} on {n} column(s) with "
                f"interaction_only={params.interaction_only} would add "
                f"{expected_new} new features, exceeding max_new_features="
                f"{params.max_new_features}. Either shrink the columns "
                f"list (pass the top-importance features only), lower "
                f"the degree, set interaction_only=True, or raise "
                f"max_new_features deliberately."
            ),
        )

    # Refuse non-numeric inputs, sklearn would coerce / fail confusingly.
    non_numeric = [c for c in params.columns if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        return ToolResult(
            message=(
                f"Error: add_polynomial_features needs numeric inputs; "
                f"{non_numeric} are non-numeric. Encode first (label_encode, "
                f"one_hot_encode) or omit these columns."
            ),
        )

    x = df[params.columns].to_numpy(dtype=float)
    poly = PolynomialFeatures(
        degree=params.degree,
        interaction_only=params.interaction_only,
        include_bias=False,
    )
    expanded = poly.fit_transform(x)

    # Strip the degree-1 columns (already in the dataset) and rename the
    # higher-order columns into the documented ``a_x_b`` / ``a^2`` shape.
    # sklearn's get_feature_names_out emits things like "x0 x1" and
    # "x0^2" using positional names; we want the original column labels.
    raw_names = poly.get_feature_names_out(input_features=params.columns)
    new_columns: list[tuple[str, np.ndarray]] = []
    added_names: list[str] = []
    for i, raw in enumerate(raw_names):
        # degree-1 entries (single column name, no space, no ^) are the
        # originals; skip them, already in the dataset.
        if " " not in raw and "^" not in raw:
            continue
        # "x0^2" -> "x0_pow_2"; "x0 x1" -> "x0_x_x1"; "x0 x1 x2" -> "x0_x_x1_x_x2"
        name = raw.replace("^", "_pow_").replace(" ", "_x_")
        if name in df.columns:
            continue  # don't clobber a pre-existing column
        new_columns.append((name, expanded[:, i]))
        added_names.append(name)

    if not new_columns:
        return ToolResult(
            message=(
                "Error: PolynomialFeatures produced 0 new columns, all "
                "candidate names already exist in the dataset. Drop or "
                "rename the existing columns first."
            ),
        )

    for name, col in new_columns:
        df[name] = col

    await ledger.put(params.dataset, df)
    await record_dataset_mutation(
        ledger,
        "add_polynomial_features",
        params,
        reason=(
            f"add_polynomial_features added {len(added_names)} "
            f"polynomial/interaction features (degree={params.degree}, "
            f"interaction_only={params.interaction_only})"
        ),
    )
    return ToolResult(
        message=(
            f"Added {len(added_names)} polynomial features from "
            f"{len(params.columns)} input columns (degree={params.degree}, "
            f"interaction_only={params.interaction_only}). Shape: {df.shape}. "
            f"New columns: {added_names}."
        ),
    )


async def scale_features(ledger: Ledger, params: ScaleFeaturesParams) -> ToolResult:
    """Scale numeric features using standard or min-max scaling."""
    from governor_ds_tools.tools._helpers import (
        record_dataset_mutation,
        reserved_column_refusal,
    )

    refusal = reserved_column_refusal(params.columns, "scale_features")
    if refusal:
        return ToolResult(message=refusal)

    df: pd.DataFrame = (await ledger.get(params.dataset)).copy()
    scaler = StandardScaler() if params.method == "standard" else MinMaxScaler()
    df[params.columns] = scaler.fit_transform(df[params.columns])
    await ledger.put(params.dataset, df)
    await ledger.put(f"{params.dataset}_scaler", scaler)
    await record_dataset_mutation(
        ledger,
        "scale_features",
        params,
        reason=f"scale_features rescaled {params.columns} (value-level change)",
    )
    return ToolResult(
        message=f"Scaled {params.columns} with {params.method}. Scaler stored.",
    )


async def label_encode(ledger: Ledger, params: LabelEncodeParams) -> ToolResult:
    """Label-encode a string column (typically the target) to integers."""
    from governor_ds_tools.tools._helpers import record_dataset_mutation

    df: pd.DataFrame = (await ledger.get(params.dataset)).copy()
    if params.column not in df.columns:
        msg = f"Column {params.column!r} not in dataset. Columns: {list(df.columns)}"
        return ToolResult(message=f"Error: {msg}")

    # Dense-integer no-op gate. The 2026-04-22 store-sales run called
    # replace_values in Cleaning to map A-E → 0-4, then label_encode in
    # FE on the same column. label_encode produced an identity mapping
    # {0: 0, …, 4: 4} and still wrote an encoder to the ledger, wasting
    # a ledger key and obscuring what actually happened. We only skip
    # when the column is ALREADY a dense integer coding [0..k-1], sparse
    # int codes like [0, 2, 5, 7] still get densified as usual.
    col = df[params.column]
    if pd.api.types.is_integer_dtype(col) and not pd.api.types.is_bool_dtype(col):
        uniques = np.asarray(pd.unique(col.dropna()))
        if len(uniques) > 0:
            min_val = int(uniques.min())
            max_val = int(uniques.max())
            if min_val == 0 and max_val == len(uniques) - 1:
                return ToolResult(
                    message=(
                        f"Skipped: '{params.column}' is already a dense "
                        f"integer coding [0..{max_val}]; label_encode would "
                        f"produce an identity mapping. No change made."
                    ),
                )

    le = LabelEncoder()
    df[params.column] = le.fit_transform(df[params.column])
    mapping = dict(zip(le.classes_, le.transform(le.classes_), strict=True))
    await ledger.put(params.dataset, df)
    await ledger.put(f"{params.column}_encoder", le)
    await record_dataset_mutation(
        ledger,
        "label_encode",
        params,
        reason=f"label_encode rewrote {params.column!r}",
    )

    return ToolResult(
        message=f"Label-encoded '{params.column}'. Mapping: {mapping}. Encoder stored.",
    )


async def target_encode(ledger: Ledger, params: TargetEncodeParams) -> ToolResult:
    """Target-encode categorical columns using mean of the target per category."""
    df: pd.DataFrame = (await ledger.get(params.dataset)).copy()

    # Validate columns exist
    missing = [c for c in params.columns if c not in df.columns]
    if missing:
        return ToolResult(
            message=f"Error: columns {missing} not found in dataset. Available: {list(df.columns)}"
        )
    if params.target_col not in df.columns:
        return ToolResult(
            message=f"Error: target column '{params.target_col}' not found. Available: {list(df.columns)}"
        )

    from governor_ds_tools.tools._helpers import (
        check_categorical_cardinality,
        get_group_col,
        record_dataset_mutation,
    )

    group_col = await get_group_col(ledger)
    if group_col and group_col in params.columns:
        return ToolResult(
            message=(
                f"Error: target_encode refused on the CV group column "
                f"{group_col!r}, encoded values would leak training-"
                f"group target means into the model, defeating "
                f"GroupKFold. Drop the column or use within-group "
                f"aggregates over other columns instead."
            ),
        )

    gate_err = check_categorical_cardinality(
        df,
        params.columns,
        params.max_cardinality,
        "target_encode",
        override=params.override_cardinality_gate,
    )
    if gate_err:
        return ToolResult(message=gate_err)

    # Low-cardinality reject. Target-encoding a column with ≤2 unique
    # values just rescales the two categories to ``{mean(y|cat=0),
    # mean(y|cat=1)}``, mathematically equivalent to the original
    # binary for any tree model (trees are scale-invariant), and for
    # linear models the downstream StandardScaler produces an
    # indistinguishable feature. Worse, a target-mean encoding on two
    # values has no meaningful smoothing and cleanly leaks the target
    # into the feature. Seen in the 2026-04-21 CLTV run where Tuning
    # instructed FE to target_encode num_policies (binary 0/1) as the
    # fix for a plateau, it produced no improvement and risked leakage.
    # Reject rather than warn: the call is net-negative and the caller
    # should either skip it or call add_binned_feature if they want
    # more resolution first.
    low_card = [col for col in params.columns if int(df[col].nunique(dropna=True)) <= 2]
    if low_card:
        return ToolResult(
            message=(
                f"Error: target_encode rejected for {low_card!r}, each "
                f"has ≤2 unique values, so target-encoding rescales the "
                f"categories to {{mean(y|cat)}} which is equivalent to "
                f"the original binary for tree models (scale-invariant) "
                f"and near-equivalent for linear models after scaling. "
                f"It also leaks the target without meaningful smoothing "
                f"on 2 categories. Skip these columns, or call "
                f"add_binned_feature to create more resolution first. "
                f"To apply target_encode to the other columns, re-call "
                f"with just the higher-cardinality names."
            ),
        )

    # When the dataset is a concat_train_test panel, the target column has
    # NaN on the unlabeled test rows.  sklearn's TargetEncoder raises
    # "Input y contains NaN" if those rows are included.  Auto-filter to
    # labeled rows for fit, then transform the full frame so both halves
    # get encoded values.  This mirrors what the user would have to do
    # manually and avoids a confusing error.
    target_series = df[params.target_col]
    target_has_nan = target_series.isna().any()
    if target_has_nan:
        labeled_mask = target_series.notna()
        n_labeled = int(labeled_mask.sum())
        n_unlabeled = len(df) - n_labeled
        if n_labeled == 0:
            return ToolResult(
                message=(
                    "Error: target column has no non-NaN values, cannot "
                    "fit target encoding. Check that the dataset contains "
                    "labeled rows."
                ),
            )

    enc = TargetEncoder()
    leakage_note = ""
    if params.time_col is not None:
        if params.time_col not in df.columns:
            return ToolResult(
                message=(
                    f"Error: time_col {params.time_col!r} not found in dataset. "
                    f"Available: {list(df.columns)}"
                ),
            )
        # Temporal 80/20 split on time_col. Train rows get OOF encoding
        # (sklearn's fit_transform default, CV=5) so within-train leakage
        # is bounded; test rows get the train-fit encoding via transform
        # so they never saw their own targets. This is the discipline
        # that fit_transform-on-full-data violates.
        order = df[params.time_col].argsort().to_numpy()
        split_at = int(0.8 * len(df))
        if split_at < 1 or split_at >= len(df):
            return ToolResult(
                message=(
                    f"Error: time_col split produced degenerate partitions "
                    f"(split_at={split_at}, n={len(df)}). Dataset is too small "
                    f"for temporal target encoding."
                ),
            )
        train_idx = order[:split_at]
        test_idx = order[split_at:]
        # Filter out NaN-target rows from the fit portion (concat_train_test
        # panels have NaN targets on unlabeled test rows).
        train_df = df.iloc[train_idx]
        if target_has_nan:
            train_labeled = train_df[train_df[params.target_col].notna()]
            if len(train_labeled) == 0:
                return ToolResult(
                    message=(
                        "Error: the earliest 80% of rows (by time_col) "
                        "contain no labeled targets, cannot fit target "
                        "encoding on the train split. Check that labeled "
                        "and unlabeled rows overlap in the time dimension."
                    ),
                )
        else:
            train_labeled = train_df
        encoded_train = enc.fit_transform(
            train_labeled[params.columns],
            train_labeled[params.target_col],
        )
        # Transform ALL rows (including unlabeled) so both halves get values.
        encoded_test = enc.transform(df.iloc[test_idx][params.columns])
        # For NaN-target panels, fit_transform only returned the labeled
        # subset of train. Transform the unlabeled train rows separately and
        # reassemble, do NOT re-transform the labeled rows, which would
        # overwrite CV-smoothed values with naive target means.
        if target_has_nan and len(train_labeled) < len(train_df):
            unlabeled_train_mask = train_df[params.target_col].isna()
            encoded_unlabeled_train = enc.transform(
                train_df.loc[unlabeled_train_mask, params.columns]
            )
            full_train_encoded = np.empty((len(train_df), len(params.columns)), dtype=float)
            full_train_encoded[~unlabeled_train_mask.values] = encoded_train  # type: ignore[operator]  # a boolean mask's values are a numpy array
            full_train_encoded[unlabeled_train_mask.values] = encoded_unlabeled_train  # type: ignore[index]  # a boolean mask's values are a numpy array
            encoded_train = full_train_encoded
        encoded = np.empty((len(df), len(params.columns)), dtype=float)
        encoded[train_idx] = encoded_train
        encoded[test_idx] = encoded_test
        leakage_note = (
            f" Fit on earliest 80% by {params.time_col!r} (rows 0-{split_at - 1}) "
            f"to prevent temporal target leakage; train rows got OOF encoding."
        )
    else:
        if target_has_nan:
            # concat_train_test panel: fit_transform on labeled rows (uses
            # internal CV for anti-leakage smoothing), then transform on
            # unlabeled rows. fit_transform is NOT equivalent to fit+transform
            # for sklearn's TargetEncoder, fit_transform uses cross-fitting
            # to regularize the training encodings, while fit+transform
            # applies naive target means. Using fit_transform on labeled rows
            # preserves the anti-leakage property.
            labeled_idx = df.index[labeled_mask]
            unlabeled_idx = df.index[~labeled_mask]
            encoded_labeled = enc.fit_transform(
                df.loc[labeled_idx, params.columns],
                df.loc[labeled_idx, params.target_col],
            )
            encoded_unlabeled = enc.transform(df.loc[unlabeled_idx, params.columns])
            encoded = np.empty((len(df), len(params.columns)), dtype=float)
            encoded[labeled_mask.values] = encoded_labeled  # type: ignore[index]  # a boolean mask's values are a numpy array
            encoded[~labeled_mask.values] = encoded_unlabeled  # type: ignore[operator]  # a boolean mask's values are a numpy array
            leakage_note = (
                f" Target had {n_unlabeled:,} NaN rows (concat_train_test panel) "
                f",  fit_transform on {n_labeled:,} labeled rows (CV-smoothed), "
                f"transform on {n_unlabeled:,} unlabeled rows. "
                f"No time_col passed, for forecasting, pass time_col to "
                f"prevent temporal target leakage."
            )
        else:
            # Fall back to OOF fit_transform across the full dataset. Safer
            # than a naive fit on all data, but still prone to leakage when
            # a downstream temporal split splits categories that were
            # encoded using their future target values. Warn accordingly.
            encoded = enc.fit_transform(df[params.columns], df[params.target_col])
            leakage_note = (
                " No time_col passed, used OOF encoding on the full dataset. "
                "For forecasting, pass time_col to prevent temporal target leakage."
            )
    # TargetEncoder returns a numpy array, assign back with proper column names
    for i, col in enumerate(params.columns):
        df[col] = encoded[:, i]
    await ledger.put(params.dataset, df)
    await ledger.put(f"{params.dataset}_target_encoder", enc)
    await record_dataset_mutation(
        ledger,
        "target_encode",
        params,
        reason=f"target_encode rewrote {params.columns}",
    )
    return ToolResult(
        message=(
            f"Target-encoded {params.columns} using target '{params.target_col}'. "
            f"Encoder stored.{leakage_note}"
        ),
    )


async def frequency_encode(
    ledger: Ledger,
    params: FrequencyEncodeParams,
) -> ToolResult:
    """Replace categorical values with their frequency in the dataset."""
    from governor_ds_tools.tools._helpers import record_dataset_mutation

    df: pd.DataFrame = (await ledger.get(params.dataset)).copy()

    missing = [c for c in params.columns if c not in df.columns]
    if missing:
        return ToolResult(
            message=f"Error: columns {missing} not found in dataset. Available: {list(df.columns)}"
        )

    new_cols: list[str] = []
    for col in params.columns:
        freq = df[col].map(df[col].value_counts(dropna=False)) / len(df)
        out_name = f"{col}_freq"
        if params.log1p:
            import numpy as np

            freq = np.log1p(freq)  # type: ignore[assignment]  # np.log1p of a Series is a Series at run time
            out_name = f"{col}_freq_log1p"
        df[out_name] = freq.astype("float64")
        new_cols.append(out_name)

    await ledger.put(params.dataset, df)
    await record_dataset_mutation(
        ledger,
        "frequency_encode",
        params,
        reason=f"frequency_encode added {new_cols}",
    )
    return ToolResult(
        message=(
            f"Frequency-encoded {params.columns} → new columns: {new_cols}. "
            f"Each value replaced by its relative frequency (count / n_rows)"
            f"{' with log1p' if params.log1p else ''}."
        ),
    )


async def extract_date_features(ledger: Ledger, params: ExtractDateFeaturesParams) -> ToolResult:
    """Extract calendar features from a date/datetime column."""
    df: pd.DataFrame = (await ledger.get(params.dataset)).copy()

    if params.date_col not in df.columns:
        return ToolResult(
            message=f"Error: column {params.date_col!r} not found. Available: {list(df.columns)}"
        )

    dt = pd.to_datetime(df[params.date_col])

    all_features = {
        "year": dt.dt.year,
        "month": dt.dt.month,
        "day": dt.dt.day,
        "day_of_week": dt.dt.dayofweek,
        "day_of_year": dt.dt.dayofyear,
        "week_of_year": dt.dt.isocalendar().week.astype(int),
        "quarter": dt.dt.quarter,
        "is_weekend": (dt.dt.dayofweek >= 5).astype(int),
    }

    selected: list[str] = params.features or list(all_features.keys())  # type: ignore[assignment]  # a list of feature names, as GOVERNOR
    created = []

    for feat in selected:
        if feat not in all_features:
            continue
        col_name = f"{params.date_col}_{feat}"
        df[col_name] = all_features[feat]
        created.append(col_name)

    # Always emit a monotonic integer ordinal (days since 1970-01-01) so
    # downstream forecasting tools have a valid `time_col` even when
    # drop_original=True. Previously the 2026-04-22 store-sales run
    # wasted a full Modeling→FeatureEngineering backtrack churning
    # through interaction terms to manufacture a monotonic column.
    # Route through timedelta.total_seconds so the computation works
    # regardless of the underlying datetime resolution (ns/us/ms/s) and
    # NaT stays as NaN instead of collapsing to int64's min sentinel.
    ordinal_col = f"{params.date_col}_ordinal"
    days_since_epoch = (dt - pd.Timestamp("1970-01-01")).dt.total_seconds() // 86400
    df[ordinal_col] = days_since_epoch.astype("Int64")
    created.append(ordinal_col)

    if params.drop_original:
        df = df.drop(columns=[params.date_col])

    from governor_ds_tools.tools._helpers import record_dataset_mutation

    await ledger.put(params.dataset, df)
    await record_dataset_mutation(
        ledger,
        "extract_date_features",
        params,
        reason=f"extract_date_features added {created}",
    )
    return ToolResult(
        message=(
            f"Extracted {len(created)} date features from '{params.date_col}': {created}. "
            f"Shape: {df.shape}. Use {ordinal_col!r} as time_col for forecasting."
        ),
    )


async def add_lag_features(ledger: Ledger, params: AddLagFeaturesParams) -> ToolResult:
    """Add lag and rolling-window features for a column, sorted by time.

    When *group_cols* is provided, lags are computed per-group (e.g.
    per-store, per-product) so each entity's lag refers to its own
    previous value rather than the previous row in the global dataframe.
    """
    df: pd.DataFrame = (await ledger.get(params.dataset)).copy()

    if params.column not in df.columns:
        return ToolResult(
            message=f"Error: column {params.column!r} not found. Available: {list(df.columns)}"
        )

    group_cols = params.group_cols or []

    # Sort by group + time so lags are computed correctly within each
    # group. The sort is undone after the shift/rolling computations:
    # leaving the frame re-sorted silently breaks positional contracts
    # downstream (holdout selection, prediction→id mapping), the
    # 2026-06-11 s6e5 run re-sorted at FE iteration 4 and stacked OOF
    # arrays for different rows as a result.
    sort_cols: list[str] = []
    if group_cols:
        sort_cols.extend(group_cols)
    if params.time_col and params.time_col in df.columns:
        sort_cols.append(params.time_col)
    restore_order_col = "__add_lag_features_orig_order"
    if sort_cols:
        df[restore_order_col] = np.arange(len(df))
        df = df.sort_values(sort_cols)

    lags = params.lags if params.lags is not None else [1, 7, 14]
    rolling_windows = params.rolling_windows if params.rolling_windows is not None else [7, 14]
    created: list[str] = []

    # Negative lags are leads: shift(-n) pulls the value n rows ahead.
    # Name them {col}_lead_{n} rather than {col}_lag_-n. Leads are
    # legitimate transductive features under a STRATIFIED-RANDOM split
    # (train/test interleaved within groups); under GROUPED they leak.
    def _lag_name(lag: int) -> str:
        return f"{params.column}_lead_{-lag}" if lag < 0 else f"{params.column}_lag_{lag}"

    if group_cols:
        for lag in lags:
            col_name = _lag_name(lag)
            df[col_name] = df.groupby(group_cols)[params.column].shift(lag)
            created.append(col_name)

        for w in rolling_windows:
            col_name = f"{params.column}_roll_mean_{w}"
            df[col_name] = df.groupby(group_cols)[params.column].transform(
                lambda x, window=w: x.shift(1).rolling(window).mean()
            )
            created.append(col_name)
    else:
        for lag in lags:
            col_name = _lag_name(lag)
            df[col_name] = df[params.column].shift(lag)
            created.append(col_name)

        for w in rolling_windows:
            col_name = f"{params.column}_roll_mean_{w}"
            df[col_name] = df[params.column].shift(1).rolling(w).mean()
            created.append(col_name)

    if sort_cols:
        df = df.sort_values(restore_order_col).drop(
            columns=[restore_order_col],
        )

    # Lag/rolling shifts inherently produce NaNs in the first 1..max(lag)
    # rows of each group (or the head of the frame if ungrouped). The
    # tool used to dropna(subset=created) here, which on the 2026-05-17
    # F1 pit-stop run collapsed the dataset from 439,140 → 2,190 rows
    # (group_cols=[Driver,Race,Year,Stint] with lags up to 3 and roll-5
    # erased the first ~5 rows of every stint, i.e. nearly all of them).
    # The collapse also broke the positive-class rate (19.8% → 0.9%) so
    # the held-out test ended up with 4 positives and roc_auc was N/A
    # for the whole run. Keep the NaN rows now and surface a count per
    # column so the caller can decide between impute_nulls or a
    # targeted drop_columns.
    nan_counts: dict[str, int] = {c: int(df[c].isna().sum()) for c in created}
    total_nan = sum(nan_counts.values())

    from governor_ds_tools.tools._helpers import record_dataset_mutation

    await ledger.put(params.dataset, df)
    await record_dataset_mutation(
        ledger,
        "add_lag_features",
        params,
        reason=f"add_lag_features added {len(created)} lag/rolling columns",
    )
    group_msg = f" per group ({group_cols})" if group_cols else ""
    follow_up = (
        f" Introduced {total_nan} NaN cells across the new columns "
        f"(per-column: {nan_counts}). Call impute_nulls on these columns "
        f"before fitting, the rows are preserved, not dropped, to avoid "
        f"collapsing the dataset and skewing the class distribution."
        if total_nan
        else ""
    )
    return ToolResult(
        message=(
            f"Added {len(lags)} lags + {len(rolling_windows)} rolling windows "
            f"for '{params.column}'{group_msg}. "
            f"Created {len(created)} features. Shape: {df.shape}.{follow_up}"
        ),
    )


async def log_transform(ledger: Ledger, params: LogTransformParams) -> ToolResult:
    """Apply log1p (or expm1 inverse) transform to columns.

    The forward direction supports three modes, see LogTransformParams
    for details. ``raw`` mode refuses a column with ``min(x) <= -1`` so
    we never silently emit NaN/-inf that poisons downstream features
    (the heart-disease oldpeak case).
    """
    df: pd.DataFrame = (await ledger.get(params.dataset)).copy()

    missing = [c for c in params.columns if c not in df.columns]
    if missing:
        return ToolResult(
            message=f"Error: columns {missing} not found. Available: {list(df.columns)}"
        )

    from governor_ds_tools.tools._helpers import (
        record_dataset_mutation,
        reserved_column_refusal,
    )

    refusal = reserved_column_refusal(params.columns, "log_transform")
    if refusal:
        return ToolResult(message=refusal)

    if params.inverse:
        for c in params.columns:
            df[c] = np.expm1(df[c])
        direction = "expm1 (inverse log)"
    else:
        if params.mode == "raw":
            unsafe = [
                c for c in params.columns if pd.to_numeric(df[c], errors="coerce").min() <= -1
            ]
            if unsafe:
                return ToolResult(
                    message=(
                        f"Error: log_transform mode='raw' refused on "
                        f"{unsafe}: at least one value is <= -1, where "
                        f"log1p(x) = log(1 + x) produces -inf/NaN and "
                        f"silently corrupts downstream features. Options: "
                        f"(a) mode='clip_nonneg', negatives become 0 "
                        f"(simple, loses sign); (b) mode='signed', "
                        f"sign(x) * log1p(|x|) preserves sign and is "
                        f"monotonic through 0 (right choice when the "
                        f"sign carries meaning, e.g. clinical ST "
                        f"depression). For non-negative columns only, "
                        f"mode='raw' is the default."
                    ),
                )
            for c in params.columns:
                df[c] = np.log1p(df[c])
            direction = "log1p"
        elif params.mode == "clip_nonneg":
            for c in params.columns:
                df[c] = np.log1p(np.maximum(df[c], 0.0))
            direction = "log1p(clip_nonneg)"
        else:  # signed
            for c in params.columns:
                series = df[c]
                df[c] = np.sign(series) * np.log1p(np.abs(series))
            direction = "sign * log1p(abs)"

    await ledger.put(params.dataset, df)
    await record_dataset_mutation(
        ledger,
        "log_transform",
        params,
        reason=f"log_transform applied {direction} to {params.columns}",
    )

    # Track which columns have been log-transformed so downstream metrics
    # (e.g. RMSLE) can avoid double-logging.
    if not params.inverse:
        try:
            existing: list[str] = await ledger.get("_config_log_transformed_cols")
        except KeyError, TypeError:
            existing = []
        updated = list(set(existing + params.columns))
        await ledger.put("_config_log_transformed_cols", updated)

    return ToolResult(
        message=f"Applied {direction} to {params.columns}.",
    )


async def merge_datasets(ledger: Ledger, params: MergeDatasetsParams) -> ToolResult:
    """Merge two datasets on shared columns."""
    left_df: pd.DataFrame = (await ledger.get(params.left)).copy()
    right_df: pd.DataFrame = await ledger.get(params.right)

    # Validate join columns exist in both
    missing_left = [c for c in params.on if c not in left_df.columns]
    missing_right = [c for c in params.on if c not in right_df.columns]
    if missing_left:
        return ToolResult(
            message=f"Error: join columns {missing_left} not found in '{params.left}'. "
            f"Available: {list(left_df.columns)}"
        )
    if missing_right:
        return ToolResult(
            message=f"Error: join columns {missing_right} not found in '{params.right}'. "
            f"Available: {list(right_df.columns)}"
        )

    # Optional right-side renames. Disambiguates column-name collisions
    # pre-merge so we don't produce pandas-suffixed type_x/type_y pairs
    # downstream. Applied before the grain-dedup pass so either can
    # reason about the final column names.
    rename_note = ""
    if params.rename_right:
        missing_rename = [c for c in params.rename_right if c not in right_df.columns]
        if missing_rename:
            return ToolResult(
                message=(
                    f"Error: rename_right references columns not in "
                    f"'{params.right}': {missing_rename}. "
                    f"Available: {list(right_df.columns)}"
                ),
            )
        # Renaming away a join column breaks the merge, after the rename
        # right wouldn't have the `on` key at all, and pandas would raise
        # a confusing KeyError from deep inside pd.merge. Catch it here
        # with an error message that names the offending pair.
        renamed_join_keys = [old for old in params.rename_right if old in params.on]
        if renamed_join_keys:
            return ToolResult(
                message=(
                    f"Error: rename_right cannot rename join columns "
                    f"{renamed_join_keys}, the merge would lose its key. "
                    f"Rename other columns only, or change the `on` list."
                ),
            )
        collisions = [new for new in params.rename_right.values() if new in left_df.columns]
        if collisions:
            return ToolResult(
                message=(
                    f"Error: rename_right targets {collisions} already exist in "
                    f"'{params.left}', would still collide after the rename. "
                    f"Pick distinct target names."
                ),
            )
        right_df = right_df.rename(columns=dict(params.rename_right))
        rename_note = f" Renamed right columns: {dict(params.rename_right)}."

    # Grain guard. Check whether right has duplicate keys on the join
    # columns, if so a many-to-many join will explode rows. See the
    # on_right_duplicates comment in schemas.py for the full motivation.
    dup_mask = right_df.duplicated(subset=params.on, keep=False)
    dup_count = int(dup_mask.sum())
    deduped_note = ""
    if dup_count > 0:
        if params.on_right_duplicates == "error":
            unique_dup_keys = int(right_df.loc[dup_mask, params.on].drop_duplicates().shape[0])
            sample_keys = (
                right_df.loc[dup_mask, params.on]
                .drop_duplicates()
                .head(3)
                .to_dict(orient="records")
            )
            return ToolResult(
                message=(
                    f"Error: '{params.right}' has {dup_count} duplicate row(s) "
                    f"across {unique_dup_keys} unique key(s) on {params.on}. "
                    f"A {params.how} join would inflate '{params.left}' rows. "
                    f"Sample duplicate keys: {sample_keys}. Re-call with "
                    f"on_right_duplicates='first' to keep the first row per "
                    f"key, or 'explode' to accept row inflation."
                ),
            )
        if params.on_right_duplicates == "first":
            before_right = len(right_df)
            right_df = right_df.drop_duplicates(subset=params.on, keep="first")
            deduped_note = (
                f" Deduplicated right side: {before_right} → {len(right_df)} rows "
                f"({dup_count} duplicate row(s) across unique keys dropped)."
            )
        # explode: fall through with the original right_df

    from governor_ds_tools.tools._helpers import record_dataset_mutation

    before_rows = len(left_df)
    merged = pd.merge(left_df, right_df, on=params.on, how=params.how)
    after_rows = len(merged)

    result_key = params.result_name or params.left
    await ledger.put(result_key, merged)
    await record_dataset_mutation(
        ledger,
        "merge_datasets",
        params,
        reason=f"merge_datasets merged {params.right!r} into {result_key!r}",
    )

    new_cols = [c for c in merged.columns if c not in left_df.columns]
    inflation_note = ""
    if after_rows > before_rows:
        inflation_note = (
            f" WARNING: row count grew {after_rows - before_rows} "
            f"(+{(after_rows - before_rows) / max(before_rows, 1):.1%}), "
            f"grain of '{params.left}' changed."
        )
    return ToolResult(
        message=(
            f"Merged '{params.left}' with '{params.right}' on {params.on} ({params.how} join). "
            f"Rows: {before_rows} → {after_rows}.{inflation_note} "
            f"New columns: {new_cols}. Stored as '{result_key}'."
            f"{rename_note}{deduped_note}"
        ),
    )


async def aggregate_dataset(
    ledger: Ledger,
    params: AggregateDatasetParams,
) -> ToolResult:
    """Group a dataset by keys and reduce each non-grouped column.

    Built to collapse auxiliary lookup tables to one-row-per-key
    before ``merge_datasets``, the holidays_events shape from the
    2026-04-22 store-sales run is the motivating case (350 rows → 312
    unique dates, because National + Regional + Local share dates).
    Using ``merge_datasets`` with ``on_right_duplicates='first'`` on
    that frame silently dropped signal; aggregating with
    ``{type: "max", locale: "max"}`` preserves the "highest-impact
    holiday on this date" semantics the model actually needs.
    """
    from governor_ds_tools.tools._helpers import record_dataset_mutation

    df: pd.DataFrame = (await ledger.get(params.dataset)).copy()

    missing_group = [c for c in params.groupby if c not in df.columns]
    if missing_group:
        return ToolResult(
            message=(
                f"Error: groupby columns {missing_group} not found in "
                f"'{params.dataset}'. Available: {list(df.columns)}"
            ),
        )
    if not params.aggregations:
        return ToolResult(
            message=(
                "Error: aggregations is empty. Pass {col: func, ...} "
                "naming every non-groupby column to carry through, "
                "columns not listed are dropped."
            ),
        )
    missing_agg = [c for c in params.aggregations if c not in df.columns]
    if missing_agg:
        return ToolResult(
            message=(
                f"Error: aggregation columns {missing_agg} not found in "
                f"'{params.dataset}'. Available: {list(df.columns)}"
            ),
        )
    overlap = sorted(set(params.groupby) & set(params.aggregations))
    if overlap:
        return ToolResult(
            message=(
                f"Error: columns {overlap} appear in both groupby and "
                f"aggregations, a groupby key can't simultaneously be "
                f"an aggregation target."
            ),
        )

    # `any`/`all` need truthy input. Coerce explicitly so ints like 0/1
    # (a common encoding for boolean indicators) reduce the way the
    # caller expects rather than tripping a pandas TypeError.
    agg_spec: dict[str, str] = {}
    for col, func in params.aggregations.items():
        if func in ("any", "all") and not pd.api.types.is_bool_dtype(df[col]):
            df[col] = df[col].astype(bool)
        agg_spec[col] = func

    before_rows = len(df)
    # dropna=False so NaN keys don't silently vanish, matches the
    # expectation when the groupby contains a column that can be null.
    aggregated = df.groupby(
        params.groupby,
        as_index=False,
        dropna=False,
    ).agg(agg_spec)
    after_rows = len(aggregated)

    target_name = params.result_name or params.dataset
    await ledger.put(target_name, aggregated)
    await record_dataset_mutation(
        ledger,
        "aggregate_dataset",
        params,
        reason=(
            f"aggregate_dataset reduced {params.dataset!r} by {params.groupby} "
            f"({before_rows} → {after_rows} rows)"
        ),
    )

    return ToolResult(
        message=(
            f"Aggregated '{params.dataset}' by {params.groupby}: "
            f"{before_rows} → {after_rows} rows. "
            f"Aggregations applied: {agg_spec}. "
            f"Stored as '{target_name}'."
        ),
    )


async def add_group_stats(
    ledger: Ledger,
    params: AddGroupStatsParams,
) -> ToolResult:
    """Add within-group aggregate columns merged back to the dataset.

    See :class:`AddGroupStatsParams` for the leak-safety contract and
    naming convention. The 2026-04-20 CLTV run explicitly asked for
    this primitive; pattern recurs across every dataset with
    categorical groupings (per-driver / per-store / per-segment).
    """
    from governor_ds_tools.tools._helpers import (
        get_group_col,
        record_dataset_mutation,
    )

    df: pd.DataFrame = (await ledger.get(params.dataset)).copy()

    # Validate columns
    missing_group = [c for c in params.group_cols if c not in df.columns]
    if missing_group:
        return ToolResult(
            message=(
                f"Error: group_cols {missing_group} not found in "
                f"'{params.dataset}'. Available: {list(df.columns)}"
            ),
        )
    missing_value = [c for c in params.value_cols if c not in df.columns]
    if missing_value:
        return ToolResult(
            message=(
                f"Error: value_cols {missing_value} not found in "
                f"'{params.dataset}'. Available: {list(df.columns)}"
            ),
        )
    if not params.group_cols:
        return ToolResult(message="Error: group_cols must be non-empty.")
    if not params.value_cols:
        return ToolResult(message="Error: value_cols must be non-empty.")
    if not params.aggs:
        return ToolResult(message="Error: aggs must be non-empty.")

    # Leak guard 1: target column would silently become target_encode.
    try:
        target_col = await ledger.get("_config_target_col")
    except KeyError:
        target_col = None
    if isinstance(target_col, str) and target_col in params.value_cols:
        return ToolResult(
            message=(
                f"Error: add_group_stats refused, value_cols includes the "
                f"target column {target_col!r}. Group-mean-of-target is "
                f"exactly what target_encode does, with proper CV/OOF "
                f"handling. Use target_encode for that pattern. To carry "
                f"non-target group statistics, drop {target_col!r} from "
                f"value_cols."
            ),
        )

    # Leak guard: refuse if a downstream split has already been committed.
    # Computing group stats now would mean every group's per-row mean
    # includes the test-side rows of that group, then the merge
    # broadcasts those leaked means back to the test rows. Caller should
    # invoke this BEFORE any fit_* / resample. See class docstring.
    #
    # Exception: if the dataset is in transductive-FE mode (carrying a
    # `_split` column with both 'train' and 'test' values from
    # concat_train_test / re_concat), the "test" rows are the unlabelled
    # Kaggle holdout, not a CV holdout. Their target is NaN, no labels
    # to leak. Including them in per-group means is the *whole point* of
    # transductive FE, so the guard is bypassed.
    df_for_check: pd.DataFrame = await ledger.get(params.dataset)
    in_transductive_mode = "_split" in df_for_check.columns and set(
        df_for_check["_split"].dropna().unique()
    ) >= {"train", "test"}
    try:
        await ledger.get("train_data")
        split_exists = True
    except KeyError:
        split_exists = False
    if split_exists and not in_transductive_mode:
        return ToolResult(
            message=(
                "Error: add_group_stats refused, a held-out train/test "
                "split already exists in the ledger (train_data / "
                "test_data). Group stats computed across the full "
                "dataset would include test-row values in the per-group "
                "aggregate and broadcast them back to the test rows, a "
                "leakage path. Add group stats BEFORE running fit_* / "
                "resample, alongside the other FE primitives. If you "
                "need to retro-fit group stats on the post-split data, "
                "either drop the cached resample by calling re_concat to "
                "re-enter transductive FE mode, or roll back to a clean "
                "FE state."
            ),
        )

    # Leak guard 2: grouping by the workflow's CV holdout key produces
    # all-NaN test features (the test groups aren't in the lookup table).
    workflow_group_col = await get_group_col(ledger)
    if workflow_group_col and workflow_group_col in params.group_cols:
        return ToolResult(
            message=(
                f"Error: add_group_stats refused, group_cols includes the "
                f"workflow's CV group column {workflow_group_col!r}. Per-"
                f"({workflow_group_col}) stats are missing for every test "
                f"group by construction (the holdout groups aren't in the "
                f"training data), so the feature would be NaN for every "
                f"test row. Group by a non-holdout column (e.g. Driver, "
                f"Customer, Product) instead."
            ),
        )

    # Overlap guard: a column can't simultaneously be a group key and an
    # aggregation target, pandas does it, but the result is uninformative
    # (every row of a given group gets the same constant value of that
    # group's key).
    overlap = sorted(set(params.group_cols) & set(params.value_cols))
    if overlap:
        return ToolResult(
            message=(
                f"Error: columns {overlap} appear in both group_cols and "
                f"value_cols, a group key can't simultaneously be a value "
                f"to aggregate."
            ),
        )

    # Compute aggregates. pandas accepts a {col: [funcs]} mapping which
    # produces a MultiIndex column frame we then flatten into the
    # documented naming convention.
    agg_spec: dict[str, list[str]] = {col: list(params.aggs) for col in params.value_cols}
    grouped = df.groupby(params.group_cols, dropna=False, observed=False).agg(agg_spec)
    # Flatten MultiIndex: ("LapTime (s)", "mean") -> "grp_LapTime_(s)__Driver_Year_mean".
    # Sanitize column / group names to safe identifiers for downstream consumers.
    group_token = "_".join(_sanitize_name(g) for g in params.group_cols)
    # MultiIndex from .agg({col: [funcs]}) yields (value_col, agg) tuples,
    # but mypy can't see through pandas' Hashable-typed Index iteration so
    # we cast each entry through tuple() before unpacking.
    flat_names: list[str] = []
    for col_entry in grouped.columns:
        value_col, agg = tuple(col_entry)
        flat_names.append(
            f"{params.output_prefix}{_sanitize_name(str(value_col))}__{group_token}_{agg}"
        )
    grouped.columns = pd.Index(flat_names)
    grouped = grouped.reset_index()

    # Merge back. Left-join preserves the original row count even when a
    # group key combination has no data (rare; pandas usually creates an
    # entry for every observed combination).
    before_cols = set(df.columns)
    before_rows = len(df)
    df = df.merge(grouped, on=params.group_cols, how="left")
    if len(df) != before_rows:
        return ToolResult(
            message=(
                f"Error: merge produced row-count drift "
                f"({before_rows} → {len(df)}), the per-group lookup must "
                f"have had duplicate keys, which shouldn't happen after a "
                f"groupby. Refusing to commit a malformed dataset."
            ),
        )
    created = sorted(set(df.columns) - before_cols)

    await ledger.put(params.dataset, df)
    await record_dataset_mutation(
        ledger,
        "add_group_stats",
        params,
        reason=(
            f"add_group_stats added {len(created)} group-aggregate columns "
            f"over group_cols={params.group_cols}"
        ),
    )

    return ToolResult(
        message=(
            f"Added {len(created)} group-stat columns by "
            f"{params.group_cols} on {params.value_cols} "
            f"(aggs={list(params.aggs)}). Shape: {df.shape}. "
            f"New columns: {created}."
        ),
    )


async def add_trend_features(
    ledger: Ledger,
    params: AddTrendFeaturesParams,
) -> ToolResult:
    """Add per-group OLS slope features (value_col vs order_col).

    See :class:`AddTrendFeaturesParams` for the leak-safety contract and
    naming convention. Fills the slope/trend gap that neither
    ``add_group_stats`` (order-agnostic reducers) nor ``add_lag_features``
    (rolling means only) could express.
    """
    from governor_ds_tools.tools._helpers import (
        get_group_col,
        record_dataset_mutation,
    )

    df: pd.DataFrame = (await ledger.get(params.dataset)).copy()

    # --- Column existence / non-empty validation -----------------------
    missing_group = [c for c in params.group_cols if c not in df.columns]
    if missing_group:
        return ToolResult(
            message=(
                f"Error: group_cols {missing_group} not found in "
                f"'{params.dataset}'. Available: {list(df.columns)}"
            ),
        )
    missing_value = [c for c in params.value_cols if c not in df.columns]
    if missing_value:
        return ToolResult(
            message=(
                f"Error: value_cols {missing_value} not found in "
                f"'{params.dataset}'. Available: {list(df.columns)}"
            ),
        )
    if params.order_col not in df.columns:
        return ToolResult(
            message=(
                f"Error: order_col {params.order_col!r} not found in "
                f"'{params.dataset}'. Available: {list(df.columns)}"
            ),
        )
    if not params.group_cols:
        return ToolResult(message="Error: group_cols must be non-empty.")
    if not params.value_cols:
        return ToolResult(message="Error: value_cols must be non-empty.")

    # --- Leak guard 1: target column -----------------------------------
    try:
        target_col = await ledger.get("_config_target_col")
    except KeyError:
        target_col = None
    if isinstance(target_col, str) and target_col in params.value_cols:
        return ToolResult(
            message=(
                f"Error: add_trend_features refused, value_cols includes "
                f"the target column {target_col!r}. A per-group slope of "
                f"the target leaks label information; use target_encode "
                f"for target-derived features."
            ),
        )

    # --- order_col placement guards ------------------------------------
    if params.order_col in params.value_cols:
        return ToolResult(
            message=(
                f"Error: order_col {params.order_col!r} also appears in "
                f"value_cols, the slope of a column against itself is "
                f"always 1 and carries no signal."
            ),
        )
    if params.order_col in params.group_cols:
        return ToolResult(
            message=(
                f"Error: order_col {params.order_col!r} also appears in "
                f"group_cols, it is constant within each group, so the "
                f"slope is undefined (zero variance on the x-axis)."
            ),
        )

    # --- Leak guard 2: split already committed (mirrors add_group_stats).
    # A whole-group slope broadcast back would fold test-row values into
    # the aggregate unless we are in transductive-FE mode (unlabelled
    # Kaggle holdout carried via a `_split` column, no labels to leak).
    df_for_check: pd.DataFrame = await ledger.get(params.dataset)
    in_transductive_mode = "_split" in df_for_check.columns and set(
        df_for_check["_split"].dropna().unique()
    ) >= {"train", "test"}
    try:
        await ledger.get("train_data")
        split_exists = True
    except KeyError:
        split_exists = False
    if split_exists and not in_transductive_mode:
        return ToolResult(
            message=(
                "Error: add_trend_features refused, a held-out train/test "
                "split already exists in the ledger (train_data / "
                "test_data). A per-group slope computed across the full "
                "dataset would fold test-row values into the aggregate and "
                "broadcast them back to the test rows, a leakage path. Add "
                "trend features BEFORE running fit_* / resample, alongside "
                "the other FE primitives, or re_concat to re-enter "
                "transductive FE mode."
            ),
        )

    # --- Leak guard 3: workflow CV holdout key -------------------------
    workflow_group_col = await get_group_col(ledger)
    if workflow_group_col and workflow_group_col in params.group_cols:
        return ToolResult(
            message=(
                f"Error: add_trend_features refused, group_cols includes "
                f"the workflow's CV group column {workflow_group_col!r}. "
                f"Per-({workflow_group_col}) slopes are missing for every "
                f"test group by construction, so the feature would be NaN "
                f"for every test row. Group by a non-holdout column "
                f"(e.g. Driver, Stint) instead."
            ),
        )

    # --- Overlap guard -------------------------------------------------
    overlap = sorted(set(params.group_cols) & set(params.value_cols))
    if overlap:
        return ToolResult(
            message=(
                f"Error: columns {overlap} appear in both group_cols and "
                f"value_cols, a group key can't simultaneously be a value "
                f"to fit a slope on."
            ),
        )

    # --- Per-group OLS slope via grouped sums (vectorised closed form) -
    # slope_g = Sxy / Sxx where Sxy = Σ(x-x̄)(y-ȳ) = Σxy - (Σx)(Σy)/n and
    # Sxx = Σ(x-x̄)² = Σx² - (Σx)²/n. Computed per group with a single
    # groupby over the rows where both x and y are present.
    group_token = "_".join(_sanitize_name(g) for g in params.group_cols)
    order_token = _sanitize_name(str(params.order_col))
    x_all = pd.to_numeric(df[params.order_col], errors="coerce")
    before_rows = len(df)
    created: list[str] = []

    # Resolve every output name up front so we can (a) reject the case
    # where two value_cols sanitize to the same column name, the second
    # merge would silently suffix both to `_x`/`_y` and lose them, and
    # (b) make re-invocation idempotent: an output column left over from a
    # prior call (retry, FE re-entry) is dropped before the merge so we
    # overwrite cleanly instead of producing suffixed duplicates.
    col_names = [
        f"{params.output_prefix}{_sanitize_name(str(value_col))}__"
        f"{group_token}_slope_vs_{order_token}"
        for value_col in params.value_cols
    ]
    dupes = sorted({c for c in col_names if col_names.count(c) > 1})
    if dupes:
        return ToolResult(
            message=(
                f"Error: value_cols map to colliding output column "
                f"name(s) {dupes} after sanitization, two value columns "
                f"differ only in characters the naming convention strips "
                f"(spaces, parentheses). Rename or run them in separate "
                f"calls so each slope feature gets a distinct column."
            ),
        )
    pre_existing = [c for c in col_names if c in df.columns]
    if pre_existing:
        df = df.drop(columns=pre_existing)

    for value_col, col_name in zip(params.value_cols, col_names, strict=True):
        y_all = pd.to_numeric(df[value_col], errors="coerce")
        work = pd.DataFrame({g: df[g] for g in params.group_cols})
        work["_x"] = x_all
        work["_y"] = y_all
        work = work.dropna(subset=["_x", "_y"])
        work["_xx"] = work["_x"] * work["_x"]
        work["_xy"] = work["_x"] * work["_y"]
        agg = work.groupby(
            params.group_cols,
            dropna=False,
            observed=False,
        ).agg(
            n=("_x", "count"),
            sx=("_x", "sum"),
            sy=("_y", "sum"),
            sxx=("_xx", "sum"),
            sxy=("_xy", "sum"),
        )
        sxx = agg["sxx"] - agg["sx"] ** 2 / agg["n"]
        sxy = agg["sxy"] - agg["sx"] * agg["sy"] / agg["n"]
        slope = sxy / sxx
        # Undefined when <2 points (n<2) or zero x-variance (sxx==0).
        slope = slope.where((agg["n"] >= 2) & (sxx != 0))
        slope.name = col_name
        df = df.merge(
            slope.reset_index(),
            on=params.group_cols,
            how="left",
        )
        if len(df) != before_rows:
            return ToolResult(
                message=(
                    f"Error: merge produced row-count drift "
                    f"({before_rows} → {len(df)}) building {col_name!r}, "
                    f"the per-group slope lookup had duplicate keys, which "
                    f"shouldn't happen after a groupby. Refusing to commit."
                ),
            )
        created.append(col_name)

    nan_counts: dict[str, int] = {c: int(df[c].isna().sum()) for c in created}
    total_nan = sum(nan_counts.values())

    await ledger.put(params.dataset, df)
    await record_dataset_mutation(
        ledger,
        "add_trend_features",
        params,
        reason=(
            f"add_trend_features added {len(created)} per-group slope "
            f"columns over group_cols={params.group_cols} "
            f"vs {params.order_col!r}"
        ),
    )

    follow_up = (
        f" {total_nan} NaN cells across the new columns "
        f"(per-column: {nan_counts}), groups with <2 valid points or no "
        f"variance in {params.order_col!r}. Call impute_nulls before "
        f"fitting if needed."
        if total_nan
        else ""
    )
    return ToolResult(
        message=(
            f"Added {len(created)} slope columns by {params.group_cols} "
            f"on {params.value_cols} vs {params.order_col!r}. "
            f"Shape: {df.shape}. New columns: {created}.{follow_up}"
        ),
    )


def _sanitize_name(name: str) -> str:
    """Coerce a column name into an identifier-safe suffix for the
    naming convention. Spaces / parentheses / brackets become
    underscores; the rest passes through. Mirrors what the F1
    ``LapTime (s)`` column needs to stay greppable in downstream
    feature lists."""
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


async def resample(
    ledger: Ledger,
    params: ResampleParams,
    *,
    progress_cb: Callable[[str], None] | None = None,
) -> ToolResult:
    """Resample the training split to address class imbalance.

    Splits the dataset 80/20 (random_state=42, stratified) first, then
    applies the chosen sampler to the *training* portion only. The test
    portion is left untouched so held-out evaluation never sees synthetic
    samples. ``train_data`` and ``test_data`` are written to the ledger;
    subsequent ``fit_*`` calls detect matching feature columns on the
    source dataset and reuse this split, preserving the leakage-free
    boundary end-to-end.

    SMOTE requires fully numeric features (no ``category`` dtype columns).
    ``random_oversample`` / ``random_undersample`` replicate or drop whole
    rows and therefore accept any dtype.
    """
    from governor_ds_tools.tools._helpers import (
        _auto_encode_target,
        _is_classification,
        get_group_col,
        prepare_tree_features,
    )

    progress = progress_cb or (lambda _msg: None)

    df: pd.DataFrame = await ledger.get(params.dataset)
    if params.target_col not in df.columns:
        return ToolResult(
            message=(
                f"Error: target column {params.target_col!r} not found. Columns: {list(df.columns)}"
            ),
        )

    # Reject if the dataset still has the transductive-FE marker column.
    # concat_train_test left it in place; the caller must invoke
    # split_off_unlabelled before resample so the unlabelled holdout
    # rows (target NaN, no labels to stratify on) don't enter the
    # train/test split.
    from governor_ds_tools.tools.cleaning import (
        _SPLIT_MARKER_COLUMN,
    )

    if _SPLIT_MARKER_COLUMN in df.columns:
        return ToolResult(
            message=(
                f"Error: resample refused, {params.dataset!r} still has the "
                f"{_SPLIT_MARKER_COLUMN!r} marker column from concat_train_test, "
                f"which means the unlabelled holdout rows haven't been split "
                f"off yet. Call split_off_unlabelled(dataset={params.dataset!r}) "
                f"before resample. (Resample needs a labelled-only frame for "
                f"the stratified 80/20; the unlabelled rows would either crash "
                f"the stratify or silently pollute the holdout split.)"
            ),
        )

    group_col = await get_group_col(ledger)
    if group_col:
        return ToolResult(
            message=(
                f"Error: resample is incompatible with --group-col "
                f"{group_col!r}. Synthetic SMOTE rows interpolate between "
                f"real rows that may belong to different groups, and "
                f"random oversampling duplicates whole groups into the "
                f"training set, both break the group-disjoint invariant "
                f"the CV folds rely on. Address imbalance via "
                f"class_weight='balanced' in fit_* params instead."
            ),
        )

    y_raw = df[params.target_col]
    if not _is_classification(y_raw):
        return ToolResult(
            message=(
                "Error: resample only supports classification targets. "
                "For regression, the notion of 'class imbalance' doesn't apply."
            ),
        )

    y, encoder = _auto_encode_target(y_raw)
    if encoder is not None:
        await ledger.put(f"{params.target_col}_encoder", encoder)

    feature_cols, _dropped, has_cat = prepare_tree_features(
        df,
        {params.target_col},
        caller="resample",
    )
    if params.method == "smote" and has_cat:
        cat_cols = [c for c in feature_cols if df[c].dtype.name == "category"]
        return ToolResult(
            message=(
                f"Error: SMOTE requires fully numeric features but found "
                f"category columns: {cat_cols}. Either encode them first "
                f"(one_hot_encode / target_encode) or use "
                f"method='random_oversample' which preserves dtypes."
            ),
        )
    x = df[feature_cols]

    # Holdout selection mirrors load_or_split_train_test: pin by row uid
    # (scoped to this dataset ref) so resample evaluates on the SAME rows
    # as every other split producer. Before this, resample drew its own
    # positional split, after any frame reorder, previously-pinned
    # holdout rows silently entered the SMOTE training pool, and its OOF
    # hashes could never match the pinned era's.
    from governor_ds_tools.tools._helpers import (
        _ROW_UID_COLUMN,
        _get_pinned_holdout_uids,
        _store_pinned_holdout_uids,
        ensure_row_uids,
    )

    df, uids_created = await ensure_row_uids(ledger, df)
    if uids_created:
        await ledger.put(params.dataset, df)
    uid_vals = df[_ROW_UID_COLUMN].to_numpy()

    pinned_uids = await _get_pinned_holdout_uids(ledger, params.dataset)
    test_pos = None
    if pinned_uids is not None:
        membership = np.isin(uid_vals, pinned_uids)
        if int(membership.sum()) == len(pinned_uids):
            pos = np.flatnonzero(membership)
            test_pos = pos[np.argsort(uid_vals[pos], kind="stable")]
    if test_pos is None:
        _, raw_test_pos = train_test_split(
            np.arange(len(df)),
            test_size=0.2,
            random_state=42,
            stratify=y,
        )
        test_pos = raw_test_pos[np.argsort(uid_vals[raw_test_pos], kind="stable")]
        await _store_pinned_holdout_uids(
            ledger,
            params.dataset,
            uid_vals[test_pos],
        )

    holdout_mask = np.zeros(len(df), dtype=bool)
    holdout_mask[test_pos] = True
    x_train = x.iloc[~holdout_mask]
    y_train = y.iloc[~holdout_mask]
    test_index = pd.Index(uid_vals[test_pos])
    x_test = x.iloc[test_pos].set_axis(test_index, axis=0)
    y_test = y.iloc[test_pos].set_axis(test_index, axis=0)

    # Size gate: SMOTE's k-NN-synthesized samples are unreliable on
    # <2,000-row training splits (the interpolated neighbors amplify
    # noise rather than smoothing class boundaries). Rejecting loudly
    # protects against the heart-disease/dermatology failure mode where
    # SMOTE on ~700 real rows produced 329/class and the downstream
    # models plateaued below baseline. Override only for a specific
    # reason documented in the caller's transition reasoning.
    if params.method == "smote" and len(x_train) < 2_000 and not params.override_size_gate:
        return ToolResult(
            message=(
                f"Error: SMOTE refused on small training data "
                f"({len(x_train):,} rows < 2,000). SMOTE's synthetic "
                f"neighbors amplify noise at this scale, real-world "
                f"runs have repeatedly plateaued when SMOTE was used "
                f"below this threshold. Use method='random_oversample' "
                f"(replicates whole rows, no interpolation) or rely on "
                f"model-level class_weight='balanced'. If you have a "
                f"specific reason to proceed with SMOTE anyway, set "
                f"override_size_gate=True and document the rationale."
            ),
        )

    from collections import Counter

    pre_counts = dict(Counter(y_train.tolist()))

    if params.method == "smote":
        from imblearn.over_sampling import SMOTE

        sampler = SMOTE(
            sampling_strategy=params.sampling_strategy,
            random_state=42,
        )
    elif params.method == "random_oversample":
        from imblearn.over_sampling import RandomOverSampler

        sampler = RandomOverSampler(
            sampling_strategy=params.sampling_strategy,
            random_state=42,
        )
    else:  # random_undersample
        from imblearn.under_sampling import RandomUnderSampler

        sampler = RandomUnderSampler(
            sampling_strategy=params.sampling_strategy,
            random_state=42,
        )

    progress(
        f"resampling training split ({len(x_train):,} rows) with {params.method}, "
        f"pre-counts={pre_counts}"
    )
    x_train_res, y_train_res = sampler.fit_resample(x_train, y_train)
    post_counts = dict(Counter(np.asarray(y_train_res).tolist()))

    # imblearn returns DataFrames for DataFrame input, which preserves column
    # names. The target is a numpy array; reassemble into a DataFrame with
    # the target column attached.
    if not isinstance(x_train_res, pd.DataFrame):
        x_train_res = pd.DataFrame(x_train_res, columns=feature_cols)
    train_df = x_train_res.copy()
    train_df[params.target_col] = np.asarray(y_train_res)
    test_df = x_test.copy()
    test_df[params.target_col] = y_test.to_numpy()

    from governor_ds_tools.tools._helpers import record_dataset_mutation

    await ledger.put("train_data", train_df)
    await ledger.put("test_data", test_df)
    # Record resample context so CV tools (grid_search / optuna_search)
    # can detect and refuse to re-split an already-resampled training
    # set, where synthetic neighbors leak across folds.
    await ledger.put(
        "_config_resampled",
        {
            "method": params.method,
            "target_col": params.target_col,
            "source_dataset": params.dataset,
            "pre_counts": pre_counts,
            "post_counts": post_counts,
            "train_rows_before": len(x_train),
            "train_rows_after": len(x_train_res),
        },
    )
    # training_only: SMOTE/random-oversample produces synthetic training
    # rows; it has no equivalent on inference-time rows, so a production
    # prediction pipeline skips this step.
    await record_dataset_mutation(
        ledger,
        "resample",
        params,
        reason=f"resample with method={params.method!r} changed the training split",
        training_only=True,
    )

    test_counts = dict(Counter(y_test.tolist()))
    test_minority = min(test_counts.values()) if test_counts else 0

    # Loud warning when the stratified test split is too small for the
    # minority class to support metric evaluation. The 2026-05-17 F1
    # pit-stop run inherited 20 total positives after add_lag_features
    # collapsed the dataset, and stratified 80/20 left 4 positives in
    # test, enough for sklearn to "compute" roc_auc but not enough for
    # the number to mean anything, and the audit log shows N/A returns
    # all the way through. 30 is a soft floor: below that, AUC variance
    # is dominated by sampling noise on the minority class.
    minority_warning = ""
    if test_minority < 30 and len(test_counts) > 1:
        minority_warning = (
            f"\n⚠️ WARNING: held-out test split has only {test_minority} "
            f"minority-class samples (counts={test_counts}). Below ~30, "
            f"target-metric evaluation is dominated by sampling noise and "
            f"roc_auc / per-class recall on test will be unreliable or "
            f"return N/A. Root cause is usually upstream: an earlier FE "
            f"step (e.g. add_lag_features without impute_nulls follow-up) "
            f"collapsed the dataset and skewed the class balance. Verify "
            f"the source dataset has a healthy minority count before "
            f"trusting any score downstream."
        )

    return ToolResult(
        message=(
            f"Resampled training split with {params.method}: "
            f"{pre_counts} -> {post_counts}. "
            f"Held-out test set kept pristine ({len(x_test):,} rows, "
            f"counts={test_counts}). "
            f"Stored 'train_data' and 'test_data', subsequent fit_* calls "
            f"will reuse this split (leakage-free).{minority_warning}"
        ),
    )


async def build_augmented_split(
    ledger: Ledger,
    params: BuildAugmentedSplitParams,
    *,
    progress_cb: Callable[[str], None] | None = None,
) -> ToolResult:
    """Terminal split for an external-augmented frame.

    See :class:`BuildAugmentedSplitParams`. Routes 'augment'-marked
    external rows into ``train_data`` and draws the evaluation
    ``test_data`` from competition ('train'-marked) rows only, so the
    held-out score stays on the deployment distribution. Any
    'test'-marked transductive rows are peeled off to the unlabelled
    output for scoring. Mirrors :func:`resample`'s leakage-free
    train_data/test_data contract so downstream ``fit_*`` reuses it.
    """
    from governor_ds_tools.tools._helpers import (
        _ROW_UID_COLUMN,
        _get_pinned_holdout_uids,
        _is_classification,
        _store_pinned_holdout_uids,
        ensure_row_uids,
        get_group_col,
        record_dataset_mutation,
        uid_indexed,
    )
    from governor_ds_tools.tools.cleaning import (
        _AUGMENT_SPLIT_VALUE,
        _SPLIT_MARKER_COLUMN,
    )

    progress = progress_cb or (lambda _msg: None)

    try:
        df: pd.DataFrame = await ledger.get(params.dataset)
    except KeyError:
        return ToolResult(
            message=f"Error: dataset {params.dataset!r} not found in the ledger.",
        )
    if params.target_col not in df.columns:
        return ToolResult(
            message=(
                f"Error: target column {params.target_col!r} not found. Columns: {list(df.columns)}"
            ),
        )
    if _SPLIT_MARKER_COLUMN not in df.columns:
        return ToolResult(
            message=(
                f"Error: {params.dataset!r} has no {_SPLIT_MARKER_COLUMN!r} "
                f"column. build_augmented_split consumes the frame produced by "
                f"augment_with_external, run that first. (For a non-augmented "
                f"classification rebalance use resample; to peel a transductive "
                f"holdout use split_off_unlabelled.)"
            ),
        )

    split_vals = df[_SPLIT_MARKER_COLUMN]
    if not (split_vals == _AUGMENT_SPLIT_VALUE).any():
        return ToolResult(
            message=(
                f"Error: {params.dataset!r} has a {_SPLIT_MARKER_COLUMN!r} column "
                f"but no '{_AUGMENT_SPLIT_VALUE}' rows, so there is nothing to "
                f"augment. Use split_off_unlabelled (transductive holdout) or "
                f"resample / a plain fit_* (fresh 80/20) instead."
            ),
        )
    unexpected = set(split_vals.dropna().unique()) - {
        "train",
        "test",
        _AUGMENT_SPLIT_VALUE,
    }
    if unexpected:
        return ToolResult(
            message=(
                f"Error: {_SPLIT_MARKER_COLUMN!r} contains unexpected values "
                f"{sorted(unexpected)} (expected 'train', 'test', "
                f"'{_AUGMENT_SPLIT_VALUE}'). Refusing to split, investigate the "
                f"upstream step that mutated this column."
            ),
        )

    # Stable row identity for holdout pinning and OOF alignment hashes
    # (ensure_row_uids clears every stale pin when it regenerates).
    df, uids_created = await ensure_row_uids(ledger, df)
    if uids_created:
        await ledger.put(params.dataset, df)
        split_vals = df[_SPLIT_MARKER_COLUMN]

    comp = df.loc[split_vals == "train"].drop(columns=[_SPLIT_MARKER_COLUMN])
    ext = df.loc[split_vals == _AUGMENT_SPLIT_VALUE].drop(
        columns=[_SPLIT_MARKER_COLUMN],
    )
    unlab = df.loc[split_vals == "test"].drop(columns=[_SPLIT_MARKER_COLUMN])

    target = params.target_col
    if comp[target].isna().any():
        return ToolResult(
            message=(
                f"Error: {int(comp[target].isna().sum()):,} competition "
                f"('train') rows have a NaN {target!r}. Augmentation needs "
                f"labelled competition rows for the holdout, check upstream FE."
            ),
        )
    if ext[target].isna().any():
        return ToolResult(
            message=(
                f"Error: {int(ext[target].isna().sum()):,} external ('augment') "
                f"rows have a NaN {target!r}. They carry no learning signal, "
                f"drop them before augmenting."
            ),
        )

    if not 0.0 < params.test_size < 1.0:
        return ToolResult(
            message=(f"Error: test_size must be in (0, 1); got {params.test_size}."),
        )

    cls = _is_classification(comp[target])
    group_col = await get_group_col(ledger)

    # Eval holdout is drawn from competition rows ONLY. A previously pinned
    # holdout (by row uid, scoped to this dataset ref) is reused verbatim
    # so FE re-sorts and repeated build_augmented_split calls across
    # iterations keep evaluating the same rows. Otherwise: group-disjoint
    # when a group column is configured (generalization to unseen groups);
    # else stratified on the target for a representative minority count.
    comp_uids = comp[_ROW_UID_COLUMN].to_numpy()
    pinned_uids = await _get_pinned_holdout_uids(ledger, params.dataset)
    redraw_note = ""
    if pinned_uids is not None and not bool(
        np.isin(pinned_uids, comp_uids).all(),
    ):
        pinned_uids = None
        redraw_note = (
            " WARNING: the pinned holdout could not be reused (some of its "
            "rows are no longer among the competition rows) so a FRESH "
            "holdout was drawn, scores from earlier iterations were "
            "computed on different rows and are NOT comparable."
        )
        progress(
            "pinned holdout uids no longer all present in the competition "
            "rows, drawing a fresh holdout"
        )

    if pinned_uids is not None:
        holdout_mask = comp[_ROW_UID_COLUMN].isin(pinned_uids)
        comp_train = comp.loc[~holdout_mask]
        comp_test = comp.loc[holdout_mask]
        split_label = "pinned (reused holdout row uids)"
    elif group_col and group_col in comp.columns:
        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=params.test_size,
            random_state=42,
        )
        train_idx, test_idx = next(
            splitter.split(comp, comp[target], groups=comp[group_col]),
        )
        comp_train = comp.iloc[train_idx]
        comp_test = comp.iloc[test_idx]
        if cls:
            train_classes = set(comp_train[target].unique())
            test_classes = set(comp_test[target].unique())
            missing = (test_classes - train_classes) or (train_classes - test_classes)
            if missing:
                return ToolResult(
                    message=(
                        f"Error: group-disjoint holdout produced a degenerate "
                        f"class distribution, classes {sorted(missing)} appear "
                        f"on only one side. GroupShuffleSplit can't stratify; "
                        f"with --group-col {group_col!r} the minority class is "
                        f"concentrated in too few competition groups. Drop "
                        f"--group-col or pick one with more even class spread."
                    ),
                )
        split_label = f"group-disjoint on {group_col!r}"
    else:
        comp_train, comp_test = train_test_split(
            comp,
            test_size=params.test_size,
            random_state=42,
            stratify=comp[target] if cls else None,
        )
        split_label = "stratified" if cls else "random"

    if pinned_uids is None:
        await _store_pinned_holdout_uids(
            ledger,
            params.dataset,
            comp_test[_ROW_UID_COLUMN].to_numpy(),
        )

    train_df = pd.concat([comp_train, ext], ignore_index=True)
    # Holdout in uid order with the uids as its index, deterministic
    # across iterations no matter how the source frame is currently
    # sorted, and what OOF persistence hashes for row alignment.
    test_df = uid_indexed(comp_test)

    progress(
        f"augmented split: {len(comp_train):,} competition train + "
        f"{len(ext):,} external -> {len(train_df):,} train rows; "
        f"{len(test_df):,} held-out competition rows"
    )

    await ledger.put("train_data", train_df)
    await ledger.put("test_data", test_df)
    unlab_note = ""
    if len(unlab):
        # Same contract for the unlabelled rows: uid order restores the
        # original test-file row order (uids are assigned in concat
        # order), keeping generate_submission's positional id mapping
        # valid; the uid index feeds pred_row_id_hash.
        await ledger.put(params.unlabelled_output, uid_indexed(unlab))
        unlab_note = (
            f" Peeled {len(unlab):,} unlabelled transductive rows to "
            f"{params.unlabelled_output!r} for scoring."
        )

    # A resample-style split and an augmented split are mutually exclusive
    # train_data/test_data producers; clear the resample marker so the
    # stack guard doesn't false-positive on this clean split.
    keys = await ledger.list_keys()
    if "_config_resampled" in keys:
        await ledger.put("_config_resampled", None)
    await ledger.put(
        "_config_augmented",
        {
            "target_col": target,
            "source_dataset": params.dataset,
            "competition_train_rows": len(comp_train),
            "external_rows": len(ext),
            "holdout_rows": len(test_df),
            "split": split_label,
        },
    )
    # training_only: the external rows are a training-time enrichment with
    # no inference-time equivalent.
    await record_dataset_mutation(
        ledger,
        "build_augmented_split",
        params,
        reason=(
            f"build_augmented_split routed {len(ext):,} external rows into "
            f"training and reserved a competition-only holdout"
        ),
        training_only=True,
    )

    rate_note = ""
    if cls:
        tr = float(pd.to_numeric(train_df[target], errors="coerce").mean())
        ho = float(pd.to_numeric(test_df[target], errors="coerce").mean())
        rate_note = f" Target rate, train {tr:.4f}, holdout {ho:.4f}."

    return ToolResult(
        message=(
            f"Built augmented split ({split_label}). train_data: "
            f"{len(train_df):,} rows ({len(comp_train):,} competition + "
            f"{len(ext):,} external). test_data: {len(test_df):,} held-out "
            f"competition rows (external rows excluded, holdout stays on the "
            f"deployment distribution). Subsequent fit_* calls reuse this split "
            f"(leakage-free).{redraw_note}{rate_note}{unlab_note}"
        ),
    )


async def restore_unresampled_split(
    ledger: Ledger,
    params: RestoreUnresampledSplitParams,
) -> ToolResult:
    """Drop any resample-produced train/test split so the next fit_* draws fresh.

    See :class:`RestoreUnresampledSplitParams`. Idempotent, no-op when
    no resample is live. Called by the engine on Modeling → Tuning
    success transitions so ``stack_models`` / ``blend_models`` /
    ``optuna_search`` can use clean stratified-CV folds. Without this,
    OOF predictions from those tools leak duplicated / synthetic
    minority rows across folds and inflate scores by 3-8 pp, which the
    meta-learner then overfits.

    Mechanics: clears ``_config_resampled`` (the marker that triggers
    the resample-guard refusal in ``reject_stack_if_resampled``) and
    overwrites ``train_data`` / ``test_data`` with ``None`` to force
    the next fit_* through the "no_prior" branch of
    ``load_or_split_train_test`` (a fresh 80/20 stratified split).
    """
    del params  # Unused; signature kept to match the MCP dispatch contract.
    try:
        config: dict[str, Any] | None = await ledger.get("_config_resampled")
    except KeyError:
        config = None
    # Treat any non-dict (None, accidentally-written sentinel) as
    # "nothing to restore." Defensive: only resample writes this key
    # and it always writes a dict, but a future bug or a stale
    # checkpoint could carry a degenerate value.
    if not isinstance(config, dict):
        return ToolResult(
            message=(
                "No resample state to restore, _config_resampled is "
                "absent or already cleared. No-op."
            ),
        )

    method = config.get("method", "resample")
    pre_rows = config.get("train_rows_after")

    await ledger.put("_config_resampled", None)
    # Overwrite the cached split with None so _read_preexisting_split
    # returns "no_prior" and the next fit_* generates a fresh stratified
    # 80/20 from the live `dataset`. We don't drop the keys (the ledger
    # has no delete operation), putting None is the established clear
    # pattern in this codebase (see the `_config_resampled` clear at
    # _helpers.py:1377).
    await ledger.put("train_data", None)
    await ledger.put("test_data", None)

    return ToolResult(
        message=(
            f"Restored unresampled state: cleared resample({method}) "
            f"output (train_data: ~{pre_rows} rows → cleared). The next "
            f"fit_* will draw a fresh non-oversampled stratified 80/20 "
            f"split. stack_models / blend_models / optuna_search can "
            f"now run without OOF leakage from duplicated/synthetic "
            f"minority rows. (Re-call resample explicitly if you need "
            f"class rebalancing for a specific subsequent fit_*; "
            f"otherwise rely on class_weight='balanced' / "
            f"scale_pos_weight on the base estimators.)"
        ),
    )
