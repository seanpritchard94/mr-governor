"""EDA tool implementations."""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING, Any

import pandas as pd

from governor_ds_tools.results import ToolResult
from governor_ds_tools.schemas import (
    DetectSentinelsParams,
    DiagnoseTrainTestSplitParams,
    GetStatsParams,
    ListDatasetsParams,
    PlotCorrParams,
)

if TYPE_CHECKING:
    from governor_ds_tools.ledger import Ledger


async def list_datasets(ledger: Ledger, params: ListDatasetsParams) -> ToolResult:
    """List all DataFrames in the ledger with shape and column info."""
    keys = await ledger.list_keys()
    parts: list[str] = []
    dataset_count = 0
    for key in sorted(keys):
        if key.startswith("_config"):
            continue
        try:
            obj = await ledger.get(key)
        except KeyError:
            continue
        if isinstance(obj, pd.DataFrame):
            dataset_count += 1
            dtypes_str = ", ".join(f"{c}({obj[c].dtype})" for c in obj.columns[:10])
            if len(obj.columns) > 10:
                dtypes_str += f", ... ({len(obj.columns) - 10} more)"
            parts.append(f"  {key}: {obj.shape[0]} rows x {obj.shape[1]} cols, [{dtypes_str}]")
    if not parts:
        return ToolResult(message="No datasets found in the ledger.")
    header = f"Found {dataset_count} dataset(s) in the ledger:\n"
    return ToolResult(message=header + "\n".join(parts))


async def get_stats(ledger: Ledger, params: GetStatsParams) -> ToolResult:
    """Compute summary statistics for a dataset in the ledger."""
    df: pd.DataFrame = await ledger.get(params.dataset)
    parts = [
        f"Shape: {df.shape[0]} rows x {df.shape[1]} columns",
        "",
        "Dtypes:",
        df.dtypes.to_string(),
        "",
        "Null counts:",
        df.isnull().sum().to_string(),
        "",
        "Describe:",
        df.describe(include="all").to_string(),
    ]

    # Show value counts for low-cardinality columns (likely targets/categoricals)
    low_card = [
        c
        for c in df.columns
        if (df[c].nunique() <= 20 and df[c].dtype.kind in ("O", "b"))
        or (df[c].dtype.name == "category")
        or (df[c].dtype.kind in ("i", "u") and df[c].nunique() <= 10)
    ]
    if low_card:
        parts.append("")
        parts.append("Class distributions:")
        n = len(df)
        for col in low_card:
            vc = df[col].value_counts()
            lines = [f"  {col}:"]
            for val, count in vc.items():
                pct = count / n * 100
                lines.append(f"    {val}: {count} ({pct:.1f}%)")
            parts.append("\n".join(lines))

    return ToolResult(message="\n".join(parts))


_DEFAULT_NUMERIC_SENTINELS: tuple[float, ...] = (-9.0, -9, -1, 0, 999, 9999, -99, 99.9)
_DEFAULT_STRING_SENTINELS: tuple[str, ...] = (
    "?",
    ".",
    "NA",
    "N/A",
    "missing",
    "none",
    "null",
    "-9",
)
_CATEGORICAL_CODE_MAX = 20


def _looks_like_category_code(
    series: pd.Series, cand: float, other_candidates: list[float]
) -> bool:
    """Return True if ``cand`` is a plausible category code for this column.

    Binary (0/1) and small ordinal (0,1,2,...) columns use 0 as a valid
    level, not a sentinel. We treat the column as a categorical code
    schema when its non-null values, excluding *other* sentinel
    candidates so out-of-range markers like -9 don't disqualify the
    schema, are all non-negative integers bounded by
    ``_CATEGORICAL_CODE_MAX``. A candidate that itself fits that
    schema (non-negative integer, within bound) is then a valid level,
    not a sentinel.
    """
    if not float(cand).is_integer() or cand < 0 or cand > _CATEGORICAL_CODE_MAX:
        return False
    clean = series.dropna()
    if other_candidates:
        clean = clean[~clean.isin(other_candidates)]
    if clean.empty:
        return False
    try:
        if not (clean % 1 == 0).all():
            return False
    except TypeError:
        return False
    return bool((clean >= 0).all() and clean.max() <= _CATEGORICAL_CODE_MAX)


async def detect_sentinels(ledger: Ledger, params: DetectSentinelsParams) -> ToolResult:
    """Scan columns for suspicious literal values that may be missing-value sentinels.

    Reports only, does not mutate. Use this when the README mentions
    missing-value markers (e.g. ``-9.0``, ``?``) or when a numeric column's
    minimum looks physiologically impossible (e.g. cholesterol=0). The
    result lists each column with each candidate whose frequency meets
    ``min_frequency``. Candidates that are plausible category codes for
    the column (e.g. ``0`` in a binary 0/1 or ordinal 0..K column) are
    filtered out, those are valid levels, not sentinels. The LLM
    decides which remaining candidates to coerce to NaN with
    cast_dtype / impute_nulls.
    """
    df: pd.DataFrame = await ledger.get(params.dataset)
    cols = params.columns or list(df.columns)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        return ToolResult(
            message=(
                f"Error: columns not found in {params.dataset!r}: {missing}. "
                f"Available: {list(df.columns)}"
            ),
        )

    import contextlib

    numeric_candidates: list[float] = []
    string_candidates: list[str] = []
    if params.candidates is None:
        numeric_candidates = list(_DEFAULT_NUMERIC_SENTINELS)
        string_candidates = list(_DEFAULT_STRING_SENTINELS)
    else:
        for cand in params.candidates:
            if isinstance(cand, (int, float)):
                numeric_candidates.append(float(cand))
                string_candidates.append(str(cand))
            else:
                string_candidates.append(str(cand))
                with contextlib.suppress(TypeError, ValueError):
                    numeric_candidates.append(float(cand))

    n_rows = len(df)
    lines: list[str] = [
        f"Sentinel scan of '{params.dataset}' ({n_rows} rows, "
        f"{len(cols)} column(s), min_frequency={params.min_frequency:.1%}):",
    ]
    hits = 0
    for col in cols:
        series = df[col]
        col_hits: list[tuple[str, int, float]] = []
        if pd.api.types.is_numeric_dtype(series):
            for cand in numeric_candidates:
                count = int((series == cand).sum())
                pct = count / n_rows if n_rows else 0.0
                if pct < params.min_frequency:
                    continue
                others = [c for c in numeric_candidates if c != cand]
                if _looks_like_category_code(series, cand, others):
                    continue
                col_hits.append((f"{cand}", count, pct))
        else:
            str_series = series.astype(str)
            for cand in string_candidates:
                count = int((str_series == cand).sum())
                pct = count / n_rows if n_rows else 0.0
                if pct >= params.min_frequency:
                    col_hits.append((cand, count, pct))
        if col_hits:
            hits += len(col_hits)
            lines.append(f"  {col}:")
            for value, count, pct in col_hits:
                lines.append(f"    {value!r}: {count} ({pct:.1%})")

    if hits == 0:
        lines.append("  No candidates met the frequency threshold.")
    else:
        lines.append(
            "\nSuggested next step: coerce confirmed sentinels to NaN "
            "(e.g. cast_dtype with errors='coerce' for string literals, "
            "or a targeted replace for numeric sentinels) and then "
            "impute_nulls."
        )
    return ToolResult(message="\n".join(lines))


async def plot_corr(ledger: Ledger, params: PlotCorrParams) -> ToolResult:
    """Compute correlation matrix and return a text summary of top correlations."""
    df: pd.DataFrame = await ledger.get(params.dataset)
    if params.columns is not None:
        df = df[[c for c in params.columns if c in df.columns]]
    # The reserved _row_uid identity column is excluded: it is ingest
    # order, so on time- or target-sorted CSVs it correlates strongly
    # with real columns and would steer FE toward a meaningless id.
    from governor_ds_tools.tools._helpers import _ROW_UID_COLUMN

    numeric = df.select_dtypes(include="number").drop(
        columns=[_ROW_UID_COLUMN],
        errors="ignore",
    )
    if numeric.shape[1] < 2:
        return ToolResult(message="Not enough numeric columns for correlation analysis.")

    corr = numeric.corr(method=params.method)
    await ledger.put(f"{params.dataset}_corr", corr)

    pairs: list[tuple[str, str, float]] = []
    cols = corr.columns.tolist()
    for i, col_a in enumerate(cols):
        for col_b in cols[i + 1 :]:
            pairs.append((col_a, col_b, float(corr.loc[col_a, col_b])))  # type: ignore[arg-type]  # a correlation cell is a float
    pairs.sort(key=lambda t: abs(t[2]), reverse=True)

    lines = [f"Correlation matrix ({params.method}), top pairs:"]
    for col_a, col_b, val in pairs[:15]:
        lines.append(f"  {col_a} <-> {col_b}: {val:+.4f}")
    return ToolResult(message="\n".join(lines))


# ---------------------------------------------------------------------------
# Train/test split structure diagnostic (motivated by the s6e5 plateau).
# ---------------------------------------------------------------------------

# Auto-detection thresholds for candidate group columns. A "groupable"
# column is low-or-medium cardinality and either categorical/string or
# small-integer (likely an entity ID, year, stint number, etc.). The
# upper-bound caps prevent us from proposing a high-cardinality ID
# column as a group key, those produce one row per group, useless
# for aggregates.
_GROUP_CARDINALITY_MAX = 2000
_GROUP_CARDINALITY_SAMPLE_FRAC = 0.5
_AUTO_KEY_MAX_DEPTH = 4
# Hard cap on the number of singleton candidates considered before
# building cumulative keys. Generous enough to admit "entity" columns
# with low-thousands cardinality (e.g. s6e5's `Driver` with 887 unique
# values) without dragging in genuinely high-cardinality IDs.
_AUTO_SINGLETON_CAP = 16
# Minimum median group size required when extending a cumulative key
# by an additional wide column. Below this, the added column is
# effectively a row-index relative to the existing key (e.g.
# `LapNumber` within `(Driver, Race, Year)`), its groups would each
# contain ~1 row, useless for aggregates and the cause of zero
# train↔test overlap at the cumulative level. Set to 3 because the
# canonical s6e5 key `(Driver, Race, Year, Stint)` has median 3 rows
# per stint and still produces stable aggregates (mean/max/min);
# stricter thresholds reject it. Row-index keys still fail (median 1).
_MIN_MEDIAN_GROUP_SIZE = 3
# A split is classified GROUPED only when EVERY candidate key has
# rows_share below this floor, i.e. nothing about the key structure
# survives the holdout boundary. Set low (5%) to absorb the occasional
# coincidental overlap on unrelated columns (e.g. a binary flag like
# `is_holiday` that appears in both frames). Above 5%, the structure
# is ambiguous and we report UNCLEAR so the agent inspects the table
# rather than acting on a misleading verdict.
_GROUPED_OVERLAP_FLOOR = 0.05


def _autodetect_candidate_columns(df: pd.DataFrame) -> list[str]:
    """Pick columns that look like group keys (entities, dates, codes)."""
    candidates: list[str] = []
    n = len(df)
    for col in df.columns:
        ser = df[col]
        nu = int(ser.nunique(dropna=True))
        if nu < 2 or nu > _GROUP_CARDINALITY_MAX:
            continue
        # Skip columns where unique ratio is too high (~ row-identifying).
        if n and nu / n > _GROUP_CARDINALITY_SAMPLE_FRAC:
            continue
        if ser.dtype.name == "category" or ser.dtype.kind in ("O", "b"):
            candidates.append(col)
            continue
        if ser.dtype.kind in ("i", "u"):
            candidates.append(col)
            continue
        # Floats are rarely group keys, but allow if cardinality is small
        # AND values look integer-like (year-as-float, etc.).
        if ser.dtype.kind == "f" and nu <= 50:
            non_null = ser.dropna()
            if not non_null.empty and (non_null % 1 == 0).all():
                candidates.append(col)
    return candidates


def _autodetect_singleton_keys(df: pd.DataFrame) -> list[list[str]]:
    """Return singleton candidate keys, ordered by cardinality ascending."""
    cols = _autodetect_candidate_columns(df)
    cols.sort(key=lambda c: int(df[c].nunique(dropna=True)))
    return [[c] for c in cols[:_AUTO_SINGLETON_CAP]]


# Singleton rows_share above this threshold marks a column as a "wide"
# group key, i.e. test values for that column are nearly all in train
# (Driver, Race, Year), not a row-within-unit index column (LapNumber,
# RowId). Cumulative keys are only built from wide columns; combining
# with a row-index column collapses every row to its own group and the
# cumulative key trivially has zero overlap.
_WIDE_KEY_OVERLAP_THRESHOLD = 0.95


# Cap on the number of wide singletons fed into the enumeration. With
# C(N, 2..4) candidate tuples, N=8 gives ~154 evaluations, bounded
# runtime even on 600k-row datasets (~5-8s on s6e5). Above 8 the
# combinatorial cost grows quickly; below 6 the cap excludes
# low-cardinality stratifiers like `Year` (4 unique on s6e5) that
# are useful in cumulative keys.
_AUTO_CUMULATIVE_WIDE_CAP = 8


def _build_cumulative_keys_from_wide(
    wide_cols: list[str],
    df: pd.DataFrame,
) -> list[list[str]]:
    """Enumerate 2..4-tuples of wide singletons that produce stable aggregates.

    Greedy extension by highest-cardinality wins on s6e5-style data
    only when entity columns (Driver, Race) are higher-cardinality than
    row-index columns (LapNumber), which isn't reliable in general.
    Instead we enumerate all combinations of the top wide singletons
    by cardinality up to ``_AUTO_CUMULATIVE_WIDE_CAP`` (default 8,
    giving ~154 cumulative candidates), and let the per-key median
    group-size guard at the call site filter out tuples that include
    a row-index column (those would have median group size 1).
    """
    if len(wide_cols) < 2:
        return []
    by_cardinality = sorted(
        wide_cols,
        key=lambda c: int(df[c].nunique(dropna=True)),
        reverse=True,
    )
    pool = by_cardinality[:_AUTO_CUMULATIVE_WIDE_CAP]
    keys: list[list[str]] = []
    for r in range(2, _AUTO_KEY_MAX_DEPTH + 1):
        for combo in itertools.combinations(pool, r):
            # Preserve cardinality-descending order within each combo so
            # the printed key (and any feature-name materialization
            # downstream) is deterministic. itertools.combinations
            # iterates in input order, so combo is already in that
            # order, no extra sort needed.
            keys.append(list(combo))
    return keys


def _train_median_group_size(df: pd.DataFrame, key: list[str]) -> float:
    """Median number of rows per group in ``df`` when grouped by ``key``."""
    grouped = df.groupby(key, dropna=False, observed=True).size()
    if grouped.empty:
        return 0.0
    return float(grouped.median())


def _group_overlap(
    train: pd.DataFrame,
    test: pd.DataFrame,
    key: list[str],
) -> tuple[int, int, int, float, float]:
    """Return (test_groups, shared_groups, train_groups, share, rows_share).

    Uses ``observed=True`` so unobserved levels of a categorical-dtype
    column don't appear as 0-size phantom groups that would inflate the
    shared-group count when train and test happen to share the same
    dtype but no actual data.
    """
    train_groups = train.groupby(key, dropna=False, observed=True).size()
    test_groups = test.groupby(key, dropna=False, observed=True).size()
    shared = train_groups.index.intersection(test_groups.index)
    n_test_groups = len(test_groups)
    n_train_groups = len(train_groups)
    n_shared = len(shared)
    share = n_shared / n_test_groups if n_test_groups else 0.0
    # Share of test ROWS (not groups) whose group also appears in train.
    if shared.empty or len(test) == 0:
        rows_share = 0.0
    else:
        rows_share = float(test_groups.loc[shared].sum()) / len(test)
    return n_test_groups, n_shared, n_train_groups, share, rows_share


def _classify_split(
    overlaps: list[dict[str, Any]],
    min_overlap_for_stratified: float,
) -> tuple[str, list[list[str]]]:
    """Pick a verdict + recommended group keys from the overlap table."""
    if not overlaps:
        return "UNCLEAR", []
    # STRATIFIED-RANDOM: at least one candidate key has rows_share >=
    # threshold. Recommend the finest such key (longest column list).
    stratified = [o for o in overlaps if o["rows_share"] >= min_overlap_for_stratified]
    if stratified:
        # Prefer the finest key, longest column list, then highest cardinality.
        stratified.sort(key=lambda o: (-len(o["key"]), -o["train_groups"]))
        recommended = [o["key"] for o in stratified[:3]]
        return "STRATIFIED-RANDOM", recommended
    # GROUPED: every candidate key has near-zero overlap.
    if all(o["rows_share"] < _GROUPED_OVERLAP_FLOOR for o in overlaps):
        # Recommend a coarser fallback, group by a column not in any
        # candidate (cleaned up later by FE). Empty list signals "no
        # safe finer key; stick with coarse natural aggregates".
        return "GROUPED", []
    return "UNCLEAR", []


async def diagnose_train_test_split(
    ledger: Ledger,
    params: DiagnoseTrainTestSplitParams,
) -> ToolResult:
    """Classify the train/test split structure and recommend group keys.

    Two regimes have opposite FE implications:

    * **STRATIFIED-RANDOM within a key** (s6e5: rows split row-by-row
      within (Driver, Race, Year)). Within-key aggregates over
      non-target columns are leakage-resistant: the same group
      statistics apply to both train and test rows of that unit. To
      make them available at scoring time the agent typically needs
      to compute them on a combined train+test DataFrame (target NaN
      on test rows), otherwise the new columns exist on train only.

    * **GROUPED by a key** (held-out races / customers / time-blocks).
      Within-key aggregates are NaN on test by construction. Stick
      with coarser keys outside the holdout boundary.

    Writes a structured artifact to ledger key
    ``{train}_{test}_split_diagnostic`` and returns a human-readable
    summary. The artifact's ``recommended_group_keys`` lists up to 3
    keys (longest first, then highest train_groups as tiebreaker).
    """
    try:
        train_df: pd.DataFrame = await ledger.get(params.train)
    except KeyError:
        return ToolResult(
            message=(
                f"Error: train dataset '{params.train}' not found in the ledger. "
                f"Provide a ledger key holding the labelled training data."
            ),
        )
    try:
        test_df: pd.DataFrame = await ledger.get(params.test)
    except KeyError:
        return ToolResult(
            message=(
                f"Error: test dataset '{params.test}' not found in the ledger. "
                "Check that test.csv exists in the dataset directory and is "
                "not listed in --ignore-files."
            ),
        )

    if not isinstance(train_df, pd.DataFrame) or not isinstance(test_df, pd.DataFrame):  # type: ignore[redundant-expr]  # ledger values are untyped at run time
        return ToolResult(  # type: ignore[unreachable]  # kept: the ledger may hold any object
            message=(
                f"Error: both '{params.train}' and '{params.test}' must be "
                "pandas DataFrames in the ledger."
            ),
        )

    if len(train_df) == 0 or len(test_df) == 0:
        return ToolResult(
            message=(
                f"Error: train and test must be non-empty "
                f"(train={len(train_df)} rows, test={len(test_df)} rows)."
            ),
        )

    # Restrict candidate keys to columns that actually exist in both frames.
    shared_cols = set(train_df.columns) & set(test_df.columns)

    def _filter_for_shared(
        candidates: list[list[str]],
    ) -> tuple[list[list[str]], list[tuple[list[str], list[str]]]]:
        kept: list[list[str]] = []
        skipped_local: list[tuple[list[str], list[str]]] = []
        for k in candidates:
            missing = [c for c in k if c not in shared_cols]
            if missing:
                skipped_local.append((k, missing))
            else:
                kept.append(k)
        return kept, skipped_local

    skipped: list[tuple[list[str], list[str]]] = []
    if params.candidate_group_keys:
        keys, skipped_explicit = _filter_for_shared(
            [list(k) for k in params.candidate_group_keys if k],
        )
        skipped.extend(skipped_explicit)
    else:
        # Two-pass auto-detect: evaluate singletons first, then build
        # cumulative keys only from "wide" singletons (overlap above the
        # WIDE threshold). This excludes row-index columns like
        # LapNumber whose values don't repeat across the split, those
        # would collapse any cumulative key to one-row groups.
        singleton_candidates, skipped_singleton = _filter_for_shared(
            _autodetect_singleton_keys(train_df),
        )
        skipped.extend(skipped_singleton)
        keys = list(singleton_candidates)

    if not keys:
        msg_lines = [
            f"diagnose_train_test_split('{params.train}' x '{params.test}'): "
            f"no candidate group keys found.",
            f"  train shape: {train_df.shape}, test shape: {test_df.shape}",
            "  Provide candidate_group_keys explicitly, or ensure both frames "
            "share at least one low-cardinality categorical/integer column.",
        ]
        if skipped:
            msg_lines.append("  Skipped (columns missing in one frame):")
            for k, missing in skipped:
                msg_lines.append(f"    {k}, missing {missing}")
        return ToolResult(message="\n".join(msg_lines))

    overlaps: list[dict[str, Any]] = []
    for key in keys:
        n_test_g, n_shared, n_train_g, share, rows_share = _group_overlap(
            train_df,
            test_df,
            key,
        )
        overlaps.append(
            {
                "key": key,
                "train_groups": n_train_g,
                "test_groups": n_test_g,
                "shared_groups": n_shared,
                "group_share": share,
                "rows_share": rows_share,
            }
        )

    # Auto-detect mode: now build cumulative keys from wide singletons
    # (singleton rows_share >= _WIDE_KEY_OVERLAP_THRESHOLD) and evaluate
    # those too. This is what surfaces (Driver, Race, Year, Stint) on
    # an s6e5-shaped split while avoiding (Driver, LapNumber)-style keys.
    if not params.candidate_group_keys:
        wide_cols = [
            o["key"][0]
            for o in overlaps
            if len(o["key"]) == 1 and o["rows_share"] >= _WIDE_KEY_OVERLAP_THRESHOLD
        ]
        cumulative_keys, skipped_cum = _filter_for_shared(
            _build_cumulative_keys_from_wide(wide_cols, train_df),
        )
        skipped.extend(skipped_cum)
        for cum_key in cumulative_keys:
            # Avoid duplicating singletons already evaluated.
            if any(o["key"] == cum_key for o in overlaps):
                continue
            # Reject cumulative keys whose median group size in train is
            # below _MIN_MEDIAN_GROUP_SIZE, these include a row-index
            # column (e.g. LapNumber) and aren't useful for aggregates.
            if _train_median_group_size(train_df, cum_key) < _MIN_MEDIAN_GROUP_SIZE:
                continue
            n_test_g, n_shared, n_train_g, share, rows_share = _group_overlap(
                train_df,
                test_df,
                cum_key,
            )
            overlaps.append(
                {
                    "key": cum_key,
                    "train_groups": n_train_g,
                    "test_groups": n_test_g,
                    "shared_groups": n_shared,
                    "group_share": share,
                    "rows_share": rows_share,
                }
            )

    verdict, recommended = _classify_split(overlaps, params.min_overlap_for_stratified)

    artifact = {
        "train": params.train,
        "test": params.test,
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "candidate_keys": [
            {
                "key": o["key"],
                "train_groups": int(o["train_groups"]),
                "test_groups": int(o["test_groups"]),
                "shared_groups": int(o["shared_groups"]),
                "group_share": float(o["group_share"]),
                "rows_share": float(o["rows_share"]),
            }
            for o in overlaps
        ],
        "verdict": verdict,
        "recommended_group_keys": recommended,
    }
    await ledger.put(f"{params.train}_{params.test}_split_diagnostic", artifact)

    # Build readable summary.
    lines = [
        f"Train/test split structure ({params.train} ↔ {params.test}):",
        f"  train rows: {len(train_df):,}",
        f"  test  rows: {len(test_df):,}",
        "",
        "  Per-key overlap (share of test rows whose group is in train):",
    ]
    for o in overlaps:
        key_str = "(" + ", ".join(o["key"]) + ")"
        lines.append(
            f"    {key_str:<60} "
            f"groups train={o['train_groups']:>6} test={o['test_groups']:>6} "
            f"shared={o['shared_groups']:>6} ({o['group_share'] * 100:5.1f}%) "
            f"→ rows_share={o['rows_share'] * 100:5.1f}%"
        )
    lines.append("")
    lines.append(f"  Verdict: {verdict}")
    if verdict == "STRATIFIED-RANDOM":
        lines.append(
            "    • Test rows have sibling rows in the same fine-grained "
            "unit. Within-unit aggregates over non-target columns are "
            "leakage-resistant, the same group statistics apply to "
            "both train and test rows of that unit."
        )
        lines.append("    • Recommended group keys for add_group_stats (finest first):")
        for k in recommended:
            lines.append(f"        group_cols={k}")
        lines.append(
            "    • To make these aggregates apply at predict time, the "
            "test rows need to be on the same DataFrame as train when "
            "add_group_stats is called (e.g. concatenate train + test "
            "in Cleaning, target NaN on test rows). Otherwise the new "
            "columns exist only on train and will be missing at scoring."
        )
    elif verdict == "GROUPED":
        lines.append(
            "    • Test groups don't appear in train. Within-key "
            "aggregates will be NaN on test by construction."
        )
        lines.append(
            "    • DO NOT drill below the holdout boundary; use "
            "coarser keys (compound-level, year-level, region-level) "
            "or attribute-based encodings instead."
        )
    else:
        lines.append(
            "    • Mixed signal, partial overlap on some keys, full "
            "overlap on none. Inspect the per-key table above and "
            "pick group keys whose rows_share is high enough for "
            "your aggregate to be defined on most test rows."
        )
    if skipped:
        lines.append("")
        lines.append("  Note: skipped candidate keys (columns missing in one frame):")
        for k, missing in skipped:
            lines.append(f"    {k}, missing {missing}")
    return ToolResult(message="\n".join(lines))
