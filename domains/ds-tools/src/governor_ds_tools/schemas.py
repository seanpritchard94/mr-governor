"""Pydantic parameter models for the data-science tools.

Ported from GOVERNOR's ``governor_server/tools/schemas.py``, with three changes:

- Every model derives from the kit's :class:`~governor_mcp_kit.schemas.ToolParams`,
  so an argument the model does not declare fails validation
  (``extra="forbid"``, CLAUDE.md), where GOVERNOR ignored it (decision
  record 0008).
- The fields GOVERNOR's sanitizer checked by name (``dataset``, ``model``
  and ``test_data``) are typed :data:`~governor_mcp_kit.sanitizer.LedgerRef`,
  so the kit checks that they name a ledger key. As in GOVERNOR, only an
  argument the caller passed is checked, not a default.
- The dict fields that also accept a JSON string use the kit's
  :data:`~governor_mcp_kit.schemas.JsonDict` and
  :data:`~governor_mcp_kit.schemas.JsonListDict`, which are GOVERNOR's
  ``OptionalParams`` and ``OptionalParamGrid``.

The finish tool's models (``SignalTransitionParams``, ``TransitionDirective``)
and ``RequestNewToolParams`` are not tool-server models: they belong to the
runtime and the core.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from governor_ds_tools.results import ObjectRef
from governor_mcp_kit.sanitizer import LedgerRef
from governor_mcp_kit.schemas import JsonDict, JsonListDict, ToolParams

OptionalParams = JsonDict
OptionalParamGrid = JsonListDict
OptionalDict = JsonDict

# ---------------------------------------------------------------------------
# EDA
# ---------------------------------------------------------------------------


class ListDatasetsParams(ToolParams):
    pass


class GetStatsParams(ToolParams):
    dataset: LedgerRef


class PlotCorrParams(ToolParams):
    dataset: LedgerRef
    method: Literal["pearson", "spearman", "kendall"] = "pearson"
    columns: list[str] | None = None


class DetectSentinelsParams(ToolParams):
    dataset: LedgerRef
    # When None, every column is scanned. Pass a list to restrict the scan.
    columns: list[str] | None = None
    # Candidate values to look for. Each is checked both as a numeric literal
    # (against numeric columns) and as its string form (against object/string
    # columns), so '?' and -9 are both reported even on pre-cast data.
    candidates: list[str | float | int] | None = None
    # Minimum share of rows a candidate must occupy in a column to surface.
    # 0.01 avoids noise from legitimate rare zeros while catching the
    # heart-disease chol=0 case (18.7%).
    min_frequency: float = 0.01


class DiagnoseTrainTestSplitParams(ToolParams):
    """Inspect train/test split structure to guide group-key choice for FE.

    The s6e5 pit-stop competition exposed a recurring pattern: the
    train/test split was stratified-random *within* a fine-grained key
    (Driver, Race, Year), not held-out *by* that key. Under the first
    regime, within-unit aggregates over non-target columns are
    leakage-resistant and the dominant FE move; under the second they
    are NaN on test by construction. The two regimes need opposite
    group-key strategies and the existing EDA tools don't distinguish
    them.

    This tool walks candidate group keys (auto-detected or caller-
    supplied) and reports, for each, what share of test rows have
    their group represented in train. From the singleton overlaps it
    builds cumulative multi-column keys and applies a median-group-
    size guard so row-index columns (e.g. ``LapNumber``) don't get
    folded into a cumulative key that collapses every row to its own
    group.
    """

    train: ObjectRef
    test: ObjectRef
    # Candidate group-key combinations to evaluate. Each entry is a
    # list of column names; the tool walks them in order (coarsest to
    # finest). When None, the tool auto-picks low/medium-cardinality
    # categorical-or-integer columns and tries singleton + cumulative
    # combinations.
    candidate_group_keys: list[list[str]] | None = None
    # Minimum share of test groups that must appear in train for the
    # split to be classified STRATIFIED-RANDOM at that key. Defaults
    # to 0.80, observed overlap on s6e5 at (Driver,Race,Year) was
    # 0.96; on a held-out-race split would be ~0.0.
    min_overlap_for_stratified: float = 0.80


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------


class RestoreUnresampledSplitParams(ToolParams):
    """Drop any resample-produced ``train_data`` / ``test_data`` so the next
    ``fit_*`` builds a fresh non-oversampled 80/20 stratified split.

    Idempotent: no-op when no resample is live (``_config_resampled`` not
    set, or already cleared). Used by the engine at Tuning-phase entry
    so ``stack_models`` / ``blend_models`` / ``optuna_search`` can run
    without the OOF leakage that synthetic / duplicated minority rows
    introduce. Not exposed to the specialist, engine-only.
    """


class ConcatTrainTestParams(ToolParams):
    """Concat a labelled training frame with an unlabelled holdout into one panel.

    Use this in Cleaning when ``diagnose_train_test_split`` returned a
    ``STRATIFIED-RANDOM`` verdict, i.e. the test rows are interleaved
    with train rows within the same fine-grained units. Operating on a
    unified frame is the only way to make encoders (label_encode,
    target_encode), aggregates (add_group_stats), and lag features
    (add_lag_features) produce consistent statistics across both
    halves. The s6e5 May-2026 run that prompted this tool exhibited
    every failure mode of the "spray operations on both frames
    separately" anti-pattern: label_encode produced incompatible
    integer mappings between train and test, percentile thresholds
    differed, lags missed interleaved siblings.

    Effect: the combined frame lands under ``output_name`` (default
    ``"dataset"``, overwriting the labelled frame). ``target_col`` is
    NaN on the holdout half. A ``_split`` marker column ('train' /
    'test') is appended so ``split_off_unlabelled`` can reverse the
    operation before Modeling. Integer targets are auto-upgraded to
    nullable ``Int64`` so NaN survives the dtype.

    Skip when the diagnostic returned ``GROUPED``, finer keys would
    produce all-NaN test features and concat doesn't help.
    """

    train: ObjectRef
    test: ObjectRef
    target_col: str
    output_name: ObjectRef = "dataset"


class ReConcatParams(ToolParams):
    """Re-unify a previously-split labelled + unlabelled pair for backtrack FE.

    After ``split_off_unlabelled`` has run and Modeling has fit
    something, the FE phase may be re-entered from a
    ``below_threshold`` backtrack to add more features. Any new
    column added to ``dataset`` alone would be missing on the
    ``unlabelled_test`` half at scoring time, the agent then has to
    duplicate every formula by hand. ``re_concat`` reverses
    ``split_off_unlabelled``: it concatenates ``labelled`` and
    ``unlabelled`` back into a single unified frame with the
    ``_split`` marker restored. Subsequent FE on the unified frame
    once again applies consistently to both halves; a final
    ``split_off_unlabelled`` before ``resample`` restores the
    labelled/holdout separation.

    ``target_col`` is set to NaN on the unlabelled rows (in case the
    caller has appended labels to them somehow; the column is the
    one that should carry NaN on the holdout half by convention).
    Integer-coded targets become nullable ``Int64`` so NaN survives.

    Use after a Modeling backtrack to FeatureEngineering when the
    EDA verdict was STRATIFIED-RANDOM and the agent wants to add
    more transductive features. No-op-equivalent on workflows that
    never called ``concat_train_test``.
    """

    labelled: ObjectRef = "dataset"
    unlabelled: ObjectRef = "unlabelled_test"
    target_col: str
    output_name: ObjectRef = "dataset"


class AugmentWithExternalParams(ToolParams):
    """Row-stack a same-schema *labelled* external dataset onto the primary frame.

    Use this, not ``merge_datasets``, when an auxiliary table shares
    the primary's observation schema *and* carries the target column,
    i.e. it is extra training examples drawn from a related source
    (the original real-world dataset a synthetic competition was
    derived from, a partner site's labelled data, a prior season).
    ``merge_datasets`` does a column join (more features); this does a
    row concat (more rows).

    Effect: external rows are appended to ``dataset`` and tagged
    ``_split = 'augment'`` (a labelled, *train-only* marker that
    composes with the 'train'/'test' values ``concat_train_test``
    writes). External rows then flow through every downstream FE step
    alongside the competition rows, so lag/rolling/group-stat features
    are computed identically. ``build_augmented_split`` is the terminal
    step: it routes the 'augment' rows into ``train_data`` and draws the
    evaluation holdout from competition rows only, so the held-out score
    stays on the deployment (competition) distribution, the augmented
    rows never leak into evaluation.

    Column harmonization is to the primary's schema: primary columns
    absent from the external frame are filled NaN (e.g. an ``id``
    column); external columns absent from the primary are dropped. The
    external frame MUST contain ``target_col`` with real (non-NaN)
    labels, augmentation only adds signal when the extra rows are
    labelled.

    Ordering: run after ``concat_train_test`` (if the EDA verdict was
    STRATIFIED-RANDOM) and before any FE, so all three row groups
    (train / test / augment) are engineered together. If no transductive
    concat is in play, just run it on the labelled ``dataset``.
    """

    dataset: LedgerRef = "dataset"
    external: ObjectRef
    target_col: str
    # Emit an ``is_external`` 0/1 feature column (0 on competition rows,
    # 1 on external rows). Lets a GBM learn domain-specific splits when
    # the external distribution differs (e.g. a different base pit rate)
    # rather than forcing the two domains through one shared response
    # surface. Kept as a real feature (the prediction set gets 0, the
    # competition value). Harmless to leave on; turn off for a pure,
    # indistinguishable row-pool augmentation.
    add_indicator: bool = True


class SplitOffUnlabelledParams(ToolParams):
    """Reverse a ``concat_train_test`` before Modeling.

    Partitions ``dataset`` back into:

    * ``dataset``, rows with ``_split == 'train'`` (labels intact)
    * ``output_name``, rows with ``_split == 'test'`` (target NaN,
      now carrying every engineered feature column)

    The ``_split`` column is dropped from both. Call this as the last
    step of FeatureEngineering, ``resample`` refuses to operate on a
    frame that still has ``_split`` present.
    """

    dataset: LedgerRef = "dataset"
    output_name: ObjectRef = "unlabelled_test"


class ImputeNullsParams(ToolParams):
    dataset: LedgerRef
    strategy: Literal["mean", "median", "mode", "drop_rows", "constant"]
    columns: list[str] | None = None
    # Values to coerce to NaN *before* imputation runs, per listed column.
    # Covers the heart-disease chol=0 case where a physiologically
    # impossible value is already numeric (cast_dtype won't touch it)
    # but should be treated as missing. Each entry is matched against
    # the raw column values, integers, floats, and strings all work.
    treat_values_as_null: list[str | float | int] | None = None
    # Required when ``strategy='constant'``: the literal to fill NaNs
    # with. Use this when NaN carries a known semantic meaning, e.g.
    # a categorical ``holiday_type`` that's NaN on non-holiday rows
    # should be filled with ``'No_Holiday'``, not the mode ``'Holiday'``
    # (which would mis-label every non-holiday row as a holiday in the
    # downstream one-hot encoding). Accepts strings, ints, floats, or
    # booleans to match the column dtype.
    fill_value: str | float | int | bool | None = None


class ImputeKnnParams(ToolParams):
    """Impute missing values using k-nearest-neighbors on the other columns.

    Preserves local structure when other strategies erase it, notably
    on high-missingness columns where ``mode`` collapses to the
    majority value and ``median``/``mean`` ignore correlations with
    other features. Uses sklearn's :class:`~sklearn.impute.KNNImputer`.
    """

    dataset: LedgerRef
    # Columns to impute. If None, every column with any NaN is imputed.
    columns: list[str] | None = None
    n_neighbors: int = 5
    weights: Literal["uniform", "distance"] = "uniform"
    # Same semantics as ImputeNullsParams: coerce these literals to NaN
    # *before* running the imputer. Useful when the column encodes
    # missingness as a sentinel (chol=0, -9, etc.) rather than NaN.
    treat_values_as_null: list[str | float | int] | None = None


class ReplaceValuesParams(ToolParams):
    """Replace literal values in a column (numeric or string).

    Two call shapes:

    1. Sentinel cleanup (most common): ``values=[...]`` lists the
       originals that should all go to the same target, ``to`` (or
       NaN by default). Use for a physiologically impossible ``0`` in
       cholesterol, a placeholder ``999`` that survived typing, etc.

    2. Multi-target remapping: ``mapping={"<=2L": 0, "2L-5L": 1, ...}``
       assigns each original a distinct replacement in one call. Use
       for ordinal-encoding string categories whose alphabetical order
       doesn't match their domain order (``label_encode`` would get
       them wrong). Mutually exclusive with ``values``/``to``, pick
       one shape per call.
    """

    dataset: LedgerRef
    column: str
    # Shape 1: list of originals to replace with a single ``to`` value.
    values: list[str | float | int] | None = None
    # Replacement target for shape 1. Default ``null`` (JSON) → ``NaN``.
    to: str | float | int | None = None
    # Shape 2: dict of original → replacement for multi-target remapping.
    mapping: dict[str, str | float | int] | None = None


class AddPercentileIndicatorParams(ToolParams):
    """Add a binary 0/1 flag column marking rows above/below a threshold.

    Two call shapes:

    1. Percentile mode (most common): ``quantile`` in (0, 1) names a
       percentile threshold computed from the column itself; the new
       indicator is ``1`` for rows on the chosen side of that
       percentile. Use to preserve an extreme-tail signal before
       ``winsorize_columns`` clips the same column, e.g. flag the
       top 1% of ``LapTime (s)`` as a safety-car indicator (``quantile
       =0.99, direction='above'``) before winsorizing.

    2. Hard-limit mode: ``threshold`` as an explicit value. Use when
       domain knowledge gives a concrete sanity bound, e.g. lap
       times above 200 seconds are red-flag laps.

    The new column is named ``output_name`` if provided, otherwise
    ``{column}_above_p{int(quantile*100)}`` (percentile mode) or
    ``{column}_above_{threshold}`` (hard-limit mode). The pair-with-
    winsorize pattern is the canonical safety-car / red-flag handling
    in time-series-like data, without the indicator, winsorize loses
    the extreme-event signal entirely.

    Filed as a ``request_new_tool`` by the LLM in the 2026-05-21-13-11
    F1 pit-stop run, citing the README's safety-car indicator hint.
    """

    dataset: LedgerRef
    column: str
    # Percentile mode.
    quantile: float | None = None
    # Hard-limit mode.
    threshold: float | None = None
    direction: Literal["above", "below"] = "above"
    output_name: str | None = None


class WinsorizeColumnsParams(ToolParams):
    """Clip numeric columns at percentile bounds or hard limits.

    Two call shapes:

    1. Percentile mode (most common): ``lower_quantile`` (bottom clip
       point, [0.0, 1.0)) and/or ``upper_quantile`` (top clip point,
       (0.0, 1.0]). The tool computes the matching quantile per column
       and clips values outside the band to the band edge. Use for
       capping extreme tails in a distribution-aware way, e.g.
       ``lower_quantile=0.01, upper_quantile=0.99`` to clip the worst
       1% of each side. ``lower_quantile`` must be strictly less than
       ``upper_quantile``.

    2. Hard-limit mode: ``clip_min`` and/or ``clip_max`` as explicit
       values. Use when domain knowledge gives a concrete sanity bound
      , e.g. a lap-time column should never exceed 200 seconds, so
       clip_max=200 zeroes out the safety-car / red-flag outliers
       without needing to compute a quantile.

    Modes are mutually exclusive: pass either the quantile pair or the
    hard-limit pair, not both. The 2026-05-17 F1 pit-stop run captured
    this as a tool_request, replace_values matches exact literals only,
    and log_transform reshapes the distribution but doesn't clip.
    """

    dataset: LedgerRef
    columns: list[str]
    # Percentile mode.
    lower_quantile: float | None = None
    upper_quantile: float | None = None
    # Hard-limit mode.
    clip_min: float | None = None
    clip_max: float | None = None


class DropColsParams(ToolParams):
    dataset: LedgerRef
    columns: list[str]


class BinarizeTargetParams(ToolParams):
    """Collapse a multi-class target into a binary 0/1 column.

    Use when the target has ≥3 classes and severe minority-class
    imbalance (min-class ≤ 5%) at small n_train (<2,000), the K-class
    framing may not be learnable at that scale. The original column is
    preserved as ``{column}_orig`` so the agent can revert.
    """

    dataset: LedgerRef
    column: str
    # gt_zero: values > 0 → 1, else 0 (covers ordinal-severity targets
    # like heart-disease `num` 0..4). custom: caller-supplied mapping
    # from original label → 0/1.
    rule: Literal["gt_zero", "custom"] = "gt_zero"
    mapping: OptionalDict = None


# ---------------------------------------------------------------------------
# Feature Engineering
# ---------------------------------------------------------------------------


class OneHotEncodeParams(ToolParams):
    dataset: LedgerRef
    columns: list[str]
    # Cardinality guard. One-hot-encoding a column with hundreds of
    # unique values (often a continuous column the LLM mistook for
    # categorical, e.g. a KNN-imputed float series) produces a dummy
    # explosion that dwarfs the real feature set and hurts every
    # downstream model. 20 covers typical clinical/nominal variables;
    # override deliberately when you need more.
    max_cardinality: int = 20
    override_cardinality_gate: bool = False


class CreateInteractionTermParams(ToolParams):
    dataset: LedgerRef
    col_a: str
    col_b: str
    operation: Literal["multiply", "add", "divide"] = "multiply"


class AddPolynomialFeaturesParams(ToolParams):
    """Generate polynomial and interaction terms in one call.

    Wraps sklearn's ``PolynomialFeatures(degree, interaction_only)``.
    Generates squared / cubed terms and cross-products. Requested 7+
    times across heart-disease and CLTV runs, the LLM repeatedly
    wanted a bulk equivalent to repeated ``create_interaction_term``
    + ``create_formula_column`` calls.

    Naming convention: ``{col_a}_x_{col_b}`` for cross terms,
    ``{col_a}^{degree}`` for self-terms. The leading-1 bias term is
    never emitted (useless for tree models; only matters for linear
    models that already have an intercept).

    Explosion guard: ``degree=3`` on 20+ columns produces hundreds of
    new features. The tool refuses combinations whose theoretical
    output exceeds ``max_new_features`` so the caller has to opt into
    an explosion deliberately rather than land it accidentally.
    """

    dataset: LedgerRef
    # Subset of NUMERIC columns to expand. Pass the top-importance
    # features identified by ``feature_importance`` rather than every
    # column, degree=2 on 50 columns is 1,225 new features.
    columns: list[str]
    # 2 = squared + pairwise products (typical). 3 = adds cubes + triple
    # products. Capped at 3 since beyond that the feature count is
    # almost certainly noise.
    degree: Literal[2, 3] = 2
    # interaction_only=True drops squared/cubed self-terms (a^2, a^3)
    # and keeps only the cross-products (a*b, a*b*c). Useful when the
    # caller already has self-curvature features and just wants
    # interactions; saves degree(C(n,2)) terms.
    interaction_only: bool = False
    # Hard cap on the number of new columns this call may add. Default
    # leaves room for ~30 features × degree-2 (435 cross + 30 squares
    # = 465 terms) but blocks accidentally running on too many columns.
    max_new_features: int = 500


class AddGroupStatsParams(ToolParams):
    """Add within-group aggregate columns (e.g. per-driver mean lap time).

    Computes ``df.groupby(group_cols)[value_col].agg(funcs)`` and merges
    the result back to the original frame as new columns. Captures
    "segment-level norms" that individual row features miss, the most
    common domain-aware feature pattern across the 2026-04 CLTV /
    bank-marketing / store-sales / F1 runs, where the LLM repeatedly
    asked for some variant of "give me group statistics."

    Naming convention for the new columns:
    ``{output_prefix}{value_col}__{group_cols_joined}_{agg}``, e.g.
    ``grp_LapTime_s__Driver_Year_mean``.

    Leakage discipline. Aggregates are computed across the **whole
    dataset frame** the tool sees, the same fit-on-everything pattern
    every other FE primitive uses (``target_encode`` without
    ``time_col``, ``one_hot_encode``, etc.). To keep that honest:

    - **Refuses when ``train_data`` / ``test_data`` already exist** in
      the ledger. If a downstream ``fit_*``/``resample`` has already
      committed the held-out split, group stats computed now would
      include test-row values in the per-group means and broadcast them
      back to test rows. Order: call this BEFORE any ``fit_*`` /
      ``resample``, alongside the other FE primitives.
    - ``value_cols`` must not include the workflow target column
      (``_config_target_col``), that's :func:`target_encode`, with
      proper OOF handling. Group-mean-of-target masquerading as a
      "harmless feature" is the cleanest target leak there is.
    - ``group_cols`` must not include the workflow's configured group
      column (``_config_group_col``). Computing per-(holdout-group)
      stats means every test row gets ``NaN`` (its group is absent from
      the training data), so the feature is useless at best.
    """

    dataset: LedgerRef
    # Categorical / binned columns to group by. Order doesn't matter for
    # the math, but is preserved in the output column name for
    # readability.
    group_cols: list[str]
    # Numeric columns to aggregate within each group. Each one produces
    # ``len(aggs)`` new columns.
    value_cols: list[str]
    # Aggregation functions. Names map directly to pandas' ``GroupBy.agg``
    # so the closed set keeps the LLM from inventing unknown reducers.
    # ``var`` complements ``std`` (lap-time variance within a stint);
    # ``nunique`` counts distinct values per group (e.g. how many tire
    # compounds a driver has used in a race, the mandatory-compound
    # signal that a "still on first compound late in the race" feature
    # builds on).
    aggs: list[Literal["mean", "std", "var", "median", "min", "max", "count", "sum", "nunique"]] = [
        "mean"
    ]
    # Prefix for output column names. Helps reviewers spot group-stat
    # features at a glance vs raw / interaction / lag features.
    output_prefix: str = "grp_"


class AddTrendFeaturesParams(ToolParams):
    """Add per-group linear-trend (slope) features merged back to the dataset.

    Where ``add_group_stats`` reduces a value column to order-agnostic
    scalars (mean/std/var/...), this fits an ordinary-least-squares line
    of ``value_col`` against ``order_col`` *within each group* and keeps
    the slope, the rate of change. The canonical s6e5 use is "how fast
    are this stint's lap times rising": ``group_cols=[Driver, Race,
    Year, Stint]``, ``value_cols=[LapTime (s)]``, ``order_col=LapNumber``.
    A steepening lap-time slope is a precursor to a pit, which a
    mean/variance aggregate cannot express. Surfaced by the top public
    write-up ("slope of lap times within the stint") as a lift no
    existing primitive could compute.

    The slope is fit across the whole group the tool sees and broadcast
    to every row of that group, identical leak-safety profile to
    ``add_group_stats`` (it relies on the same stratified-random split,
    so a group's train rows and test rows share the aggregate). The same
    guards apply: refuses the target in ``value_cols``, refuses when a
    train/test split is already committed (unless in transductive-FE
    mode), and refuses the workflow CV group column in ``group_cols``.

    Output naming:
    ``{output_prefix}{value_col}__{group_cols}_slope_vs_{order_col}``.
    Groups with fewer than two valid points, or zero variance in
    ``order_col``, yield NaN (no line is defined); call ``impute_nulls``
    on the new columns if a downstream fit needs them filled.
    """

    dataset: LedgerRef
    group_cols: list[str]
    value_cols: list[str]
    # The ordering axis the slope is measured against (the regression x,
    # e.g. LapNumber). Numeric or numeric-coercible, and must vary within
    # a group for the slope to be defined.
    order_col: str
    # Prefix for output column names, mirrors add_group_stats' ``grp_``.
    output_prefix: str = "trend_"


class CreateFormulaColumnParams(ToolParams):
    """Compute a new column from an arithmetic formula over existing columns + scalars.

    Where ``create_interaction_term`` only handles two-column binary
    operations, this tool evaluates a free-form arithmetic expression
    with multiple column references and scalar constants. The 2026-05-22
    F1 pit-stop run filed this as a ``request_new_tool`` after trying to
    build compound-normalized TyreLife via the README's domain hint:

      ``TyreLife / (20*Compound_SOFT + 30*Compound_MEDIUM
        + 42*Compound_HARD + 35*Compound_INTERMEDIATE + 15*Compound_WET)``

    Supported operators: ``+ - * / **`` and parentheses. Column names
    in the formula must exactly match dataset columns (including any
    spaces or special chars, wrap in backticks if needed, e.g.
    ``` `LapTime (s)` ``` ). The expression is evaluated via pandas'
    safe ``DataFrame.eval`` engine, no function calls, no attribute
    access, no imports, no comprehensions.

    Division-by-zero produces ``inf`` / ``NaN``; call ``impute_nulls``
    afterward if the new column has NaNs you need to fill (mirrors the
    workflow around ``create_interaction_term(operation='divide')``).
    """

    dataset: LedgerRef
    output_name: str
    # Free-form arithmetic expression. Column names referenced inside
    # are validated against the dataset before evaluation runs so a
    # typo surfaces as a clear "column X not found" error rather than
    # an opaque pandas KeyError.
    formula: str


class AddMissingIndicatorParams(ToolParams):
    """Create binary ``{col}_missing`` flags for selected columns.

    Call this *before* ``impute_nulls`` on any column where missingness
    is itself informative, most often high-missingness columns in
    survey / medical data (e.g. a test not ordered, a question skipped
    by a specific demographic). Imputation alone collapses the column
    onto a statistic of the observed values and erases the "never
    recorded" signal; the indicator preserves it.
    """

    dataset: LedgerRef
    columns: list[str]
    # When ``values_as_null`` is non-empty, those literals are treated
    # as missing *in addition to* pandas NaN when computing the
    # indicator. Lets the tool run against columns that still carry
    # sentinel markers (e.g. '?', -9, 0 for cholesterol) without
    # requiring a separate coercion pass first. Purely informational
    # , the listed values are NOT replaced in the source column, only
    # counted when producing the indicator.
    values_as_null: list[str | float | int] | None = None


class AddBinnedFeatureParams(ToolParams):
    """Discretize a numeric column into a categorical bucket column.

    Captures nonlinear threshold effects that tree models learn
    inefficiently from raw continuous values at small n_train, e.g.
    clinical age buckets ``<45 / 45-55 / 55-65 / 65+`` encode known
    risk boundaries directly. Emits a new ``{column}_binned`` column
    (int codes) alongside the original. Strategies:

    - ``quantile``: ``pd.qcut``, equal-frequency buckets. Good default
      when you don't know where the thresholds should be.
    - ``uniform``: ``pd.cut`` with equal-width buckets. Good when the
      column's range is physically meaningful (e.g. temperature).
    - ``custom``: ``pd.cut`` with caller-supplied ``bin_edges``. Use
      when domain knowledge names the right thresholds.
    """

    dataset: LedgerRef
    column: str
    strategy: Literal["quantile", "uniform", "custom"] = "quantile"
    # Number of bins for ``quantile`` / ``uniform``. Ignored for
    # ``custom`` (the edge count determines it).
    n_bins: int = 4
    # Required for ``strategy='custom'``. Interior cut points; the
    # tool auto-adds -inf and +inf sentinels so the full range is
    # covered. e.g. ``bin_edges=[45, 55, 65]`` on an age column
    # produces four buckets: ``<45``, ``45-55``, ``55-65``, ``65+``.
    bin_edges: list[float] | None = None
    # Override the emitted column name. Defaults to ``{column}_binned``.
    output_name: str | None = None


class ScaleFeaturesParams(ToolParams):
    dataset: LedgerRef
    columns: list[str]
    method: Literal["standard", "minmax"] = "standard"


class CastDtypeParams(ToolParams):
    dataset: LedgerRef
    column: str
    dtype: Literal["datetime", "int", "float", "str", "category"]
    # ``raise`` (default): standard astype, any unparseable value errors out.
    # ``coerce``: route through pd.to_numeric(errors='coerce') or
    # pd.to_datetime(errors='coerce') so unparseable values become NaN
    # instead of crashing. Essential for real-world data that carries
    # sentinel strings like '?', 'N/A', '-', 'unknown' where the cast
    # would otherwise burn tool calls in a retry loop. Only meaningful
    # for numeric/datetime targets; ignored for str/category casts.
    errors: Literal["raise", "coerce"] = "raise"


class ExtractDateFeaturesParams(ToolParams):
    dataset: LedgerRef
    date_col: str
    features: (
        list[
            Literal[
                "year",
                "month",
                "day",
                "day_of_week",
                "day_of_year",
                "week_of_year",
                "quarter",
                "is_weekend",
            ]
        ]
        | None
    ) = None
    drop_original: bool = False


class AddLagFeaturesParams(ToolParams):
    dataset: LedgerRef
    column: str
    lags: list[int] | None = None
    rolling_windows: list[int] | None = None
    time_col: str | None = None
    group_cols: list[str] | None = None


class LogTransformParams(ToolParams):
    dataset: LedgerRef
    columns: list[str]
    inverse: bool = False
    # How to handle values that break log1p (x < -1, i.e. the point
    # where 1 + x is zero or negative):
    # - ``raw``: direct np.log1p. Errors out when any listed column
    #   has min(x) <= -1, the old behavior would silently produce
    #   NaN/-inf and poison downstream features.
    # - ``clip_nonneg``: np.log1p(np.maximum(x, 0)). Values below 0
    #   collapse to log1p(0) = 0. Fast and simple; loses the sign
    #   information.
    # - ``signed``: np.sign(x) * np.log1p(np.abs(x)). Preserves sign,
    #   monotonic through 0, stable for negatives. The right choice
    #   for ST-depression-style columns (oldpeak min=-2.6) where the
    #   sign carries clinical meaning.
    mode: Literal["raw", "clip_nonneg", "signed"] = "raw"


class MergeDatasetsParams(ToolParams):
    left: ObjectRef
    right: ObjectRef
    on: list[str]
    how: Literal["left", "inner", "right", "outer"] = "left"
    result_name: ObjectRef | None = None
    # Guard against silent grain corruption from many-to-many joins.
    # The 2026-04-22 store-sales run merged holidays_events on ['date']
    # (which has multiple rows per date across locales) and inflated
    # the primary grain from 3,000,888 to 3,054,348 rows. With the old
    # signature the Specialist had no way to know, later fixes just
    # dropped the holiday columns and carried ~53K duplicate rows
    # through training and evaluation. Options:
    #   - "error" (default): refuse the merge if right.duplicated(on)
    #     has any dupes. Forces the caller to pick a strategy.
    #   - "first": drop duplicate right-side keys via
    #     right.drop_duplicates(on, keep="first") before joining.
    #   - "explode": legacy behavior, allow row inflation, log loudly.
    on_right_duplicates: Literal["error", "first", "explode"] = "error"
    # Optional: rename right-side columns before the merge runs. Lets
    # the caller disambiguate columns that would otherwise collide
    # into pandas-suffixed ``type_x``/``type_y`` pairs, e.g. merging
    # stores (``type``) and holidays_events (``type``) both into the
    # primary dataset. The rename is applied to the right frame before
    # any deduplication, so it doesn't change join semantics.
    rename_right: dict[str, str] | None = None


class AggregateDatasetParams(ToolParams):
    """Group-by + aggregate a dataset to a coarser grain.

    The canonical use case is collapsing an auxiliary lookup table
    with multiple rows per join key into one row per key before
    ``merge_datasets``, e.g. holidays_events has up to three rows on
    the same date (National + Regional + Local). Calling
    ``merge_datasets`` with ``on_right_duplicates='first'`` drops that
    signal; aggregating with ``max``/``any`` preserves it.
    """

    dataset: LedgerRef
    groupby: list[str]
    # Map each non-grouped column to an aggregation function. Any column
    # not listed is dropped from the output, callers pick which columns
    # to carry through explicitly. Aggregations supported map directly
    # to pandas groupby methods:
    #   - "max" / "min" / "mean" / "median" / "sum", numeric reducers
    #   - "first" / "last", pick a row's value deterministically
    #   - "count" / "nunique", cardinality
    #   - "any" / "all", boolean reducers (promotes truthy values)
    aggregations: dict[
        str,
        Literal[
            "max",
            "min",
            "mean",
            "median",
            "sum",
            "first",
            "last",
            "count",
            "nunique",
            "any",
            "all",
        ],
    ]
    # Where to store the aggregated frame. None → overwrite the source
    # dataset (common when aggregating an auxiliary table before merging).
    result_name: ObjectRef | None = None


# ---------------------------------------------------------------------------
# Modeling
# ---------------------------------------------------------------------------


class FitXgboostParams(ToolParams):
    dataset: LedgerRef
    target_col: str
    params: OptionalParams = None
    early_stopping_rounds: int | None = None
    # Multiclass focal loss, off by default. When True, overrides the
    # library's built-in objective with an (1-p_y)^gamma weighted custom
    # objective. Typically 1-2pp improvement in minority-class recall on
    # severely imbalanced problems where class_weight='balanced' alone
    # has plateaued. Only supported for classification.
    focal_loss: bool = False
    focal_gamma: float = 2.0
    # Per-class weights in sorted label order. None → auto-balanced from
    # class frequencies in the training split.
    focal_alpha: list[float] | None = None


class GridSearchParams(ToolParams):
    dataset: LedgerRef
    target_col: str
    model_type: Literal[
        "xgboost",
        "lightgbm",
        "catboost",
        "random_forest",
        "decision_tree",
        "histgb",
        "knn",
        "logistic_regression",
        "linear_regression",
    ] = "xgboost"
    # Optional: when omitted, the tool supplies a sensible default grid
    # tailored to the chosen ``model_type``. Supply your own only when
    # you want to narrow/widen the search, most callers should just set
    # ``model_type`` and let the tool handle the rest.
    param_grid: OptionalParamGrid = None


class OptunaSearchParams(ToolParams):
    dataset: LedgerRef
    target_col: str
    model_type: Literal["xgboost", "lightgbm", "catboost", "histgb"]
    n_trials: int = 50
    param_overrides: OptionalDict = None
    # Wall-clock budget for the entire study, in seconds. ``None``
    # falls back to the workflow default (30 minutes), tight enough
    # to prevent a single search from eating a multi-hour budget
    # block, loose enough that 20-30 trials of a GBM on a 300k-row
    # dataset land comfortably. At n_train >= 300k a single GBM trial
    # costs minutes, so size the search as
    # ``n_trials x per-trial cost <= timeout_seconds``, otherwise the
    # study is killed mid-flight and everything since the last
    # completed trial is wasted (every optuna_search in the 2026-06-11
    # s6e5 run timed out this way at the old 600s default). Raise it
    # explicitly when running against a small dataset (where each
    # trial is sub-second and you want all 200 trials), or lower it
    # when budget is tight. The 2026-05-26-14-37-01 F1 run burned
    # 7,266s (2 hours) on a single 60-trial optuna_search call that
    # never improved on the baseline, the cap bounds that loss.
    timeout_seconds: int | None = None


class ResampleParams(ToolParams):
    """Stratified 80/20 split + training-set resample.

    The train/test split is always stratified on the target, the
    non-stratified path is not exposed because every classification
    workflow we run wants the minority class represented in the
    held-out evaluation. The tool also emits a loud warning when the
    stratified test split has fewer than ~30 minority samples, which
    is the regime where target-metric evaluation (especially roc_auc /
    per-class recall) becomes dominated by sampling noise.
    """

    dataset: LedgerRef
    target_col: str
    method: Literal[
        "smote",
        "random_oversample",
        "random_undersample",
    ] = "smote"
    # ``"auto"`` balances all non-majority classes to the majority. A float in
    # (0, 1] for binary targets sets the minority:majority ratio. A dict maps
    # class label -> target count for fine-grained control.
    sampling_strategy: str | float | dict[int, int] = "auto"
    # SMOTE's synthetic neighbors degrade rapidly at small n_train, the
    # dermatology/heart-disease runs both plateaued when SMOTE was chosen
    # against <2,000 training rows. The gate refuses that combination
    # unless the caller sets override_size_gate=True with a documented
    # reason in the transition reasoning.
    override_size_gate: bool = False


class BuildAugmentedSplitParams(ToolParams):
    """Terminal split builder for an external-augmented frame.

    Consumes a ``dataset`` carrying the ``_split`` marker with an
    ``'augment'`` group (written by ``augment_with_external``) and
    produces a leakage-free split:

    * ``test_data``, the evaluation holdout, drawn from competition
      ('train'-marked) rows ONLY, so the held-out score reflects the
      deployment distribution and is comparable to prior runs / the
      leaderboard. Group-disjoint (``GroupShuffleSplit``) when
      ``--group-col`` is set, otherwise stratified on the target.
    * ``train_data``, the competition training portion PLUS every
      'augment' (external) row. The augmented rows enrich training and
      never touch the holdout.
    * the unlabelled output key (default ``unlabelled_test``), only
      when 'test'-marked transductive-holdout rows are present (i.e.
      ``concat_train_test`` ran upstream); these are the Kaggle rows to
      score for submission, with all engineered features applied.

    Subsequent ``fit_*`` calls detect the pre-built ``train_data`` /
    ``test_data`` and reuse them, preserving the boundary end-to-end.
    This is the augmentation analogue of ``resample`` and is the correct
    terminal step in place of ``split_off_unlabelled`` whenever
    ``augment_with_external`` was used.
    """

    dataset: LedgerRef = "dataset"
    target_col: str
    # Held-out fraction of the competition rows. The 'augment' rows are
    # not counted in this fraction, they always go to training.
    test_size: float = 0.2
    # Where the transductive (unlabelled) holdout lands when present.
    unlabelled_output: ObjectRef = "unlabelled_test"


class OptimizeThresholdParams(ToolParams):
    model: LedgerRef = "model"
    test_data: LedgerRef = "test_data"
    target_col: str
    # Optional override for the metric used during optimization. Defaults to
    # the configured target metric, falling back to ``balanced_accuracy``.
    # Closed set: only threshold-dependent classification metrics. roc_auc,
    # log_loss, and average_precision are *threshold-independent*, they
    # rank predicted probabilities directly, so optimizing a per-class
    # weight against them is mathematically a no-op. The 2026-05-23 F1 run
    # tried metric='roc_auc' (the workflow's configured target) and
    # burned a tool call on the Pydantic ValidationError before retrying
    # with balanced_accuracy. Keep the Literal tight so the schema-level
    # rejection stays informative.
    metric: Literal["balanced_accuracy", "f1_macro", "f1_weighted"] | None = None


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


class CrossValParams(ToolParams):
    dataset: LedgerRef
    model: LedgerRef
    target_col: str
    cv: int = 5


class CalcMetricsParams(ToolParams):
    model: LedgerRef
    # Defaults to the held-out split that fit_* tools store as ``test_data``.
    # Pass an explicit ref only when evaluating on a different dataset (e.g.
    # a separately-loaded validation set). Do NOT pass ``"dataset"``, that
    # is the full training+test data and yields training-leakage-inflated
    # scores.
    test_data: LedgerRef = "test_data"
    target_col: str
    # When set, compute the configured target metric per-value of this
    # column in addition to the overall figures. Catches the "one slice
    # is silently dominating the overall metric" failure mode: a year
    # with anomalous class balance, a region with different target
    # distribution, a device-type the model can't generalize to. The
    # model exploits the column as an implicit regime indicator,
    # scoring well overall while the anomalous slice collapses; the
    # historical single-row output gives no warning. (The s6e5 2023
    # pit-rate anomaly was the motivating instance: 1 % vs ~28 %
    # elsewhere, 25× divergence.)
    #
    # The breakdown table also raises a regime-divergence flag per
    # slice whose target distribution diverges from the rest of the
    # data, with a task-shape-aware rule:
    #   - Binary classification: positive-class rate ratio > 5×
    #   - Multiclass classification: max per-class rate ratio > 5×
    #   - Regression: Cohen's d (segment vs rest) > 2.0
    # Leave None to keep the historical single-row output.
    breakdown_by: str | None = None
    # Hard ceiling on the number of unique values in breakdown_by.
    # Above this, the per-segment table degrades to a wall of
    # near-singleton entries, almost always a sign the caller meant
    # to group by a coarser dimension. Raise this only when you have
    # a deliberately fine-grained segment list (e.g. 100 customer
    # cohorts) and the per-segment counts are meaningful.
    max_breakdown_cardinality: int = 50


class EvalReportParams(ToolParams):
    """One-call diagnostic dump for the Evaluation phase.

    Emits a structured ``eval_report`` ledger artifact plus a
    human-readable summary in the result message. Classification:
    confusion matrix, per-class precision/recall/F1/support, ROC and
    PR curve point arrays (binary uses positive-class probabilities;
    multiclass uses one-vs-rest per-class arrays), and a binned
    calibration curve (binary only, multiclass calibration is messy
    and rarely the bottleneck). Regression: residual stats (mean,
    std, skew, kurtosis), absolute-residual quartiles, and a
    quantile-quantile calibration table.

    Filed as a ``request_new_tool`` by the 2026-05-18-13-15-12 run:
    calc_metrics returns scalars only, feature_importance covers
    feature drivers, and neither gives the full health-check artifact
    needed before signaling Evaluation success.
    """

    model: LedgerRef
    test_data: LedgerRef = "test_data"
    target_col: str
    # ROC/PR curves emit thresholds + per-point fpr/tpr (or
    # precision/recall) arrays. The full sklearn output can be
    # thousands of points on large test sets; downsample to this many
    # uniformly-spaced points for the ledger artifact and message.
    max_curve_points: int = 200
    # Number of buckets for the binary calibration curve. 10 is the
    # sklearn default and matches the "reliability diagram" convention.
    calibration_n_bins: int = 10


class GenerateSubmissionParams(ToolParams):
    """Write a competition submission CSV from blended predictions.

    Maps a prediction array (default ``logit_stack_pred``) back to the
    original test-set row order and writes ``<id_col>, <prediction_col>``
    to ``output_path`` in the run's results directory.  The ``id_source``
    key must point to the raw test DataFrame still in the ledger (kept by
    ``concat_train_test``).
    """

    predictions: ObjectRef = "logit_stack_pred"
    id_source: ObjectRef = "test"
    id_col: str
    prediction_col: str
    # A plain CSV file name, written under _config_results_dir. GOVERNOR took
    # any path; a model-chosen path must not reach outside the run's files.
    output_path: str = Field(
        default="submission.csv", pattern=r"^[A-Za-z0-9_-][A-Za-z0-9._-]*\.csv$", max_length=128
    )


# ---------------------------------------------------------------------------
# Label encoding
# ---------------------------------------------------------------------------


class LabelEncodeParams(ToolParams):
    dataset: LedgerRef
    column: str


class TargetEncodeParams(ToolParams):
    dataset: LedgerRef
    columns: list[str]
    target_col: str
    # Cardinality guard. Target-encoding a column with hundreds of
    # unique values is a direct leakage path: each "category" ends up
    # with 1-3 rows, and the encoded mean becomes (effectively) the
    # target value for those rows. The heart-disease 21:52 run scored
    # balanced_accuracy=1.0 this way, a continuous KNN-imputed
    # column was target-encoded and then trivially predicted the
    # target. 20 unique values covers typical nominal categoricals;
    # override deliberately when you really do need to encode a
    # high-cardinality column (e.g. zip code), ideally paired with
    # smoothing and CV inside a sklearn Pipeline.
    max_cardinality: int = 20
    override_cardinality_gate: bool = False
    # Optional monotonic time column. When provided, the encoder fits
    # on the earliest 80% of rows by time_col and transforms the whole
    # dataset. Prevents the leakage mode where every row's encoding
    # (including future test rows) sees the target mean from rows that
    # occur later in time. The 2026-04-22 store-sales run fit the
    # encoder on the full 2.99M-row dataset before fit_xgboost_ts's
    # internal temporal split, the test RMSLE came out suspiciously
    # lower than the CV RMSLE, consistent with this leakage path.
    time_col: str | None = None


class FrequencyEncodeParams(ToolParams):
    """Replace each categorical value with its frequency (count / n_rows)
    in the dataset. Produces a numeric column ``{col}_freq`` per input
    column. Universal across top Kaggle solutions as a complement to
    target encoding, captures popularity signal without leaking the
    target."""

    dataset: LedgerRef
    columns: list[str]
    log1p: bool = False


# ---------------------------------------------------------------------------
# Modeling (additional)
# ---------------------------------------------------------------------------


class FitLightgbmParams(ToolParams):
    dataset: LedgerRef
    target_col: str
    params: OptionalParams = None
    early_stopping_rounds: int | None = None
    # See FitXgboostParams.focal_loss for the full protocol.
    focal_loss: bool = False
    focal_gamma: float = 2.0
    focal_alpha: list[float] | None = None


class FitCatboostParams(ToolParams):
    dataset: LedgerRef
    target_col: str
    params: OptionalParams = None
    early_stopping_rounds: int | None = None


class FitRandomForestParams(ToolParams):
    """Bagging-ensemble tree model. Preferred baseline for small (n < ~2000)
    tabular data where gradient boosting tends to overfit. Built on
    sklearn's RandomForestClassifier/Regressor."""

    dataset: LedgerRef
    target_col: str
    params: OptionalParams = None


class FitDecisionTreeParams(ToolParams):
    """Single-tree model. Useful as an interpretable baseline (you can
    read out the decision structure) and as a very-small-data fallback.
    Built on sklearn's DecisionTreeClassifier/Regressor."""

    dataset: LedgerRef
    target_col: str
    params: OptionalParams = None


class FitHistGBParams(ToolParams):
    """Sklearn's HistGradientBoosting, a fast GBDT with different
    regularization from XGBoost/LightGBM/CatBoost, so predictions are
    partially decorrelated (typical rho ~0.94-0.96 against the other
    GBDTs). Zero extra dependencies beyond sklearn. Supports both
    classification and regression."""

    dataset: LedgerRef
    target_col: str
    params: OptionalParams = None
    early_stopping_rounds: int | None = None


class FitKNNParams(ToolParams):
    """K-nearest-neighbors on StandardScaler-ed features. Weakest
    standalone model (typical rho ~0.85 against GBDTs) but maximal
    diversity, the prediction errors are structurally different from
    any tree or linear model. Supports both classification and
    regression. The StandardScaler is applied inside a Pipeline so
    CV folds get leak-free scaling.

    Use ``model_key`` to fit multiple KNN variants within one iteration
    (e.g. different k values).  Each variant gets its own ledger slot
    and OOF array, so ``logit_stack`` / ``hill_climb_ensemble`` see all
    of them.  Example: ``fit_knn(n_neighbors=3, model_key='model_knn_k3')``
    alongside ``fit_knn(n_neighbors=30, model_key='model_knn_k30')``."""

    dataset: LedgerRef
    target_col: str
    n_neighbors: int = 5
    model_key: str = "model_knn"
    params: OptionalParams = None


class FitLogisticRegressionParams(ToolParams):
    """Regularized linear model. Needs scaled features, so the tool
    wraps the classifier in a StandardScaler pipeline automatically.
    Strong baseline for small data with mostly numeric/ordinal features,
    and a useful ensemble member (different inductive bias from trees).
    Built on sklearn's LogisticRegression."""

    dataset: LedgerRef
    target_col: str
    params: OptionalParams = None


class FitRealMLPParams(ToolParams):
    """PyTabKit's RealMLP, the strong non-tree base for ensemble diversity.

    Built on ``pytabkit.RealMLP_TD_Classifier`` (Holzmüller, Grinsztajn,
    Steinwart, *Better by Default*, NeurIPS 2024). The "TD" variant
    ships meta-tuned hyperparameters that are competitive with tuned
    GBMs on standard tabular benchmarks, no per-dataset HPO step
    required.

    Use this when a GBM-only ensemble (LightGBM + XGBoost + CatBoost)
    has plateaued and pairwise correlations between bases sit above
    ~0.96. RealMLP's neural-net inductive bias gives errors that are
    actually decorrelated from boosted trees; rho vs LGBM/CatBoost
    typically falls in the 0.85-0.95 range, which is the regime where
    blending or stacking lifts the ensemble above the single best.

    Defaults: ``n_cv=1`` (a single fit, paralleling how fit_lightgbm /
    fit_catboost operate), ``random_state=42``. The model normalizes
    its own inputs internally, so the tool does NOT wrap it in a
    StandardScaler pipeline. Categorical-dtype inputs are coerced to
    integer codes upstream (same path as fit_mlp).
    """

    dataset: LedgerRef
    target_col: str
    # Number of internal CV folds RealMLP uses to ensemble its own
    # predictions. 1 means a single fit (cheapest, parallels
    # fit_lightgbm's behaviour). 5 is the paper's "best quality" mode
    # , slower (~5× compute) but smoother out-of-fold predictions for
    # stacking.
    n_cv: int = 1
    # Optional override of the tuned defaults. Most callers should
    # leave this None, the whole point of RealMLP-TD is "don't tune."
    # If you do override, pass kwargs that
    # ``RealMLP_TD_Classifier.__init__`` accepts (e.g. ``n_epochs``,
    # ``hidden_sizes``, ``device='cuda'``).
    params: OptionalParams = None


class FitTabMParams(ToolParams):
    """PyTabKit's TabM, the second strong neural base for ensemble diversity.

    Built on ``pytabkit.TabM_D_Classifier`` (Gorishniy et al., *TabM:
    Advancing Tabular Deep Learning with Parameter-Efficient
    Ensembling*, ICLR 2025). TabM trains one MLP body with k
    parameter-efficient sub-models whose predictions are averaged:
    an internal ensemble at roughly single-model cost.

    Use it ALONGSIDE fit_realmlp, not instead of it: the two
    architectures decorrelate from each other as well as from GBDTs,
    so a stack holding both neural bases beats a stack with either
    alone. Classification-only, same child-process job and
    categorical handling as fit_realmlp.

    Defaults follow the s6e5 5th-place notebook's config:
    ``arch_type='tabm-mini'``, ``tabm_k=32``, ``n_blocks=3``,
    ``n_epochs=40``, ``patience=4``, ``batch_size=512``, ``n_cv=1``,
    ``random_state=42``. Override individual keys via ``params``.
    """

    dataset: LedgerRef
    target_col: str
    # Number of internal CV folds (fold-bagging), as in fit_realmlp.
    # 1 = single fit (cheapest); 5 averages five fold-models (~5×
    # compute) for smoother OOF predictions.
    n_cv: int = 1
    # Optional overrides merged over the tuned defaults above; pass
    # kwargs that ``TabM_D_Classifier.__init__`` accepts (e.g.
    # ``n_epochs``, ``tabm_k``, ``device='cuda'``).
    params: OptionalParams = None


class FitMLPParams(ToolParams):
    """Multi-layer perceptron classifier, the primary non-tree base
    for stack diversity.

    Built on sklearn's ``MLPClassifier`` inside a ``StandardScaler``
    pipeline. Neural-net inductive bias (smooth function approximation,
    no axis-aligned splits) is genuinely different from GBMs, so even
    a modest MLP at AUC 0.88-0.90 typically lifts a GBM-only stack by
    0.002-0.005, much more than another tuned GBM whose predictions
    correlate rho~0.97 with existing bases.

    Defaults are tuned for the stacking-diversity purpose, not for
    standalone single-model performance: two hidden layers (128, 64),
    early_stopping on a 10% validation split, max_iter=200. Override
    via ``params`` when the agent has reason to push deeper.

    Use ``model_key`` to fit multiple MLP architectures within one
    iteration (e.g. ``model_key='model_mlp_wide'`` with wider hidden
    layers alongside the default).

    StandardScaler runs inside the Pipeline so each CV fold's scaler
    is fit on that fold's training data only, no leakage of val-row
    statistics. Categorical-dtype inputs are encoded to integer codes
    upstream (same path as ``fit_logistic_regression``)."""

    dataset: LedgerRef
    target_col: str
    model_key: str = "model_mlp"
    params: OptionalParams = None


class FitLinearRegressionParams(ToolParams):
    """Linear regression with optional L1/L2/ElasticNet regularization.

     Regression-only. Needs scaled features, so the tool wraps the
     estimator in a StandardScaler pipeline. The linear inductive bias is
     uncorrelated with trees, which makes this tool's primary value as a
     stack_models ensemble member when gradient boosters have saturated
    , see the 2026-04-20 CLTV run where three GBM families clustered
     within 0.001 RMSE and stacking them gave ~zero lift because their
     error profiles were nearly identical."""

    dataset: LedgerRef
    target_col: str
    # 'none' → plain OLS; 'ridge' → L2; 'lasso' → L1; 'elasticnet' → both.
    # Default is ridge because it's the most forgiving on correlated
    # features and rarely blows up; plain OLS is the right pick only
    # when you know the design matrix is well-conditioned.
    regularization: Literal["none", "ridge", "lasso", "elasticnet"] = "ridge"
    # Regularization strength. Ignored when regularization='none'.
    alpha: float = 1.0
    # ElasticNet mixing: 0 = pure L2, 1 = pure L1. Ignored for other
    # regularization values.
    l1_ratio: float = 0.5
    params: OptionalParams = None


class BlendModelsParams(ToolParams):
    models: list[ObjectRef]
    dataset: LedgerRef
    target_col: str
    mode: Literal["average", "rank_average"] = "average"


class RankAverageEnsemblesParams(ToolParams):
    """Rank-average the holdout outputs of two or more fitted ensembles.

    Reads the ``{name}_oof`` ledger entries persisted by ``logit_stack``
    and ``hill_climb_ensemble``, averages the per-row ranks of their
    outputs, and scores the result. Both ensembles combine the same base
    OOFs by different mechanisms (learned linear weights vs greedy
    selection), so rank-averaging their residual disagreement is a
    cheap final polish. Pairs the matching ``{name}_pred`` arrays into
    ``rank_average_pred`` for submission.

    The result is an average of RANKS, not calibrated probabilities:
    meaningful only under ranking metrics (roc_auc, average_precision).
    """

    target_col: str
    # Ensemble base names; ``{name}_oof`` / ``{name}_pred`` ledger keys
    # are derived from them. None → both standard ensembles.
    ensembles: list[str] | None = None


class StackModelsParams(ToolParams):
    models: list[ObjectRef]
    dataset: LedgerRef
    target_col: str
    cv: int = 5


class HillClimbEnsembleParams(ToolParams):
    """Greedy hill-climbing ensemble: iteratively add the model whose
    inclusion maximally improves the target metric on the held-out test
    set. Models can be re-selected (appear multiple times in the blend).
    Stops when improvement drops below ``min_improvement``."""

    models: list[ObjectRef]
    dataset: LedgerRef
    target_col: str
    min_improvement: float = 0.0001
    max_models: int = 20


class LogitStackParams(ToolParams):
    """Cross-model logit stacking: build a meta-learner over OOF predictions
    from all models fit during this run (and optionally prior runs). Uses
    logit-transformed probabilities (classification) or raw predictions
    (regression) as meta-features.

    Set ``load_prior_oofs=true`` to scan ``results/`` for OOF arrays
    from prior runs on the same dataset and include them as additional
    base-model columns in the meta-learner."""

    dataset: LedgerRef
    target_col: str
    models: list[str] | None = None
    C: float = 1.0
    load_prior_oofs: bool = False


class DiversityReportParams(ToolParams):
    """Pairwise Spearman correlation between all OOF predictions, plus
    leave-one-out marginal contribution estimates."""

    models: list[str] | None = None


class ArchiveIterationBestModelParams(ToolParams):
    """Snapshot the current ``best_model`` into a versioned archive slot.

    Called by the engine at every Modeling-phase exit (not by the
    specialist), so the Tuning phase can later blend the best model from
    each FE→Modeling iteration via ``blend_iteration_models``. Each
    iteration's best model was fit on a different feature set, which is
    the decorrelation axis the within-iteration ``stack_models`` can't
    reach. See ``designs/cross-iteration-blending.md``.
    """

    # Versioned ledger key, e.g. "_iteration_best_model_3". The matching
    # ``{slot}_config`` key holds the model's frozen ``_best_config``.
    slot: str


class BlendIterationModelsParams(ToolParams):
    """Blend the archived best model from each prior FE→Modeling iteration.

    Pulls bases from the ``_iteration_best_model_*`` archive (written by
    the engine on each Modeling exit), predicts each on the common
    holdout, and meta-learns over their predictions. Because every
    iteration's model saw a different feature set, the bases decorrelate
    from feature variance, a diversity axis within-iteration stacking
    can't exploit. See ``designs/cross-iteration-blending.md``.
    """

    # Labelled split used to fit + score the meta-learner. The archived
    # bases each subset it down to their own trained feature columns.
    dataset: LedgerRef = "dataset"
    # Common holdout the meta-learner is cross-validated on.
    test_data: LedgerRef = "test_data"
    target_col: str
    # 'logistic' → LogisticRegressionCV (RidgeCV for regression);
    # 'rank_average' → equal-weight average of per-base predictions;
    # 'isotonic' → isotonic calibration of the mean base score.
    meta_learner: Literal["logistic", "rank_average", "isotonic"] = "logistic"
    # Refuse below this many usable archived iterations, no blend
    # possible with fewer.
    min_iterations: int = 2


class FitSeedEnsembleParams(ToolParams):
    """Train N copies of the same model architecture with different
    random seeds and average their predictions.

    Seed-blending is the cheapest reliable polish move on a single
    strong baseline: each GBM with a different ``random_state`` lands
    in a slightly different region of model space (different tree
    splits, different feature/row sub-samples), and averaging their
    predict_proba outputs reduces variance without adding architectural
    diversity. Typical gain is ~0.002-0.004 on rank-based metrics like
    roc_auc, compounding cleanly with stack_models when used as a
    stronger base than a single fit.

    Cost scales linearly with ``n_seeds``, 5-7 is the usual
    sweet-spot. Use AFTER hyperparameter search (so the shared
    ``params`` are already tuned), not before. The resulting bundle
    is stored under ``model`` and ``model_seed_ensemble``; downstream
    tools (calc_metrics, eval_report, stack_models) handle it
    transparently via the same dispatch that handles stacking bundles.
    """

    dataset: LedgerRef
    target_col: str
    model_type: Literal[
        "xgboost",
        "lightgbm",
        "catboost",
        "random_forest",
        "histgb",
    ]
    # 2-20 inclusive. Below 2 isn't an ensemble; above 20 is almost
    # always wasted budget, seed variance saturates after ~10.
    n_seeds: int = 5
    # Shared hyperparameters across every seed-fit. ``random_state``
    # (or ``random_seed`` for CatBoost) is overridden per seed and
    # any value passed here is ignored.
    params: OptionalDict = None
    # Optional early-stopping rounds, applied to each seed fit
    # independently against the same held-out test split.
    early_stopping_rounds: int | None = None


class TrainFinalModelParams(ToolParams):
    dataset: LedgerRef
    target_col: str
    model: LedgerRef


# ---------------------------------------------------------------------------
# Evaluation (additional)
# ---------------------------------------------------------------------------


class FeatureImportanceParams(ToolParams):
    model: LedgerRef
    top_n: int = 20


class DropLowImportanceFeaturesParams(ToolParams):
    dataset: LedgerRef
    model: LedgerRef
    # Exactly one of ``threshold`` or ``keep_top`` should be provided. If both
    # are given, ``keep_top`` wins. If neither, defaults to threshold=0.001.
    threshold: float | None = None
    keep_top: int | None = None
    # Columns that must be retained regardless of importance (e.g. the target
    # column, IDs, categorical one-hot roots the agent wants to keep grouped).
    protect: list[str] = []


# ---------------------------------------------------------------------------
# Forecasting
# ---------------------------------------------------------------------------


class FitProphetParams(ToolParams):
    dataset: LedgerRef
    target_col: str
    time_col: str
    params: OptionalParams = None


class FitArimaParams(ToolParams):
    dataset: LedgerRef
    target_col: str
    time_col: str
    order: tuple[int, int, int] | None = None
    seasonal_order: tuple[int, int, int, int] | None = None


class FitXgboostTsParams(ToolParams):
    dataset: LedgerRef
    target_col: str
    time_col: str
    lags: list[int] | None = None
    rolling_windows: list[int] | None = None
    params: OptionalParams = None


class CrossValTsParams(ToolParams):
    dataset: LedgerRef
    model: LedgerRef
    target_col: str
    time_col: str
    n_splits: int = 5


class CalcForecastMetricsParams(ToolParams):
    model: LedgerRef
    test_data: LedgerRef
    target_col: str
    time_col: str | None = None
