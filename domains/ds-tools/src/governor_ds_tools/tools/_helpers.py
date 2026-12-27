"""Shared helper functions used across data-science tool modules."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import LabelEncoder

if TYPE_CHECKING:
    import numpy as np

    from governor_ds_tools.ledger import Ledger

logger = logging.getLogger(__name__)


async def _get_target_metric(ledger: Ledger) -> str | None:
    """Read the configured target metric from the ledger, or None."""
    try:
        return await ledger.get("_config_target_metric")  # type: ignore[no-any-return]  # ledger values and dumps are untyped
    except KeyError:
        return None


async def get_group_col(ledger: Ledger) -> str | None:
    """Return the configured CV/holdout group column, or None when unset.

    When set, every train/test split is drawn with ``GroupShuffleSplit``
    (no rows from the same group on both sides) and every CV fold uses
    ``GroupKFold`` (or its stratified counterpart for classification).
    See ``--group-col`` CLI flag and the ``_config_group_col`` ledger key.
    """
    try:
        value = await ledger.get("_config_group_col")
    except KeyError:
        return None
    if isinstance(value, str) and value:
        return value
    return None


def build_cv_strategy(
    *,
    n_splits: int,
    is_classification: bool,
    groups: Any | None,
    random_state: int = 42,
) -> tuple[Any, Any | None, str]:
    """Build the CV iterator + groups argument for ``cross_val_score``-style use.

    Returns ``(splitter, groups_array, label)``. The label is a short
    descriptive name (e.g. ``"StratifiedGroupKFold(n_splits=5)"``) for
    audit-log messages. When ``groups`` is None, the splitter falls
    back to ``StratifiedKFold`` (classification) or ``KFold``
    (regression), same default the code used before group support
    was introduced, so non-group runs are unchanged.

    Picked here rather than at the call site so the four CV-using
    tools (``cross_val``, ``grid_search``, ``optuna_search``,
    ``stack_models``) stay in sync.
    """
    from sklearn.model_selection import (
        GroupKFold,
        KFold,
        StratifiedGroupKFold,
        StratifiedKFold,
    )

    if groups is not None:
        if is_classification:
            splitter = StratifiedGroupKFold(n_splits=n_splits)
            label = f"StratifiedGroupKFold(n_splits={n_splits})"
        else:
            splitter = GroupKFold(n_splits=n_splits)
            label = f"GroupKFold(n_splits={n_splits})"
        return splitter, groups, label

    if is_classification:
        splitter = StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=random_state,
        )
        label = f"StratifiedKFold(n_splits={n_splits})"
    else:
        splitter = KFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=random_state,
        )
        label = f"KFold(n_splits={n_splits})"
    return splitter, None, label


_DEPRECATED_XGB_PARAMS = {"use_label_encoder", "silent", "seed"}


def hoist_early_stopping_rounds(
    user_params: dict[str, Any] | None,
    top_level: int | None,
) -> tuple[dict[str, Any], int | None]:
    """Normalize where ``early_stopping_rounds`` is declared.

    The fit_* tools expose early stopping as a top-level parameter
    because they also need to install a validation ``eval_set`` at fit
    time. But XGBoost/LightGBM both accept ``early_stopping_rounds`` as
    a constructor arg inside the library-level ``params`` dict, so LLMs
    routinely pack it there. In that layout the constructor accepts the
    argument happily, the tool code never sees it as a top-level field,
    no ``eval_set`` is attached, and ``model.fit`` blows up with
    "early stopping requires a validation dataset".

    This helper pulls the nested copy out so downstream code can rely on
    a single source of truth. Top-level wins when both are set (explicit
    caller intent) and the nested dict is still cleaned to prevent the
    model constructor from getting a conflicting duplicate.
    """
    cleaned = dict(user_params or {})
    nested = cleaned.pop("early_stopping_rounds", None)
    if top_level is not None:
        return cleaned, top_level
    if nested is None:
        return cleaned, None
    try:
        return cleaned, int(nested)
    except TypeError, ValueError:
        # An obviously-bad value stays out of the model params and
        # produces no early stopping, better than crashing the fit.
        logger.warning(
            "Ignoring non-integer early_stopping_rounds=%r from params dict.",
            nested,
        )
        return cleaned, None


def encode_categoricals_as_codes(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` as a fully numpy-native numeric frame.

    XGBoost / LightGBM / CatBoost handle ``category`` dtype natively and
    tolerate pandas nullable/extension dtypes; the non-tree models
    (RandomForest, DecisionTree, LogisticRegression, MLP, and RealMLP's
    torch path) do not, they require dense numpy arrays. This helper is
    the surgery that lets those models fit on the same x_train/x_test
    that the boosters receive, without touching the stored frames.

    Three coercions are applied, in order, per column:

    1. ``category`` dtype → ``int64`` integer codes (``-1`` for NaN).
    2. pandas nullable/extension dtypes (``Int64``, ``Float64``,
       ``boolean``) → numpy ``float64`` with ``pd.NA`` rendered as
       ``NaN``.  Without this they survive ``prepare_tree_features``
       (their ``.kind`` is i/f/b) but numpy materialises ``pd.NA`` as
       ``object``, which torch refuses with "can't convert np.ndarray of
       type numpy.object_".
    3. any residual ``object`` column → numeric via ``to_numeric`` (NaN
       for non-parseable values), as a last-resort guard so the returned
       frame never carries an object column into a numpy conversion.
    """
    out = df.copy()
    for col in out.columns:
        dtype = out[col].dtype
        if dtype.name == "category":
            out[col] = out[col].cat.codes.astype("int64")
        elif pd.api.types.is_extension_array_dtype(dtype) and dtype.kind in _TREE_OK_KINDS:
            # Nullable/extension numeric & boolean dtypes (Int64, Float64,
            # boolean): their ``.kind`` is i/f/b so they pass
            # prepare_tree_features, but numpy materialises pd.NA as object.
            # float64 renders NA as NaN, which torch float32 accepts.
            out[col] = out[col].astype("float64")
        elif dtype.kind == "O":
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def categorical_column_names(df: pd.DataFrame) -> list[str]:
    """Return column names whose dtype is pandas ``category``."""
    return [c for c in df.columns if df[c].dtype.name == "category"]


_NATIVE_CAT_MODEL_NAMES = frozenset(
    {
        "LGBMClassifier",
        "LGBMRegressor",
        "CatBoostClassifier",
        "CatBoostRegressor",
        "XGBClassifier",
        "XGBRegressor",
    }
)


def _handles_native_categoricals(model: Any) -> bool:
    """True when ``model`` handles pandas category dtype natively."""
    if type(model).__name__ in _NATIVE_CAT_MODEL_NAMES:
        return True
    base = getattr(model, "base_model", None)
    if base is not None:
        return _handles_native_categoricals(base)
    return False


def _clean_xgb_params(params: dict[str, Any]) -> dict[str, Any]:
    """Remove deprecated XGBoost parameters and replace problematic ones."""
    cleaned = {k: v for k, v in params.items() if k not in _DEPRECATED_XGB_PARAMS}
    # DART booster is extremely slow on large datasets; replace with gbtree
    if cleaned.get("booster") == "dart":
        cleaned["booster"] = "gbtree"
        # Remove DART-specific params that are invalid for gbtree
        for dart_key in ("rate_drop", "skip_drop", "one_drop", "sample_type", "normalize_type"):
            cleaned.pop(dart_key, None)
    return cleaned


def _is_classification(series: pd.Series[Any]) -> bool:
    """Heuristic: treat int/object/bool targets with <=20 unique values as classification."""
    if series.dtype.kind in ("O", "b"):
        return True
    return series.dtype.kind in ("i", "u") and series.nunique() <= 20


def _auto_encode_target(
    y: pd.Series[Any],
) -> tuple[pd.Series[Any], LabelEncoder | None]:
    """If *y* contains string labels, encode to integers.

    Returns ``(encoded_y, encoder_or_None)``.
    """
    if y.dtype.kind == "O":
        le = LabelEncoder()
        encoded = pd.Series(le.fit_transform(y), index=y.index, name=y.name)
        return encoded, le
    return y, None


# dtypes that XGBoost / LightGBM / CatBoost handle natively.
_TREE_OK_KINDS = {"i", "u", "f", "b"}  # int, uint, float, bool

# Reserved column carrying a stable per-row identity. Assigned once when a
# frame is first ingested (concat_train_test / augment_with_external) or
# first split (load_or_split_train_test) and preserved through all FE.
# Holdout pinning and OOF row-alignment hashes key on it, so FE tools that
# re-sort the frame (e.g. add_lag_features) can't silently shift which rows
# the pinned holdout selects. Never a model feature.
_ROW_UID_COLUMN = "_row_uid"


def ordered_row_id_hash(index: Any) -> str:
    """SHA-256 over the *ordered* sequence of index values.

    Order matters by design: two arrays are only stackable if position i
    refers to the same row in both. Hashing the sorted index (the old
    behaviour) collapses every same-size RangeIndex to one value, which is
    exactly how the 2026-06-11 s6e5 run stacked predictions for different
    rows and reported roc_auc 0.99 against a 0.948 base.

    Integer indexes (the ``_row_uid`` indexes every split producer emits)
    hash their raw int64 buffer, ~40x cheaper than stringifying 100k+
    values on every fit_* persist. Non-integer indexes take the string
    path. The two paths never collide in practice because all alignment-
    relevant indexes are integer uids.
    """
    import hashlib
    import json

    import numpy as np

    arr = np.asarray(index)
    if arr.dtype.kind in ("i", "u"):
        buf = np.ascontiguousarray(arr.astype(np.int64, copy=False))
        return hashlib.sha256(buf.tobytes()).hexdigest()
    return hashlib.sha256(
        json.dumps([str(i) for i in arr]).encode(),
    ).hexdigest()


async def ensure_row_uids(
    ledger: Ledger,
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, bool]:
    """Return ``(df, created)`` where df carries valid ``_row_uid`` values.

    Existing unique, non-null uids are kept untouched. Missing or invalid
    uids (NaN from a partial concat, duplicates) are reassigned as a fresh
    ``arange``, and every pinned holdout is invalidated here, in the same
    operation: regenerated uids numerically overlap old pin values (both
    are aranges), so a stale pin would pass the membership check and
    silently select wrong rows. Callers must not be able to forget that
    pairing, which is why this function owns it.
    """
    import numpy as np

    if _ROW_UID_COLUMN in df.columns:
        col = df[_ROW_UID_COLUMN]
        if not col.isna().any() and col.is_unique:
            return df, False
    df = df.copy()
    df[_ROW_UID_COLUMN] = np.arange(len(df), dtype=np.int64)
    await _clear_pinned_holdout_uids(ledger)
    return df, True


def uid_indexed(df: pd.DataFrame) -> pd.DataFrame:
    """Order *df* by ``_row_uid`` and carry the uids as its index.

    This is the alignment contract every holdout / unlabelled frame
    producer must follow: uid order is deterministic across iterations
    regardless of how the source frame is currently sorted (and equals
    the original file order, so positional prediction→id mapping holds),
    and the uid index is what ``ordered_row_id_hash`` fingerprints.
    """
    out = df.sort_values(_ROW_UID_COLUMN)
    return out.set_axis(pd.Index(out[_ROW_UID_COLUMN].to_numpy()), axis=0)


# Reserved bookkeeping columns with the rationale shown when a tool is
# asked to mutate them. ``_split`` is defined in cleaning.py but the
# refusal logic lives here so every column-mutating tool shares it.
_RESERVED_COLUMN_RATIONALE: dict[str, str] = {
    "_split": (
        "it distinguishes the train half from the NaN-target test half of "
        "a transductive concat; split_off_unlabelled removes it for you"
    ),
    _ROW_UID_COLUMN: (
        "it pins the evaluation holdout to stable rows across FE "
        "iterations and keeps OOF predictions row-aligned for stacking; "
        "it is never used as a model feature, so mutating it only "
        "breaks alignment"
    ),
}


def reserved_column_refusal(
    columns: Any,
    tool_name: str,
) -> str | None:
    """Return a refusal message when *columns* touches a reserved column.

    Used by drop_columns / scale_features / log_transform /
    winsorize_columns so an agent that lists ``_row_uid`` (a visible
    numeric column) among its targets gets one actionable error naming
    every reserved column at once, instead of silently corrupting row
    identity (scaled uids stay unique, so nothing downstream would
    detect the damage, the pin would just stop matching and the
    holdout would silently redraw).
    """
    hits = [c for c in columns if c in _RESERVED_COLUMN_RATIONALE]
    if not hits:
        return None
    reasons = "; ".join(f"{c!r}: {_RESERVED_COLUMN_RATIONALE[c]}" for c in hits)
    return (
        f"Error: {tool_name} refuses to modify reserved column(s) "
        f"{hits}, {reasons}. Reissue the call without them."
    )


def prepare_tree_features(
    df: pd.DataFrame,
    exclude_cols: set[str],
    caller: str = "",
) -> tuple[list[str], list[str], bool]:
    """Select columns compatible with tree-based models.

    Returns ``(feature_cols, dropped_cols, has_category)``.

    Numeric and ``category`` dtype columns are kept.  Raw ``str`` /
    ``object`` columns are silently dropped, they should have been
    encoded upstream (one-hot, target-encode, or cast to category).
    The reserved ``_row_uid`` identity column is always excluded.
    """
    feature_cols: list[str] = []
    dropped: list[str] = []
    has_cat = False
    for c in df.columns:
        if c in exclude_cols or c == _ROW_UID_COLUMN:
            continue
        if df[c].dtype.kind in _TREE_OK_KINDS:
            feature_cols.append(c)
        elif df[c].dtype.name == "category":
            feature_cols.append(c)
            has_cat = True
        else:
            dropped.append(c)

    if dropped:
        logger.warning(
            "%s: dropping %d non-numeric columns that should have been encoded upstream: %s",
            caller or "prepare_tree_features",
            len(dropped),
            dropped,
        )
    return feature_cols, dropped, has_cat


# Metrics where a lower score is better. Matches the substrings used by
# engine._is_lower_better; kept in sync manually since the two modules can't
# share imports (client vs. server).
_LOWER_IS_BETTER_TOKENS = ("mae", "mse", "rmse", "loss", "error", "deviance")


def _metric_is_lower_better(metric_name: str) -> bool:
    lowered = metric_name.lower()
    return any(tok in lowered for tok in _LOWER_IS_BETTER_TOKENS)


def detect_leakage_signature(
    oof_score: float,
    holdout_score: float,
    n_holdout: int,
    metric_name: str,
    *,
    se_multiplier: float = 3.0,
) -> str | None:
    """Compare OOF vs holdout against expected sampling noise.

    When stack_models reports a holdout score and an OOF score, they
    should agree within sampling variance, the OOF is supposed to be
    a cross-validated estimate of the generalization the holdout
    measures. Disagreement larger than a few standard errors signals
    contamination of the OOF generation (duplicates / synthetic
    samples leaked across fold boundaries) or distribution shift
    between training and holdout pools.

    For AUC, the standard error of a per-sample AUC estimate scales
    approximately as ``1/sqrt(N)``, conservative but usable across
    binary/multiclass settings without knowing the prevalence rate.
    Other classification metrics scale similarly. Regression metrics
    behave differently but the same heuristic catches gross outliers.

    Returns a one-line diagnostic string when the gap exceeds
    ``se_multiplier`` × the approximate standard error, or ``None``
    otherwise. Caller appends to the tool result message so the agent
    sees the warning alongside the score.

    Direction handling: for higher-is-better metrics, "OOF >> holdout"
    is the suspect direction; the reverse usually means CV was
    pessimistic which is fine. For lower-is-better metrics (rmse,
    log_loss), "OOF << holdout" is the suspect direction.
    """
    if n_holdout < 100:
        # Below this the SE estimate is itself too noisy to act on.
        return None
    se = 1.0 / (n_holdout**0.5)
    threshold = se_multiplier * se
    lower_better = _metric_is_lower_better(metric_name)
    # Sign convention: positive ``gap`` means OOF looks better than holdout
    # (lower rmse / higher AUC). That's the direction worth flagging.
    gap = holdout_score - oof_score if lower_better else oof_score - holdout_score
    if gap <= threshold:
        return None
    return (
        f"WARNING: OOF {metric_name}={oof_score:.4f} is {gap:.4f} "
        f"above holdout {metric_name}={holdout_score:.4f} "
        f"(~{gap / se:.1f}× expected sampling SE for n={n_holdout:,}). "
        f"Likely causes: (1) OOF contamination, duplicates or "
        f"synthetic samples leaking across CV fold boundaries, "
        f"common when stacking on a resample()-produced split; "
        f"(2) distribution shift between training pool and holdout "
        f"pool. Holdout is the honest number. Do NOT drop a base "
        f"model because of this score, the gap signals "
        f"OOF dishonesty, not a bad base."
    )


def check_categorical_cardinality(
    df: pd.DataFrame,
    columns: list[str],
    max_cardinality: int,
    tool_name: str,
    *,
    override: bool = False,
) -> str | None:
    """Return an error message if any listed column exceeds the cardinality cap.

    Prevents the two failure modes from the 21:52 heart-disease run:
    (1) one-hot-encoding a KNN-imputed continuous column explodes the
    feature space with hundreds of near-useless dummies; (2) target-
    encoding the same kind of column becomes a direct target-leakage
    path because each "category" has 1-3 samples whose encoded mean
    collapses onto the target value itself.

    Returns ``None`` when every column is within the cap or when
    ``override`` is True; callers should short-circuit on a non-None
    return. Missing columns are validated elsewhere by the individual
    tools; this helper assumes the columns already exist.
    """
    if override:
        return None
    offenders: list[tuple[str, int]] = []
    for col in columns:
        if col not in df.columns:
            continue
        nunique = int(df[col].nunique(dropna=True))
        if nunique > max_cardinality:
            offenders.append((col, nunique))
    if not offenders:
        return None
    detail = ", ".join(f"{c} ({n} unique)" for c, n in offenders)
    return (
        f"Error: {tool_name} refused on high-cardinality column(s): "
        f"{detail}. Cap is max_cardinality={max_cardinality}. A column "
        f"with >20 unique values is almost never a true categorical, "
        f"it's usually a continuous column (possibly KNN-imputed to "
        f"hundreds of float values) that was misidentified. Encoding "
        f"it here produces a dummy explosion (one_hot) or a direct "
        f"target-leakage shortcut (target_encode). Cast it to float "
        f"and keep it continuous, or pre-discretize with "
        f"add_binned_feature first. If you genuinely need to encode "
        f"a high-cardinality nominal (e.g. zip code) set "
        f"override_cardinality_gate=True."
    )


async def mark_best_model_stale(
    ledger: Ledger,
    reason: str,
) -> None:
    """Flag ``best_model`` as stale when the feature schema changes.

    Feature Engineering tools that add/drop/rename dataset columns call
    this so downstream model-consuming tools can fail fast with a clear
    "retrain required" message instead of letting the LLM discover
    schema drift through a calc_metrics/blend_models error mid-phase.
    The flag is cleared the next time a fit_* tool writes a new best.
    """
    try:
        await ledger.get("best_model")
    except KeyError:
        # Nothing to invalidate yet, avoid leaving a stale flag that
        # would later block a freshly-fit model.
        return
    await ledger.put("_best_model_stale_reason", reason)


async def record_dataset_op(
    ledger: Ledger,
    tool_name: str,
    params: Any,
    *,
    training_only: bool = False,
) -> None:
    """Append a reproducibility entry for a dataset-mutating tool call.

    The ``_dataset_ops`` ledger key is an ordered list of the committed
    tool calls that shaped the primary dataset. ``maybe_update_best_model``
    snapshots this list when a new best is recorded so the final
    deliverable includes a minimum-replay recipe, the exact ordered
    sequence a productionization script can re-run on raw data to
    rebuild the training frame. Only successful calls reach this path
    (tools short-circuit on validation errors before mutating state), so
    the log is committed-only by construction.

    ``training_only=True`` marks steps that apply only during training:
    notably SMOTE/resample and binarize_target, which have no equivalent
    on inference-time rows.
    """
    params_payload = _safe_params(params)
    entry = {
        "tool": tool_name,
        "params": params_payload,
        "training_only": training_only,
    }
    try:
        existing = await ledger.get("_dataset_ops")
    except KeyError:
        existing = []
    if not isinstance(existing, list):
        existing = []
    await ledger.put("_dataset_ops", [*existing, entry])


def _safe_params(params: Any) -> dict[str, Any]:
    """Best-effort dict view of a tool params object for the recipe log.

    Pydantic params get a proper ``model_dump``; plain dicts pass through;
    everything else degrades to ``{}`` so a serialization quirk can't
    break a mutation call.
    """
    if params is None:
        return {}
    if hasattr(params, "model_dump"):
        try:
            return params.model_dump(mode="json", exclude_none=True)  # type: ignore[no-any-return]  # ledger values and dumps are untyped
        except Exception:
            logger.debug("Params model_dump failed; dropping", exc_info=True)
            return {}
    if isinstance(params, dict):
        return {k: v for k, v in params.items() if v is not None}
    return {}


async def record_dataset_mutation(
    ledger: Ledger,
    tool_name: str,
    params: Any,
    *,
    reason: str,
    training_only: bool = False,
) -> None:
    """Combined helper: append to the recipe *and* flag best_model stale.

    Dataset-mutating tools call this instead of ``mark_best_model_stale``
    directly so the two bookkeeping paths can't drift. The ``reason``
    string still flows into the stale flag for the engine / specialist
    error messages; the recipe entry captures the raw tool + params.
    """
    await mark_best_model_stale(ledger, reason)
    await record_dataset_op(ledger, tool_name, params, training_only=training_only)


async def get_best_model_stale_reason(ledger: Ledger) -> str | None:
    """Return the stale reason, or ``None`` if ``best_model`` is current."""
    try:
        return await ledger.get("_best_model_stale_reason")  # type: ignore[no-any-return]  # ledger values and dumps are untyped
    except KeyError:
        return None


async def clear_best_model_stale_flag(ledger: Ledger) -> None:
    """Clear the stale flag. Called when best_model is replaced by a fresh fit."""
    try:
        await ledger.get("_best_model_stale_reason")
    except KeyError:
        return
    # The memory backend has no explicit delete, overwriting with an
    # empty string keeps the key but signals "not stale" to callers.
    await ledger.put("_best_model_stale_reason", "")


async def reject_if_cv_on_resampled(
    ledger: Ledger,
    dataset_ref: str,
    tool_name: str,
) -> str | None:
    """Return an error message if *dataset_ref* points at a resampled split.

    CV tools (grid_search, optuna_search) shuffle rows into folds from
    their input dataset. When that dataset is the post-SMOTE
    ``train_data`` produced by :func:`resample`, each synthetic sample
    is a k-NN interpolation of real rows that are likely to land in the
    held-out fold, a textbook leakage pattern that inflates reported
    CV scores. Refusing is strict because auto-unwinding is unsafe
    (subsequent FE tools may have mutated the original frame further).
    """
    try:
        config: dict[str, Any] | None = await ledger.get("_config_resampled")
    except KeyError:
        config = None
    if not config:
        return None
    # Only block the resampled train_data, not unrelated datasets.
    if dataset_ref != "train_data":
        return None
    method = config.get("method", "resample")
    source = config.get("source_dataset", "the source dataset")
    return (
        f"Error: {tool_name} refused on 'train_data', that split "
        f"was produced by resample(method={method!r}), so its rows are "
        f"synthetic interpolations of real training samples. Running CV "
        f"on it leaks synthetic neighbors across folds and inflates the "
        f"reported score. Options: (a) point {tool_name} at the original "
        f"source dataset {source!r} and rely on class_weight='balanced' "
        f"inside the model, or (b) skip CV, fit once on 'train_data' and "
        f"score on the pristine 'test_data' held-out split."
    )


async def reject_stack_if_resampled(
    ledger: Ledger,
    tool_name: str,
    dataset_ref: str | None = None,
    target_col: str | None = None,
) -> str | None:
    """Return an error message when stack_models would silently leak via
    resampled OOF generation.

    ``stack_models`` doesn't take ``dataset='train_data'`` explicitly:
    it always reads the primary ``dataset`` ref and lets
    ``load_or_split_train_test`` auto-detect and reuse the resampled
    ``train_data`` / ``test_data`` split. That convenience routes around
    :func:`reject_if_cv_on_resampled`, which only fires on an explicit
    ``train_data`` argument. Net effect: 5-fold OOF generation runs on
    resampled rows; duplicated/synthetic minority samples land in both
    train and val portions of the same fold; OOF predictions inflate by
    3-8pp over honest holdout (the 2026-05-25-23:16 F1 run hit gaps of
    4-7pp across three stack attempts before exiting).

    Detection has two layers. The ``_config_resampled`` ledger key is
    set by every ``resample`` call but is *sticky*, it never auto-
    clears, even when FE mutates the dataset and invalidates the cached
    ``train_data``. The 2026-05-26-19:35 F1 run got refused twice on
    a downstream Tuning visit even though the live training split was
    already a fresh non-resampled split (FE had mutated the feature
    set after the original resample, so ``load_or_split_train_test``
    silently regenerated a clean split). To avoid that false-positive,
    when ``dataset_ref`` and ``target_col`` are provided we additionally
    check :func:`_read_preexisting_split`, only refuse when the cached
    resampled split is actually still ``"reused"``-shape (column-
    compatible with the current dataset). ``"stale"`` or ``"no_prior"``
    means the live training data is honest and the stack is safe.

    Legacy callers that omit ``dataset_ref``/``target_col`` get the
    pre-existing flag-only behavior (refuse on any historical resample).
    """
    try:
        config: dict[str, Any] | None = await ledger.get("_config_resampled")
    except KeyError:
        config = None
    if not config:
        return None
    # Live-state check: when caller can identify the dataset, verify
    # the cached resampled split actually still applies. A stale or
    # absent split means a fresh non-resampled fit is the current
    # reality and the stack is safe to run.
    if dataset_ref is not None and target_col is not None:
        try:
            frames, status = await _read_preexisting_split(
                ledger,
                dataset_ref,
                target_col,
                caller=tool_name,
            )
        except Exception:
            # Live-state inspection failed (unusual). Fall back to the
            # conservative flag-only refusal rather than letting a stack
            # silently run on a possibly-resampled split.
            frames, status = None, "reused"
        if status != "reused":
            return None
        # Column-set match alone isn't enough. Every fit_* tool also
        # writes train_data back to the ledger when it builds a fresh
        # non-resampled 80/20 split (after a column-drift stale detect),
        # producing a split that's column-compatible with the current
        # dataset but is *not* the resample output. Without a row-count
        # tie-breaker the L1 guard would refuse a perfectly clean stack.
        # ``_config_resampled.train_rows_after`` records the row count
        # resample wrote; if the live train_data differs, the cached
        # split has been overwritten by a non-resample tool and the
        # flag no longer applies. (Random-undersample also produces a
        # distinct row count vs. 80% of the post-FE dataset, so the
        # check works in both directions.)
        expected_rows = config.get("train_rows_after")
        if frames is not None and isinstance(expected_rows, int):
            live_train, _live_test = frames
            if len(live_train) != expected_rows:
                return None
    method = config.get("method", "resample")
    source = config.get("source_dataset", "the source dataset")
    return (
        f"Error: {tool_name} refused, the training split was produced "
        f"by resample(method={method!r}), and stack_models' 5-fold OOF "
        f"loop would put duplicated/synthetic minority rows in both "
        f"train and val portions of the same fold. The OOF AUC then "
        f"inflates 3-8pp above honest holdout, the meta-learner overfits "
        f"that inflated signal, and the holdout score collapses. "
        f"Options: (a) drop the resample step, most GBMs handle "
        f"class imbalance via class_weight='balanced' or scale_pos_weight "
        f"set on the base estimator; (b) accept that you can't stack "
        f"and use fit_seed_ensemble or the best single fit_* model "
        f"instead. To proceed without stack: ignore this error path and "
        f"reference {source!r} or a fresh dataset for downstream tools."
    )


async def reject_if_best_model_stale(
    ledger: Ledger,
    model_ref: str,
    tool_name: str,
) -> str | None:
    """Return an error message if *model_ref* is the stale best_model.

    Returns ``None`` when the model is not ``best_model`` or the flag is
    clear, so callers can pass the return value straight to
    ``ToolResult(message=...)`` conditionally.
    """
    if model_ref != "best_model":
        return None
    reason = await get_best_model_stale_reason(ledger)
    if not reason:
        return None
    return (
        f"Error: {tool_name} refused, 'best_model' is stale "
        f"({reason}). The feature set changed after the model was fit, "
        f"so scoring it against the current dataset would compare "
        f"apples to oranges. Retrain the best configuration on the "
        f"current dataset (a fit_* call) before evaluating, blending, "
        f"or finalizing. The stale flag auto-clears the next time a "
        f"fit_* writes a new best."
    )


async def maybe_update_best_model(
    ledger: Ledger,
    model: Any,
    score: float,
    metric_name: str,
    *,
    all_metrics: dict[str, float] | None = None,
    feature_columns: list[str] | None = None,
    target_col: str | None = None,
    fit_tool: str | None = None,
    fit_params: dict[str, Any] | None = None,
) -> tuple[bool, float | None, str | None]:
    """Record *model* as best-seen-so-far if it beats the stored best.

    Writes four ledger keys: ``best_model`` (the object),
    ``_best_model_score`` (float), ``_best_model_metric`` (str), and
    ``_best_config`` (the reproducibility snapshot, model class + fit
    params + feature schema + recipe + all report metrics). Callers
    reference ``best_model`` for in-flight evaluation; the final
    deliverable reads ``_best_config`` so the summary reports a frozen
    moment instead of whatever the ledger happens to hold at exit.

    Keyword args let fit_* tools contribute reproducibility metadata
    without the caller having to assemble a dict themselves. They're
    ignored when this call isn't a new best, stale bookkeeping would
    only confuse the eventual snapshot.

    Returns ``(is_new_best, prior_score, prior_metric)``. ``prior_score``
    / ``prior_metric`` are ``None`` when no previous best existed. Handles
    both higher-is-better and lower-is-better metrics via
    :func:`_metric_is_lower_better`.

    Cross-metric safety: when the incoming ``metric_name`` doesn't match
    the tracked ``_best_model_metric``, the prior best is preserved and
    ``is_new_best`` is ``False``. Otherwise a tool reporting a different
    metric (e.g. ``stack_models`` emitting r2 on a workflow optimising
    rmse) would silently clobber a strictly-better model whose score
    happens to sort "worse" under a numeric-only compare. Callers that
    want to reset must clear ``_best_model_metric`` / ``_best_model_score``
    explicitly.
    """
    import contextlib

    prior_score: float | None = None
    prior_metric: str | None = None
    with contextlib.suppress(KeyError):
        prior_score = float(await ledger.get("_best_model_score"))
    with contextlib.suppress(KeyError):
        prior_metric = await ledger.get("_best_model_metric")

    # When the prior best_model is stale (an FE-phase resample / column
    # mutation invalidated its feature schema), its score is no longer
    # apples-to-apples with anything fit on the current dataset. The
    # incoming fit IS on the current schema by definition, so promote it
    # even when its score doesn't beat the stale prior. Without this,
    # the 2026-05-21-13-11-53 F1 pit-stop run kept best_model pointing
    # at a pre-resample LightGBM through three Modeling cycles, and
    # stack_models with models=['best_model', ...] refused on first
    # attempt because the named base was stale.
    prior_stale = bool(await get_best_model_stale_reason(ledger))

    lower_better = _metric_is_lower_better(metric_name)
    if prior_score is None:
        is_new_best = True
    elif prior_stale:
        # Prior best is on an old schema; the comparison would be
        # meaningless. Refresh best_model with the current fit.
        is_new_best = True
    elif prior_metric != metric_name:
        # Metrics are not comparable, refuse to overwrite.
        is_new_best = False
    elif lower_better:
        is_new_best = score < prior_score
    else:
        is_new_best = score > prior_score

    if is_new_best:
        await ledger.put("best_model", model)
        await ledger.put("_best_model_score", float(score))
        await ledger.put("_best_model_metric", metric_name)
        # The column best_model predicts, so the engine's final metric
        # refresh scores it against the right target even after Cleaning
        # derived a new one (binarize_target). New in ds-tools: GOVERNOR's
        # engine scanned the fits' arguments for it instead.
        await ledger.put("_best_model_target_col", target_col or "")
        # A fresh fit against the current feature set discharges any
        # prior staleness flag set by an FE mutation.
        await clear_best_model_stale_flag(ledger)
        await _snapshot_best_config(
            ledger,
            model=model,
            score=float(score),
            metric_name=metric_name,
            all_metrics=all_metrics,
            feature_columns=feature_columns,
            target_col=target_col,
            fit_tool=fit_tool,
            fit_params=fit_params,
        )

    return is_new_best, prior_score, prior_metric


async def _snapshot_best_config(
    ledger: Ledger,
    *,
    model: Any,
    score: float,
    metric_name: str,
    all_metrics: dict[str, float] | None,
    feature_columns: list[str] | None,
    target_col: str | None,
    fit_tool: str | None,
    fit_params: dict[str, Any] | None,
) -> None:
    """Freeze the minimum replay recipe + model config behind ``_best_config``.

    Called only when a new best is being recorded, so the snapshot
    always corresponds to a model whose score we just observed. The
    recipe is copied from ``_dataset_ops`` at the time of the fit, any
    FE mutations applied *after* this call land in the ledger but not
    in the frozen snapshot, which is the whole point: the deliverable
    stays pinned to the winning configuration.
    """
    import contextlib

    recipe: list[dict[str, Any]] = []
    with contextlib.suppress(KeyError):
        raw_ops = await ledger.get("_dataset_ops")
        if isinstance(raw_ops, list):
            recipe = [dict(op) for op in raw_ops if isinstance(op, dict)]

    metrics_snapshot: dict[str, float] = {}
    if all_metrics:
        metrics_snapshot = {k: float(v) for k, v in all_metrics.items()}
    # Always ensure the winning metric is present even if the caller
    # didn't pass an explicit all_metrics dict.
    metrics_snapshot.setdefault(metric_name, float(score))

    cleaned_fit_params = _safe_params(fit_params) if fit_params is not None else {}

    config = {
        "metrics": metrics_snapshot,
        "target_metric": metric_name,
        "target_score": float(score),
        "model": {
            "class": type(model).__name__,
            "module": type(model).__module__,
            "fit_tool": fit_tool,
            "fit_params": cleaned_fit_params,
        },
        "target_col": target_col,
        "feature_columns": list(feature_columns) if feature_columns else [],
        "recipe": recipe,
    }
    # Sync the all-time-max snapshot before overwriting the live one;
    # see ``_update_historic_best_config``.
    await _update_historic_best_config(ledger, config)
    await ledger.put("_best_config", config)


async def _update_historic_best_config(
    ledger: Ledger,
    new_config: dict[str, Any],
) -> None:
    """Track the highest ``target_score`` ever snapshotted in ``_best_config``.

    Considers the *new* candidate, the *current* ``_best_config``
    (about to be overwritten), and the *existing* ``_historic_best_config``.
    Picks the one with the best score on the same target_metric and
    writes it to ``_historic_best_config``. Cross-metric candidates are
    ignored, there's no apples-to-apples comparison across e.g. roc_auc
    and accuracy, and silently coercing would defeat the purpose.

    The new candidate is included so a strictly-improving sequence keeps
    historic in lockstep with current; the divergence only opens up when
    a worse fit replaces a better stale one.
    """
    import contextlib

    target_metric = new_config.get("target_metric")
    if not isinstance(target_metric, str):
        return

    candidates: list[dict[str, Any]] = [new_config]
    with contextlib.suppress(KeyError):
        existing_best = await ledger.get("_best_config")
        if isinstance(existing_best, dict):
            candidates.append(existing_best)
    with contextlib.suppress(KeyError):
        existing_historic = await ledger.get("_historic_best_config")
        if isinstance(existing_historic, dict):
            candidates.append(existing_historic)

    eligible: list[dict[str, Any]] = [
        c
        for c in candidates
        if c.get("target_metric") == target_metric
        and isinstance(c.get("target_score"), (int, float))
    ]
    if not eligible:
        return

    lower_better = _metric_is_lower_better(target_metric)
    winner = (
        min(eligible, key=lambda c: float(c["target_score"]))
        if lower_better
        else max(eligible, key=lambda c: float(c["target_score"]))
    )
    await ledger.put("_historic_best_config", winner)


def compute_report_metrics(
    metric_names: list[str],
    y_true: Any,
    y_pred: Any,
    *,
    is_classification: bool,
    y_proba: Any = None,
) -> dict[str, float]:
    """Compute each listed metric on (y_true, y_pred). Unknown or infeasible
    names are skipped silently.

    Regression: rmse, mse, r2, mae, mape, rmsle.
    Classification: accuracy, balanced_accuracy, f1/f1_weighted/f1_macro,
    precision, recall, roc_auc. ``roc_auc`` requires ``y_proba`` (class
    probabilities for the positive class on binary targets, or the full
    ``(n_samples, n_classes)`` matrix on multiclass), callers that
    don't pass it leave the metric out of the result.
    """
    import numpy as np
    from sklearn import metrics as skm

    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    y_proba_arr = np.asarray(y_proba) if y_proba is not None else None
    out: dict[str, float] = {}
    for name in metric_names:
        lname = name.lower()
        try:
            if lname in {"rmse", "root_mean_squared_error"}:
                value = float(np.sqrt(skm.mean_squared_error(y_true_arr, y_pred_arr)))
            elif lname in {"mse", "mean_squared_error"}:
                value = float(skm.mean_squared_error(y_true_arr, y_pred_arr))
            elif lname == "r2":
                value = float(skm.r2_score(y_true_arr, y_pred_arr))
            elif lname in {"mae", "mean_absolute_error"}:
                value = float(skm.mean_absolute_error(y_true_arr, y_pred_arr))
            elif lname in {"mape", "mean_absolute_percentage_error"}:
                value = float(skm.mean_absolute_percentage_error(y_true_arr, y_pred_arr))
            elif lname == "rmsle":
                clipped_true = np.clip(y_true_arr, 0, None)
                clipped_pred = np.clip(y_pred_arr, 0, None)
                value = float(np.sqrt(skm.mean_squared_log_error(clipped_true, clipped_pred)))
            elif lname == "accuracy":
                value = float(skm.accuracy_score(y_true_arr, y_pred_arr))
            elif lname == "balanced_accuracy":
                value = float(skm.balanced_accuracy_score(y_true_arr, y_pred_arr))
            elif lname in {"f1", "f1_binary"}:
                value = float(skm.f1_score(y_true_arr, y_pred_arr))
            elif lname == "f1_weighted":
                value = float(
                    skm.f1_score(y_true_arr, y_pred_arr, average="weighted"),
                )
            elif lname == "f1_macro":
                value = float(skm.f1_score(y_true_arr, y_pred_arr, average="macro"))
            elif lname == "precision":
                value = float(
                    skm.precision_score(
                        y_true_arr,
                        y_pred_arr,
                        average="weighted",
                        zero_division=0,
                    ),
                )
            elif lname == "recall":
                value = float(
                    skm.recall_score(
                        y_true_arr,
                        y_pred_arr,
                        average="weighted",
                        zero_division=0,
                    ),
                )
            elif lname in {"roc_auc", "auc"}:
                # Needs probabilities, silently skip when the caller
                # couldn't supply them (e.g. an estimator with no
                # predict_proba). sklearn's signature differs between
                # binary and multiclass.
                if y_proba_arr is None:
                    continue
                if y_proba_arr.ndim == 2 and y_proba_arr.shape[1] == 2:
                    # Binary: pass positive-class probabilities.
                    value = float(
                        skm.roc_auc_score(y_true_arr, y_proba_arr[:, 1]),
                    )
                elif y_proba_arr.ndim == 1:
                    value = float(skm.roc_auc_score(y_true_arr, y_proba_arr))
                else:
                    # Multiclass: one-vs-rest by default, weighted by
                    # class support. ``ovr`` matches sklearn's
                    # ``GridSearchCV(scoring='roc_auc_ovr')`` defaults.
                    value = float(
                        skm.roc_auc_score(
                            y_true_arr,
                            y_proba_arr,
                            multi_class="ovr",
                            average="weighted",
                        ),
                    )
            else:
                continue
        except Exception:
            logger.debug("Skipping unreliable metric %s", name, exc_info=True)
            continue
        out[name] = value
    return out


# Short metric names used in workflow config (e.g. _config_target_metric)
# mapped to the sklearn-CV scorer names that ``cross_val_score`` and
# ``GridSearchCV`` actually accept. sklearn maximizes the scoring
# parameter, so lower-is-better metrics use the ``neg_`` prefix, a
# neg_root_mean_squared_error of -0.53 corresponds to rmse=0.53, and
# maximizing the neg form minimizes the natural metric. Anything not in
# the table is passed through unchanged (so canonical names like
# ``balanced_accuracy`` / ``r2`` / ``accuracy`` still work).
_SKLEARN_SCORER_ALIASES: dict[str, str] = {
    "rmse": "neg_root_mean_squared_error",
    "root_mean_squared_error": "neg_root_mean_squared_error",
    "mse": "neg_mean_squared_error",
    "mean_squared_error": "neg_mean_squared_error",
    "mae": "neg_mean_absolute_error",
    "mean_absolute_error": "neg_mean_absolute_error",
    "mape": "neg_mean_absolute_percentage_error",
    "mean_absolute_percentage_error": "neg_mean_absolute_percentage_error",
    "rmsle": "neg_mean_squared_log_error",
    "logloss": "neg_log_loss",
    "log_loss": "neg_log_loss",
    "auc": "roc_auc",
}


def resolve_sklearn_scorer(metric_name: str | None) -> str | None:
    """Translate our short metric names to sklearn scorer strings.

    Workflow config uses ``rmse``/``mae``/``auc``; sklearn's
    ``GridSearchCV(scoring=...)`` and ``cross_val_score(scoring=...)``
    expect ``neg_root_mean_squared_error``/``neg_mean_absolute_error``/
    ``roc_auc``. Passing the short form directly crashes sklearn with
    ``InvalidParameterError``, which is the CLTV-run failure mode.

    Returns ``None`` when the input is ``None`` so callers can
    distinguish "no metric configured" from "unmappable name".
    """
    if metric_name is None:
        return None
    return _SKLEARN_SCORER_ALIASES.get(metric_name.lower(), metric_name)


def unflip_sklearn_score(sklearn_scorer: str, value: float) -> float:
    """Recover the natural metric from a sklearn ``neg_*`` score.

    sklearn's ``neg_root_mean_squared_error`` returns -rmse so that
    maximizing the scorer minimizes rmse. Any downstream reporter that
    wants to show the actual rmse needs to flip the sign back.
    Pass-through for non-``neg_`` scorers.
    """
    if sklearn_scorer.startswith("neg_"):
        return -float(value)
    return float(value)


# Metric names that ``compute_report_metrics`` knows how to evaluate.
# Kept in sync with the dispatch inside that helper, if you add a new
# branch there, add the name here so winning-metric resolution can pick
# it up as the configured target.
_KNOWN_METRIC_NAMES: frozenset[str] = frozenset(
    {
        "rmse",
        "root_mean_squared_error",
        "mse",
        "mean_squared_error",
        "r2",
        "mae",
        "mean_absolute_error",
        "mape",
        "mean_absolute_percentage_error",
        "rmsle",
        "accuracy",
        "balanced_accuracy",
        "f1",
        "f1_binary",
        "f1_weighted",
        "f1_macro",
        "precision",
        "recall",
        "roc_auc",
        "auc",
    }
)


def is_supported_target_metric(name: str | None) -> bool:
    """Return True when ``compute_report_metrics`` can evaluate *name*.

    The engine reads this at startup to fail fast on an unsupported
    ``--metric`` value (e.g. ``pr_auc``, ``log_loss``) instead of
    looping into the early-backtrack guard until loop_guard halts. A
    typo or a metric we don't implement should be a single loud error,
    not a $4 loop.
    """
    if not name:
        return True  # No explicit target, workflow defaults apply.
    return name.lower() in _KNOWN_METRIC_NAMES


def _resolve_winning_metric(
    configured: str | None,
    is_classification: bool,
) -> str:
    """Pick the metric name to use for best-model tracking.

    Honors the configured ``_config_target_metric`` when it's a name
    ``compute_report_metrics`` knows how to compute. Falls back to
    ``accuracy`` (classification) / ``r2`` (regression) when the
    configured name is missing or unrecognized, those two are sklearn's
    ``model.score()`` default, which every estimator implements, so the
    comparison is guaranteed to succeed.
    """
    if configured and configured.lower() in _KNOWN_METRIC_NAMES:
        return configured
    return "accuracy" if is_classification else "r2"


async def record_fit_as_best_if_better(
    ledger: Ledger,
    *,
    model: Any,
    x_test: Any,
    y_test: Any,
    is_classification: bool,
    feature_columns: list[str] | None,
    target_col: str | None,
    fit_tool: str,
    fit_params: dict[str, Any] | None,
) -> tuple[bool, float | None, str | None, float, str]:
    """One-stop fit finalizer: score the model, compute report metrics,
    update ``best_model`` + ``_best_config`` if this fit wins.

    Collapses the score-then-update-then-snapshot dance each fit_* tool
    used to do by hand. Returns
    ``(is_new_best, prior_best, prior_metric, score, metric_name)``:
    ``score`` and ``metric_name`` are what the caller reports in its
    user-facing message; ``prior_metric`` lets the formatter show the
    tracked metric when it differs from the current fit's.

    The winning metric is the one configured as ``_config_target_metric``
    (e.g. ``rmse`` for a regression workflow, ``balanced_accuracy`` for
    an imbalanced classification workflow). This is the number the
    engine's best-score lift and plateau detection both key on, so
    tracking the *configured* metric matters for model selection to
    agree with what the workflow claims to be optimizing.

    All report_metrics configured for the active goal are computed on
    the same predictions used for the winning score, so the snapshot is
    internally consistent (no rmse-from-one-eval-next-to-r2-from-another
    mismatch).
    """
    y_pred = model.predict(x_test)

    # Pull class probabilities when the estimator supports them. This
    # unlocks roc_auc (and any future probability-based metric) for
    # best-model tracking, without it, compute_report_metrics would
    # silently drop roc_auc and the run would fall back to accuracy.
    y_proba: Any = None
    if is_classification:
        predict_proba = getattr(model, "predict_proba", None)
        if callable(predict_proba):
            try:
                y_proba = predict_proba(x_test)
            except Exception:
                logger.debug(
                    "predict_proba raised; skipping for ranking",
                    exc_info=True,
                )
                y_proba = None

    configured = await _get_target_metric(ledger)
    metric_name = _resolve_winning_metric(configured, is_classification)

    # Compute the full report set *plus* the winning metric in one pass.
    report_names = await get_report_metric_names(ledger, fallback=metric_name)
    names_to_compute = list(dict.fromkeys([*report_names, metric_name]))
    all_metrics = compute_report_metrics(
        names_to_compute,
        y_test,
        y_pred,
        is_classification=is_classification,
        y_proba=y_proba,
    )

    if metric_name in all_metrics:
        score = all_metrics[metric_name]
    else:
        # compute_report_metrics couldn't evaluate the resolved metric
        # (unlikely, _resolve_winning_metric only returns known names).
        # Fall back to model.score() so tracking still works.
        score = float(model.score(x_test, y_test))
        all_metrics[metric_name] = score

    # Mirror calc_metrics: flip the "configured target ever computed"
    # ledger flag when the fit successfully scored the configured
    # metric. Before this, only calc_metrics flipped the flag, so the
    # early-backtrack guard treated a fit-time score as missing and
    # spuriously forced a backtrack, exactly the loop the 2026-05-20
    # F1 run hit when calc_metrics kept failing on a column-name
    # mismatch but fit_lightgbm was producing valid roc_auc all along.
    import math

    if (
        configured
        and metric_name.lower() == configured.lower()
        and isinstance(score, (int, float))  # type: ignore[redundant-expr]  # the ledger may hold any object
        and math.isfinite(score)
    ):
        await ledger.put("_target_metric_ever_computed", True)

    try:
        await persist_oof_predictions(
            ledger,
            fit_tool=fit_tool,
            y_test=y_test,
            y_pred=y_pred,
            y_proba=y_proba,
            score=score,
            metric_name=metric_name,
            model=model,
            feature_columns=feature_columns,
            is_classification=is_classification,
        )
    except Exception:
        logger.warning("persist_oof_predictions failed for %s", fit_tool, exc_info=True)

    is_new_best, prior_best, prior_metric = await maybe_update_best_model(
        ledger,
        model,
        score,
        metric_name,
        all_metrics=all_metrics,
        feature_columns=feature_columns,
        target_col=target_col,
        fit_tool=fit_tool,
        fit_params=fit_params,
    )
    return is_new_best, prior_best, prior_metric, score, metric_name


def extract_fit_params(model: Any) -> dict[str, Any]:
    """Return a JSON-friendly view of a model's constructor parameters.

    Tries ``get_params()`` first (scikit-learn / xgboost / lightgbm /
    catboost all support it). Falls back to an empty dict when the
    model isn't introspectable, better a recipe that names the class
    with no params than a crash serializing a callable.
    """
    try:
        raw = model.get_params()
    except Exception:
        logger.debug("get_params failed for %s", type(model).__name__, exc_info=True)
        return {}
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Any] = {}
    for key, value in raw.items():
        out[key] = _jsonable_param_value(value)
    return out


def _jsonable_param_value(value: Any) -> Any:
    """Coerce a sklearn hyperparameter to something json.dumps can handle."""
    import numbers

    if value is None or isinstance(value, (bool, str, int, float)):
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        return float(value)
    if isinstance(value, (list, tuple)):
        return [_jsonable_param_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _jsonable_param_value(v) for k, v in value.items()}
    # Callable (e.g. focal loss objective) and sklearn estimator instances
    # both land here, record a stable string so the caller can tell the
    # param was set without crashing on json.dumps.
    return repr(value)


async def get_report_metric_names(
    ledger: Ledger,
    fallback: str | None = None,
) -> list[str]:
    """Return the configured ``_config_report_metrics`` list, or a fallback.

    When no metric list has been preloaded (older workflows, unit tests
    that skip the server-side preload), callers fall back to the
    configured target metric so the snapshot still carries at least
    one value.
    """
    try:
        raw = await ledger.get("_config_report_metrics")
    except KeyError:
        raw = None
    if isinstance(raw, list) and raw:
        return [str(name) for name in raw]
    if fallback:
        return [fallback]
    return []


_RESERVED_SPLIT_KEYS = {"train_data", "test_data"}


def reject_reserved_split_dataset(
    dataset_ref: str,
    tool_name: str,
) -> str | None:
    """Return an error message if *dataset_ref* names a reserved split key.

     ``train_data`` and ``test_data`` are written by every fit_* tool (and
     by ``resample``) as the output of an 80/20 split. Feeding them back in
     as the *source* dataset makes the tool split the already-split data
     again, producing nested test sets and inflated (or misleading) scores
    , we observed this pattern produce a 0.9777 BA on a thrice-nested
     holdout that couldn't be reproduced. Callers should always pass the
     full source dataset; the fit_* tools reuse pre-existing
     ``train_data``/``test_data`` automatically when the columns match.
    """
    if dataset_ref in _RESERVED_SPLIT_KEYS:
        return (
            f"Error: {tool_name} was called with dataset={dataset_ref!r}, "
            f"which is a reserved key for the 80/20 split output produced "
            f"by fit_* / resample. Passing it back creates a nested split "
            f"and inflates test scores. Pass the full source dataset "
            f"(typically 'dataset') instead, if a pre-existing split is "
            f"present, fit_* will reuse it automatically."
        )
    return None


async def _read_preexisting_split(
    ledger: Ledger,
    dataset_ref: str,
    target_col: str,
    caller: str,
) -> tuple[tuple[pd.DataFrame, pd.DataFrame] | None, str]:
    """Resolve any pre-existing train/test split in the ledger.

    Returns ``(frames, status)`` where ``frames`` is the (train, test)
    tuple when usable and ``None`` otherwise, and ``status`` names the
    reason so callers can surface it. Status values:

    - ``"reused"``  , frames are valid and columns match the current
      source dataset; downstream fit_* should honor the pre-existing
      split (typically written by :func:`resample`).
    - ``"no_prior"``, no ``train_data``/``test_data`` keys in the
      ledger, or the stored values aren't DataFrames with the target
      column. A fresh 80/20 split should be drawn.
    - ``"stale"``   , a pre-existing split was found but its feature
      columns have drifted from the current source dataset (e.g., the
      agent added or dropped features after resample). A fresh split
      is drawn and the caller should warn loudly, any SMOTE work in
      the stored train_data is being silently discarded.
    """
    keys = set(await ledger.list_keys())
    if "train_data" not in keys or "test_data" not in keys:
        return None, "no_prior"
    cand_train = await ledger.get("train_data")
    cand_test = await ledger.get("test_data")
    if not (
        isinstance(cand_train, pd.DataFrame)
        and isinstance(cand_test, pd.DataFrame)
        and target_col in cand_train.columns
        and target_col in cand_test.columns
    ):
        return None, "no_prior"
    try:
        source_df = await ledger.get(dataset_ref)
    except KeyError:
        return None, "no_prior"
    if not isinstance(source_df, pd.DataFrame):
        return None, "no_prior"
    source_feats, _, _ = prepare_tree_features(
        source_df,
        {target_col},
        caller=f"{caller}:staleness_check",
    )
    train_feats = [c for c in cand_train.columns if c not in (target_col, _ROW_UID_COLUMN)]
    if set(source_feats) != set(train_feats):
        return None, "stale"
    return (cand_train, cand_test), "reused"


@dataclass
class TrainTestSplit:
    """Container for the outputs of :func:`load_or_split_train_test`.

    ``reused_split`` signals whether the frames came from pre-existing
    ``train_data``/``test_data`` ledger keys (typically written by
    :func:`resample`) versus a freshly drawn 80/20 split. Callers mainly use
    it to tag logging messages.

    ``split_status`` is the machine-readable provenance for the fit_*
    result message: one of ``"reused"`` (pre-existing split honored),
    ``"fresh_no_prior"`` (no resample output existed), or ``"fresh_stale"``
    (pre-existing resample output existed but its columns drifted and was
    silently discarded, fit_* should warn loudly so the specialist can
    re-run resample as the final FE step).
    """

    x_train: pd.DataFrame
    x_test: pd.DataFrame
    y_train: pd.Series[Any]
    y_test: pd.Series[Any]
    has_cat: bool
    encoder: LabelEncoder | None
    reused_split: bool
    split_status: str = "fresh_no_prior"
    # Whether the live ``train_data`` is the output of a resample call.
    # Tracks the ``_config_resampled`` flag's state AFTER Fix D's clearer
    # has run (load_or_split tombstones the flag whenever it produces a
    # fresh split). True only when ``status == "reused"`` AND the flag
    # is still set, i.e. the cached split actually came from resample,
    # not from a prior fit_* writing back a fresh 80/20. Used by
    # :func:`format_split_note` to render an honest provenance label;
    # before this field existed, every "reused" split was labelled
    # "reused resample'd split" even when no resample was live, which
    # confused the agent in the 2026-05-27-01:35 F1 run.
    cached_is_resampled: bool = False
    # The group-column values aligned to ``x_train`` rows, when
    # ``_config_group_col`` is set. CV tools (cross_val, grid_search,
    # optuna_search, stack_models) pass this into their splitter so
    # folds are group-disjoint too. None when no group_col is
    # configured or the column isn't present in the source frame.
    groups_train: pd.Series | None = None
    # True when a pinned holdout existed but some of its rows vanished
    # from the source frame (e.g. an FE step dropped rows) and a fresh
    # holdout was drawn instead. Surfaced loudly by format_split_note:
    # scores before and after the redraw are on different rows and must
    # not be compared.
    holdout_redrawn: bool = False


def _assert_target_not_nan(
    y: pd.Series[Any],
    target_col: str,
    dataset_ref: str,
    caller: str,
) -> None:
    """Refuse to fit when the target column carries NaN labels.

    The canonical trigger is transductive FE: ``concat_train_test`` fuses
    the labelled train frame with the unlabelled Kaggle holdout into one
    frame whose holdout half has ``target_col = NaN`` by construction. If a
    ``fit_*`` tool is pointed at that combined frame before the halves are
    split back apart, scikit-learn raises the opaque ``Input y contains
    NaN`` deep inside ``.fit()``. We pre-empt it here with an actionable
    message that names the fix, so the agent self-corrects instead of
    retrying the same dead-end fit.
    """
    n_nan = int(y.isna().sum())
    if n_nan == 0:
        return
    n_total = len(y)
    raise ValueError(
        f"{caller}: target {target_col!r} contains {n_nan:,} NaN label(s) "
        f"out of {n_total:,} rows. This usually means {dataset_ref!r} is the "
        f"combined train+test frame from concat_train_test, whose holdout "
        f"half is unlabelled (target is NaN there by design). Call "
        f"split_off_unlabelled to separate the labelled rows from the "
        f"holdout, then fit on the labelled split. If instead these NaNs are "
        f"genuine missing labels, drop those rows before fitting."
    )


async def _get_pinned_holdout_uids(
    ledger: Ledger,
    dataset_ref: str,
) -> np.ndarray | None:
    """Return pinned holdout ``_row_uid`` values for *dataset_ref*.

    Pins are scoped per source dataset: uid values are a per-frame
    namespace (each frame gets its own arange), so a pin written while
    probing dataset B must never select rows of dataset A, their uid
    values overlap numerically. Returns None when no usable pin exists
    (missing, tombstoned, or empty, an empty pin would vacuously pass
    ``np.isin(...).all()`` and produce a 0-row holdout).
    """
    try:
        registry = await ledger.get("_holdout_uids")
    except KeyError:
        return None
    if not isinstance(registry, dict):
        return None
    uids = registry.get(dataset_ref)
    if uids is None or len(uids) == 0:
        return None
    import numpy as np

    return np.asarray(uids)


async def _store_pinned_holdout_uids(
    ledger: Ledger,
    dataset_ref: str,
    uids: np.ndarray,
) -> None:
    """Persist holdout ``_row_uid`` values for *dataset_ref*.

    Pinning by row uid (not positional index) keeps the holdout stable
    even when an FE tool re-sorts the frame between iterations.
    """
    import numpy as np

    uids = np.sort(np.asarray(uids))
    try:
        registry = await ledger.get("_holdout_uids")
    except KeyError:
        registry = None
    registry = dict(registry) if isinstance(registry, dict) else {}
    registry[dataset_ref] = uids
    await ledger.put("_holdout_uids", registry)

    try:
        results_dir = await ledger.get("_config_results_dir")
    except KeyError:
        results_dir = None
    if results_dir:
        import pathlib
        import re as _re

        oofs_dir = pathlib.Path(results_dir) / "oofs"
        oofs_dir.mkdir(parents=True, exist_ok=True)
        slug = _re.sub(r"[^A-Za-z0-9_-]", "_", dataset_ref)
        np.save(oofs_dir / f"holdout_uids__{slug}.npy", uids)
        logger.info(
            "Persisted holdout_uids__%s.npy (%d uids)",
            slug,
            len(uids),
        )


async def _clear_pinned_holdout_uids(ledger: Ledger) -> None:
    """Tombstone every pinned holdout (after uids were regenerated).

    Clearing all refs (not just one) is deliberately conservative:
    regenerated arange uids can numerically collide with pins made
    under any ref, and a wrongly-kept pin silently selects wrong rows
    while a wrongly-cleared one merely redraws.
    """
    await ledger.put("_holdout_uids", None)


async def load_or_split_train_test(
    ledger: Ledger,
    dataset_ref: str,
    target_col: str,
    caller: str,
) -> TrainTestSplit:
    """Produce an X/y train/test split for fit_* tools.

    If ``train_data`` and ``test_data`` already exist in the ledger *and*
    their feature columns match what :func:`prepare_tree_features` would
    derive from ``dataset_ref`` right now, reuse them. This lets
    ``resample`` pre-build a leakage-free split (synthetic samples only
    in train) and have the downstream fit_* tool honor it.

    Staleness is detected by column mismatch: if the agent has added or
    dropped features on the source dataset since the pre-existing split
    was written, we fall back to a fresh 80/20 split.
    """
    reused_frames, detect_status = await _read_preexisting_split(
        ledger,
        dataset_ref,
        target_col,
        caller,
    )
    preexisting = reused_frames is not None
    # Set when a pinned holdout existed but could not be reused (rows
    # vanished from the frame) and a fresh holdout was drawn, surfaced
    # in the fit_* message because iteration scores straddling two
    # different holdouts are not comparable.
    holdout_redrawn = False
    # Map the internal detection status to the user-facing provenance
    # string. "stale" is surfaced as "fresh_stale" so the fit_* result
    # message can warn that a prior resample output was silently dropped.
    if preexisting:
        split_status = "reused"
    elif detect_status == "stale":
        split_status = "fresh_stale"
    else:
        split_status = "fresh_no_prior"

    # Write-time invariant maintenance for ``_config_resampled``. The flag
    # is supposed to mean "the current train_data was produced by a
    # resample() call." Resample sets it; until this fix, nothing cleared
    # it, so once any fit_* tool produced a fresh non-resampled split
    # (after FE invalidated the cached resampled train_data), the flag
    # stayed sticky and the L1 guard ``reject_stack_if_resampled`` kept
    # false-positive-refusing stack_models on a clean live split. The
    # 2026-05-26-19:35 F1 run hit this loop three times.
    #
    # When this function returns a fresh split (stale or no-prior), the
    # caller is about to overwrite train_data/test_data with a non-
    # resample-origin split, so the flag no longer applies. Clear it now,
    # in the one place that owns the resource. Setters elsewhere, only
    # resample(), set it again next time they run. The invariant becomes
    # bidirectional and every downstream reader gets a flag that means
    # what it says without each having to re-validate against live state.
    #
    # The ledger is a versioned store with no native delete; ``put(key,
    # None)`` is the conventional tombstone. Existing readers already
    # treat both KeyError and a falsy value (``if not config``) as "no
    # resample state," so the tombstone is interpreted correctly without
    # any reader changes.
    if split_status != "reused":
        keys = await ledger.list_keys()
        if "_config_resampled" in keys:
            await ledger.put("_config_resampled", None)

    # Group column lookup used by both reused and fresh-split paths.
    group_col = await get_group_col(ledger)
    source_df_for_groups: pd.DataFrame | None = None

    if reused_frames is not None:
        train_df, test_df = reused_frames
        y_train_raw = train_df[target_col]
        y_test_raw = test_df[target_col]
        _assert_target_not_nan(y_train_raw, target_col, dataset_ref, caller)
        _assert_target_not_nan(y_test_raw, target_col, dataset_ref, caller)
        y_train, encoder = _auto_encode_target(y_train_raw)
        if encoder is not None:
            y_test = pd.Series(
                encoder.transform(y_test_raw),
                index=y_test_raw.index,
                name=y_test_raw.name,
            )
        else:
            y_test = y_test_raw
        feature_cols, _, has_cat = prepare_tree_features(
            train_df,
            {target_col},
            caller=caller,
        )
        x_train = train_df[feature_cols]
        x_test = test_df[feature_cols]
        # Reused-split path: prefer pulling groups from the reused
        # train_data frame so the values are aligned to x_train's
        # index even if resample reordered rows.
        if group_col and group_col in train_df.columns:
            source_df_for_groups = train_df
    else:
        df = await ledger.get(dataset_ref)
        # Leakage guard: external-augmentation rows must never enter a naive
        # eval holdout. If augment_with_external tagged rows here and
        # build_augmented_split hasn't consumed them into train_data /
        # test_data (forgotten, or invalidated by later FE), a fresh
        # stratified/group split would scatter external rows into the
        # held-out set and inflate the score against an off-distribution
        # holdout. Refuse and point at the terminal split tool.
        from governor_ds_tools.tools.cleaning import (
            _AUGMENT_SPLIT_VALUE,
            _SPLIT_MARKER_COLUMN,
        )

        if (
            _SPLIT_MARKER_COLUMN in df.columns
            and (df[_SPLIT_MARKER_COLUMN] == _AUGMENT_SPLIT_VALUE).any()
        ):
            raise ValueError(
                f"{caller}: {dataset_ref!r} still carries external-augmentation "
                f"rows (_split='{_AUGMENT_SPLIT_VALUE}') that haven't been split. "
                f"A fresh holdout would leak them into evaluation. Call "
                f"build_augmented_split(dataset={dataset_ref!r}) first, it routes "
                f"external rows into training and draws the eval holdout from "
                f"competition rows only. (If you added FE after the last "
                f"build_augmented_split, just re-run it, it's the terminal step.)"
            )
        # Stable row identity: assign uids on first contact so the holdout
        # can be pinned by row identity rather than position
        # (ensure_row_uids clears every stale pin when it regenerates).
        df, uids_created = await ensure_row_uids(ledger, df)
        if uids_created:
            await ledger.put(dataset_ref, df)

        y = df[target_col]
        _assert_target_not_nan(y, target_col, dataset_ref, caller)
        y, encoder = _auto_encode_target(y)
        feature_cols, _, has_cat = prepare_tree_features(
            df,
            {target_col},
            caller=caller,
        )
        x = df[feature_cols]
        cls = _is_classification(y)

        # Pin the holdout by row uid so FE column changes, resampling, and
        # frame re-sorts can't silently shift which rows are held out.
        import numpy as np

        uid_vals = df[_ROW_UID_COLUMN].to_numpy()
        pinned_uids = await _get_pinned_holdout_uids(ledger, dataset_ref)

        isin: np.ndarray | None = None
        if pinned_uids is not None:
            membership = np.isin(uid_vals, pinned_uids)
            if int(membership.sum()) == len(pinned_uids):
                isin = membership
            else:
                holdout_redrawn = True
                logger.warning(
                    "%s: pinned holdout uids no longer all present in %r "
                    "(%d of %d found), drawing a fresh holdout",
                    caller,
                    dataset_ref,
                    int(membership.sum()),
                    len(pinned_uids),
                )

        if isin is not None:
            pos = np.flatnonzero(isin)
            # Order the holdout by uid: deterministic across iterations
            # regardless of the frame's current sort.
            test_pos = pos[np.argsort(uid_vals[pos], kind="stable")]
            x_train = x.iloc[~isin]
            y_train = y.iloc[~isin]
            logger.info(
                "%s: reusing pinned holdout uids (%d test rows)",
                caller,
                len(test_pos),
            )
            if group_col and group_col in df.columns:
                source_df_for_groups = df
        elif group_col and group_col in df.columns:
            groups = df[group_col]
            splitter = GroupShuffleSplit(
                n_splits=1,
                test_size=0.2,
                random_state=42,
            )
            train_idx, test_idx = next(splitter.split(x, y, groups=groups))
            test_pos = test_idx[np.argsort(uid_vals[test_idx], kind="stable")]
            x_train = x.iloc[train_idx]
            y_train = y.iloc[train_idx]
            source_df_for_groups = df
            if _is_classification(y):
                train_classes = set(pd.Series(y_train).unique())
                test_classes = set(pd.Series(y.iloc[test_pos]).unique())
                missing_in_train = test_classes - train_classes
                missing_in_test = train_classes - test_classes
                if missing_in_train or missing_in_test:
                    raise ValueError(
                        f"Group-disjoint holdout produced a degenerate "
                        f"class distribution: classes "
                        f"{sorted(missing_in_train) or sorted(missing_in_test)} "
                        f"appear on only one side of the split. "
                        f"GroupShuffleSplit can't stratify on y; "
                        f"with --group-col '{group_col}' the minority "
                        f"class is concentrated in too few groups. "
                        f"Either drop --group-col, choose a different "
                        f"group_col with more even class spread, or "
                        f"increase the dataset's class diversity."
                    )
            await _store_pinned_holdout_uids(
                ledger,
                dataset_ref,
                uid_vals[test_pos],
            )
        else:
            stratify = y if cls else None
            train_pos, raw_test_pos = train_test_split(
                np.arange(len(df)),
                test_size=0.2,
                random_state=42,
                stratify=stratify,
            )
            test_pos = raw_test_pos[np.argsort(uid_vals[raw_test_pos], kind="stable")]
            x_train = x.iloc[train_pos]
            y_train = y.iloc[train_pos]
            await _store_pinned_holdout_uids(
                ledger,
                dataset_ref,
                uid_vals[test_pos],
            )

        # The holdout frames carry the row uids as their index so OOF
        # persistence hashes row identity in holdout order, comparable
        # across iterations and runs, sensitive to misalignment.
        test_index = pd.Index(uid_vals[test_pos])
        x_test = x.iloc[test_pos].set_axis(test_index, axis=0)
        y_test = y.iloc[test_pos].set_axis(test_index, axis=0)

    if encoder is not None:
        await ledger.put(f"{target_col}_encoder", encoder)

    # Align groups to x_train rows. ``.loc`` preserves the index that
    # GroupShuffleSplit selected via ``.iloc(train_idx)``; in the
    # reused-split path resample may have shuffled rows but kept
    # original indices, which loc still resolves correctly. Duplicate
    # indices (theoretically possible if a future resample writer
    # preserves them) would cause loc to fan out and break length
    # alignment, so guard against it before returning.
    groups_train: pd.Series | None = None
    if source_df_for_groups is not None and group_col is not None:
        try:
            groups_train = source_df_for_groups.loc[x_train.index, group_col]
        except KeyError:
            groups_train = None
        if groups_train is not None and len(groups_train) != len(x_train):
            groups_train = groups_train[~groups_train.index.duplicated(keep="first")]
        if groups_train is not None and len(groups_train) != len(x_train):
            # Still mismatched, defensively drop rather than return
            # corrupted groups; CV tools fall back to non-group folds.
            groups_train = None

    # Whether the resample flag is still live AFTER any Fix D clearance
    # above. We re-read here because Fix D only clears on non-reused
    # paths, on a reused path the flag's state from before the call
    # is preserved, and that's exactly what we want to surface.
    cached_is_resampled = False
    if split_status == "reused":
        try:
            resample_config = await ledger.get("_config_resampled")
        except KeyError:
            resample_config = None
        cached_is_resampled = bool(resample_config)

    return TrainTestSplit(
        x_train=x_train,
        x_test=x_test,
        y_train=y_train,
        y_test=y_test,
        has_cat=has_cat,
        encoder=encoder,
        reused_split=preexisting,
        split_status=split_status,
        groups_train=groups_train,
        cached_is_resampled=cached_is_resampled,
        holdout_redrawn=holdout_redrawn,
    )


def format_split_note(split: TrainTestSplit) -> str:
    """Render the split provenance for inclusion in a fit_* result message.

    The goal is that the specialist can verify at a glance whether its
    resample output actually reached training. A silent fall-back to a
    fresh split after drift has masked SMOTE work in prior runs, the
    ``fresh_stale`` branch surfaces that case loudly so the agent knows
    to re-call resample as the last FE step.
    """
    train_rows = len(split.x_train)
    test_rows = len(split.x_test)
    if split.split_status == "reused":
        # Differentiate between "reused the resample output" and "reused
        # a fresh non-resampled split that some prior fit_* cached." The
        # old code labelled both as "resample'd split", the 2026-05-27-
        # 01:35 F1 run agent read that label, assumed resample was live,
        # and didn't retry stack_models on a recoverable schema error.
        if split.cached_is_resampled:
            label = "reused resample'd split"
        else:
            label = "reused cached split (not resampled)"
        return f" ({label}: train={train_rows:,}, test={test_rows:,})"
    redraw_note = ""
    if split.holdout_redrawn:
        redraw_note = (
            ", WARNING: the pinned holdout could not be reused (some of "
            "its rows are no longer in the dataset, e.g. after a row-"
            "dropping step) so a FRESH holdout was drawn. Scores from "
            "before this fit were computed on different rows and are NOT "
            "comparable; treat this fit as a new baseline"
        )
    if split.split_status == "fresh_stale":
        return (
            f" (fresh 80/20 split: train={train_rows:,}, test={test_rows:,} "
            f",  WARNING: pre-existing train_data existed but was stale "
            f"(features drifted since resample). Any SMOTE work was "
            f"silently discarded; call resample again as the last FE step "
            f"if you want it to land{redraw_note})"
        )
    return (
        f" (fresh 80/20 split: train={train_rows:,}, test={test_rows:,}; "
        f"no pre-existing resample split{redraw_note})"
    )


# ---------------------------------------------------------------------------
# OOF prediction persistence
# ---------------------------------------------------------------------------


async def _qualified_oof_name(
    ledger: Ledger,
    base_name: str,
) -> tuple[str, int | None]:
    """Return ``(iteration-qualified name, iteration number)``.

    When ``_modeling_iteration`` is set in the ledger, returns e.g.
    ``("fit_catboost_iter2", 2)``.  Otherwise ``(base_name, None)``.
    """
    try:
        iter_n = await ledger.get("_modeling_iteration")
    except KeyError:
        return base_name, None
    if iter_n is None:
        return base_name, None
    return f"{base_name}_iter{iter_n}", int(iter_n)


async def persist_oof_predictions(
    ledger: Ledger,
    *,
    fit_tool: str,
    y_test: Any,
    y_pred: Any,
    y_proba: Any | None,
    score: float,
    metric_name: str,
    model: Any = None,
    feature_columns: list[str] | None = None,
    is_classification: bool = True,
) -> None:
    """Save held-out predictions to the ledger for cross-model stacking.

    Stores predictions under ``_oof_{fit_tool}`` and updates the manifest
    at ``_oof_manifest`` so downstream tools (``logit_stack``,
    ``diversity_report``) can discover all available OOF arrays.

    When ``model`` and ``feature_columns`` are provided and an
    ``unlabelled_test`` key exists in the ledger (unlabeled competition
    test set, placed there by ``split_off_unlabelled``), the function
    also runs ``predict`` / ``predict_proba`` on that data and stores
    the results as ``pred_pred`` / ``pred_proba`` alongside the OOF
    arrays. This enables ``logit_stack`` to produce blended submissions.
    """
    import numpy as np

    n_rows = len(y_test)
    # Ordered hash: position i must mean the same row across every array
    # that claims this hash. (A sorted hash let same-size RangeIndexes
    # from different row orderings "match" and stack misaligned arrays.)
    row_id_hash = ordered_row_id_hash(y_test.index)

    qualified_name, iter_n = await _qualified_oof_name(ledger, fit_tool)

    entry: dict[str, Any] = {
        "fit_tool": fit_tool,
        "n_rows": n_rows,
        "row_id_hash": row_id_hash,
        "metric_name": metric_name,
        "score": round(score, 6),
        "has_proba": y_proba is not None,
    }
    if iter_n is not None:
        entry["iteration"] = iter_n

    oof_key = f"_oof_{qualified_name}"
    oof_data: dict[str, Any] = {
        "y_pred": np.asarray(y_pred),
        "y_test": np.asarray(y_test),
    }
    if y_proba is not None:
        oof_data["y_proba"] = np.asarray(y_proba)

    # --- Prediction-data path (unlabeled competition test set) ---
    if model is not None and feature_columns is not None:
        try:
            pred_df = await ledger.get("unlabelled_test")
        except KeyError:
            pred_df = None

        if pred_df is not None:
            import pandas as pd

            if isinstance(pred_df, pd.DataFrame):
                available_cols = [c for c in feature_columns if c in pred_df.columns]
                if available_cols == feature_columns:
                    x_pred = pred_df[feature_columns]
                    if not _handles_native_categoricals(model):
                        x_pred = encode_categoricals_as_codes(x_pred)
                    try:
                        oof_data["pred_pred"] = np.asarray(model.predict(x_pred))
                    except Exception:
                        logger.warning(
                            "persist_oof_predictions: predict on prediction_data failed for %s",
                            fit_tool,
                            exc_info=True,
                        )
                    if is_classification:
                        predict_proba_fn = getattr(model, "predict_proba", None)
                        if callable(predict_proba_fn):
                            try:
                                oof_data["pred_proba"] = np.asarray(
                                    predict_proba_fn(x_pred),
                                )
                            except Exception:
                                logger.warning(
                                    "persist_oof_predictions: predict_proba on "
                                    "prediction_data failed for %s",
                                    fit_tool,
                                    exc_info=True,
                                )

                    if "pred_pred" in oof_data or "pred_proba" in oof_data:
                        entry["n_pred_rows"] = len(pred_df)
                        entry["pred_row_id_hash"] = ordered_row_id_hash(
                            pred_df.index,
                        )
                else:
                    logger.warning(
                        "persist_oof_predictions: prediction_data missing columns "
                        "for %s, skipping pred arrays",
                        fit_tool,
                    )

    await ledger.put(oof_key, oof_data)

    try:
        manifest: dict[str, Any] = await ledger.get("_oof_manifest")
    except KeyError:
        manifest = {"n_rows": n_rows, "row_id_hash": row_id_hash, "models": {}}

    manifest["models"][qualified_name] = entry
    await ledger.put("_oof_manifest", manifest)
