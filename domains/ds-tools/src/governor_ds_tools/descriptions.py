"""The description each tool lists to the model.

Ported verbatim from GOVERNOR's ``server.py`` (``_TOOL_DESCRIPTIONS``), which
built the schema the agent saw. The when-to-call guidance stays in the
domain pack's phase prompts.
"""

from __future__ import annotations

__all__ = ["TOOL_DESCRIPTIONS"]

TOOL_DESCRIPTIONS: dict[str, str] = {
    "list_datasets": "List all datasets in the ledger with shape and column info.",
    "get_stats": "Compute summary statistics for a dataset.",
    "plot_corr": "Compute correlation matrix and rank top pairs. Pass `columns` (list of column names) to restrict the matrix to a subset — required when the dataset has more than ~50 numeric columns to avoid memory and performance issues.",
    "detect_sentinels": (
        "Scan columns for suspicious literal values that may be missing-value "
        "sentinels (e.g. -9, 0, '?', 'NA'). Reports only — does not mutate."
    ),
    "diagnose_train_test_split": (
        "Classify a train/test split as STRATIFIED-RANDOM (rows split "
        "row-by-row within a fine-grained unit) vs GROUPED (whole units "
        "held out), and recommend safe group_cols for add_group_stats."
    ),
    "impute_nulls": (
        "Impute missing values in the dataset. Accepts treat_values_as_null "
        "to coerce explicit sentinels (e.g. [0, -9]) to NaN before imputation."
    ),
    "impute_knn": (
        "KNN-impute missing values using k-nearest-neighbors on the other "
        "numeric columns. Prefer over impute_nulls for high-missingness "
        "columns where mode/median collapses the distribution."
    ),
    "replace_values": (
        "Replace literal values in a column with NaN (default) or a target "
        "value. Use for sentinel cleanup when cast_dtype can't reach the "
        "value, or to remap categorical labels."
    ),
    "winsorize_columns": (
        "Clip numeric column tails by percentile (lower_quantile / "
        "upper_quantile, e.g. 0.01/0.99) OR by hard limits (clip_min / "
        "clip_max). Use to cap extreme outliers when replace_values can't "
        "match a range and log_transform reshapes rather than clips."
    ),
    "add_percentile_indicator": (
        "Add a binary 0/1 flag column marking rows where a numeric "
        "column is above/below a quantile (e.g. quantile=0.99, "
        "direction='above' for top 1%) OR an explicit threshold. "
        "Pair with winsorize_columns: indicator FIRST to preserve the "
        "extreme-tail signal as a feature, then winsorize to clip the "
        "source column."
    ),
    "drop_columns": "Drop columns from the dataset.",
    "binarize_target": (
        "Collapse a multi-class target into 0/1. Use when K≥3 with severe "
        "minority imbalance at small n_train — the K-class framing may not "
        "be learnable at that scale. Original column preserved as "
        "{column}_orig."
    ),
    "cast_dtype": (
        "Cast a column to a different dtype (datetime, int, float, str, "
        "category). With errors='coerce' this ALSO unifies mixed string "
        "representations ('0' and '0.0' both become 0.0) and coerces sentinel "
        "strings like '?' or 'NA' to NaN — one call handles typing + sentinel "
        "cleanup together. Call impute_nulls next to fill the NaNs it produces."
    ),
    "concat_train_test": (
        "Combine a labelled training frame with an unlabelled holdout into a "
        "single panel for transductive FE. Use when diagnose_train_test_split "
        "returned STRATIFIED-RANDOM. Target NaN on holdout half; '_split' "
        "marker column added. Reverse with split_off_unlabelled before resample."
    ),
    "augment_with_external": (
        "Row-STACK a same-schema *labelled* external dataset onto the primary "
        "frame (extra training rows), as opposed to merge_datasets which "
        "column-joins (extra features). Use when an auxiliary table shares the "
        "observation schema AND carries the target — e.g. the original real-"
        "world dataset a synthetic competition was derived from. External rows "
        "are tagged _split='augment' so they flow through all downstream FE with "
        "the competition rows; build_augmented_split is the terminal step that "
        "keeps them out of the eval holdout. Harmonizes to the primary schema "
        "and can add an is_external 0/1 feature. Run after concat_train_test "
        "(if used) and before FE."
    ),
    "split_off_unlabelled": (
        "Reverse concat_train_test before Modeling. Partitions the unified "
        "frame back into a labelled 'dataset' and an unlabelled holdout, "
        "preserving all engineered features on both halves."
    ),
    "re_concat": (
        "Re-unify labelled + unlabelled after a Modeling backtrack to FE. "
        "Call FIRST on FE re-entry, before any new FE. Lets further "
        "transductive FE run once instead of being duplicated across halves."
    ),
    "one_hot_encode": "One-hot encode categorical columns.",
    "create_interaction_term": "Create a new feature from two columns.",
    "create_formula_column": (
        "Compute a new column from a multi-column arithmetic formula "
        "(+, -, *, /, **, parentheses) with scalar constants. Where "
        "create_interaction_term only handles two-column binary ops, "
        "this evaluates a free-form expression — e.g. "
        "'TyreLife / (20*Compound_SOFT + 30*Compound_MEDIUM)'. Column "
        "names with spaces wrap in backticks."
    ),
    "add_polynomial_features": (
        "Bulk polynomial + interaction expansion via sklearn's "
        "PolynomialFeatures. Pass a subset of numeric columns (typically "
        "the top-importance features) and a degree; produces squared/cubed "
        "terms and all cross-products in one call instead of N separate "
        "create_interaction_term / create_formula_column calls. Use "
        "degree=2 by default, interaction_only=True to drop self-terms. "
        "Refuses when the expected output exceeds max_new_features "
        "(default 500) so a careless 30-column degree-3 call doesn't "
        "silently add 5,000 features."
    ),
    "add_binned_feature": (
        "Discretize a numeric column into bucket codes ({col}_binned). "
        "Strategies: quantile (equal-frequency), uniform (equal-width), "
        "custom (caller-supplied bin_edges). Captures nonlinear threshold "
        "effects, e.g. clinical age buckets <45/45-55/55-65/65+."
    ),
    "add_missing_indicator": (
        "Add {col}_missing binary flags for the listed columns. Run BEFORE "
        "impute_nulls so the 'never recorded' signal is preserved."
    ),
    "scale_features": "Scale numeric features.",
    "label_encode": "Label-encode a string column (e.g. target variable) to integers.",
    "target_encode": "Target-encode categoricals using mean of target per category.",
    "frequency_encode": (
        "Frequency-encode categorical columns: replace each value with its "
        "relative frequency (count / n_rows). Produces a numeric {col}_freq "
        "column per input column. Captures popularity signal without leaking "
        "the target. Pass log1p=True for log-frequency (useful when counts "
        "span orders of magnitude)."
    ),
    "extract_date_features": "Extract calendar features (year, month, day_of_week, is_weekend, etc.) from a date column.",
    "add_lag_features": "Add lag and rolling-window features for a column, sorted by time.",
    "add_trend_features": (
        "Add within-group OLS slope features (value_col regressed on "
        "order_col), one new column per (value_col, group) combination. "
        "Fills the slope/trend gap that neither add_group_stats "
        "(order-agnostic reducers like mean/max) nor add_lag_features "
        "(rolling means) can express — captures how a value is changing "
        "across an ordered axis within each group (e.g. per-stint lap-"
        "time slope on s6e5, per-customer claim-frequency trend, "
        "per-store weekly-sales drift). Refuses the target column in "
        "value_cols and the workflow's CV group_col in group_cols."
    ),
    "log_transform": "Apply log1p transform to columns (or expm1 inverse). Use for right-skewed targets like sales.",
    "merge_datasets": "Merge two datasets on shared columns (left/inner/right/outer join).",
    "aggregate_dataset": (
        "Group a dataset by keys and reduce non-grouped columns (max, sum, "
        "mean, first, any, etc). Use on an auxiliary lookup table that has "
        "multiple rows per join key BEFORE merging — preserves signal that "
        "merge_datasets(on_right_duplicates='first') would silently drop."
    ),
    "add_group_stats": (
        "Add within-group aggregate columns merged back to the dataset "
        "(e.g. per-driver mean lap time, per-customer std claim_amount, "
        "per-store sales max). Computes groupby(group_cols).agg over "
        "value_cols and joins the result back as new features named "
        "{prefix}{value}__{groups}_{agg}. The canonical domain-aware FE "
        "primitive when one row alone misses segment-level norms. "
        "Refuses the target column in value_cols (use target_encode for "
        "that) and the workflow's CV group_col in group_cols (would "
        "produce all-NaN test features)."
    ),
    "resample": (
        "Rebalance a classification training split. Splits the dataset 80/20 "
        "(stratified, random_state=42), resamples the training portion only, "
        "and stores 'train_data' + 'test_data'. Subsequent fit_* calls reuse "
        "this split, so synthetic samples never leak into held-out "
        "evaluation. Methods: smote (requires numeric features), "
        "random_oversample, random_undersample."
    ),
    "build_augmented_split": (
        "Terminal split for an external-augmented frame (in place of "
        "split_off_unlabelled / resample). Consumes the _split-marked frame "
        "from augment_with_external: routes 'augment' rows into 'train_data' "
        "and draws the eval holdout ('test_data') from competition rows ONLY, "
        "so the held-out score stays on the deployment distribution and never "
        "sees external rows. Peels any unlabelled 'test' rows to "
        "unlabelled_output. Honors _config_group_col for a group-disjoint "
        "holdout. Run as the last FE step before Modeling."
    ),
    "restore_unresampled_split": (
        "Clear any resample-produced train/test split so the next fit_* "
        "draws a fresh non-oversampled stratified 80/20. Engine-only — "
        "invoked automatically on Modeling → Tuning success transitions "
        "so stack_models / blend_models / optuna_search can run without "
        "OOF leakage from synthetic minority rows."
    ),
    "fit_xgboost": "Train an XGBoost model. Stored as 'model' and 'model_xgboost'.",
    "fit_lightgbm": "Train a LightGBM model. Stored as 'model' and 'model_lightgbm'.",
    "fit_catboost": "Train a CatBoost model. Stored as 'model' and 'model_catboost'.",
    "fit_random_forest": (
        "Train a sklearn RandomForest (bagging ensemble). Preferred baseline for "
        "small tabular data (n_train < ~2000) where gradient boosting overfits. "
        "Stored as 'model' and 'model_random_forest'."
    ),
    "fit_seed_ensemble": (
        "Train N copies of the same model family (xgboost/lightgbm/catboost/"
        "random_forest) with different random seeds and average their "
        "predictions. Cheap variance reduction on a single strong baseline — "
        "typical gain 0.002-0.004 on rank-based metrics. Use AFTER "
        "hyperparameter search has settled the shared params. Stored as "
        "'model' and 'model_seed_ensemble'."
    ),
    "fit_decision_tree": (
        "Train a sklearn DecisionTree — single interpretable tree. Useful as a "
        "very-small-data baseline or as an ensemble member with different "
        "inductive bias. Stored as 'model' and 'model_decision_tree'."
    ),
    "fit_histgb": (
        "Train a sklearn HistGradientBoosting model. Different regularization "
        "from XGBoost/LightGBM/CatBoost gives partially decorrelated predictions "
        "(typical rho ~0.94-0.96 vs other GBDTs). Zero extra dependencies. "
        "Stored as 'model' and 'model_histgb'."
    ),
    "fit_knn": (
        "Train a StandardScaler + KNeighbors pipeline. Weakest standalone model "
        "but maximal diversity — prediction errors are structurally different from "
        "any tree or linear model (typical rho ~0.85 vs GBDTs). Valuable as a "
        "stack/blend component precisely because it's weak in an uncorrelated way. "
        "Use model_key to fit multiple k-values in one iteration (e.g. "
        "model_key='model_knn_k3', 'model_knn_k30') — each gets its own ledger "
        "slot and OOF array. Stored as 'model' and the model_key (default 'model_knn')."
    ),
    "fit_logistic_regression": (
        "Train a StandardScaler + LogisticRegression pipeline. Classification-only. "
        "Strong small-data baseline and a useful ensemble member (linear inductive "
        "bias composes well with trees). Stored as 'model' and 'model_logistic_regression'."
    ),
    "fit_mlp": (
        "Train a StandardScaler + MLPClassifier pipeline (sklearn neural net). "
        "Classification-only. The primary non-tree base for stack diversity: GBMs "
        "cluster at rho~0.97 correlation in stacking, so adding another GBM contributes "
        "almost no diversity; an MLP at AUC 0.88-0.90 typically lifts a GBM-only "
        "stack by 0.002-0.005 because its prediction errors are structurally "
        "different. Defaults: hidden=(128, 64), early_stopping, alpha=0.001. The "
        "StandardScaler runs inside the Pipeline so CV folds get leak-free scaling. "
        "Use model_key to fit multiple MLP architectures in one iteration. "
        "Stored as 'model' and the model_key (default 'model_mlp')."
    ),
    "fit_realmlp": (
        "Train a PyTabKit RealMLP-TD classifier (Holzmüller et al., NeurIPS 2024). "
        "Classification-only. The STRONG non-tree base for ensemble diversity — "
        "competitive with tuned GBMs as a single model on tabular benchmarks, no "
        "per-dataset HPO required. Use when a GBM stack has plateaued and the "
        "pairwise correlations between bases are above ~0.96. RealMLP normalizes "
        "its own inputs (no Pipeline wrapping). Defaults: n_cv=1 (single fit). "
        "Stored as 'model' and 'model_realmlp'."
    ),
    "fit_tabm": (
        "Train a PyTabKit TabM classifier (Gorishniy et al., ICLR 2025) — an "
        "MLP with k parameter-efficient sub-models averaged internally. "
        "Classification-only. The SECOND strong neural base: call it alongside "
        "fit_realmlp, not instead of it — the two architectures decorrelate "
        "from each other as well as from GBDTs. Defaults: arch_type='tabm-mini', "
        "tabm_k=32, n_blocks=3, n_epochs=40, patience=4, batch_size=512, "
        "n_cv=1. Normalizes its own inputs (no Pipeline wrapping). "
        "Stored as 'model' and 'model_tabm'."
    ),
    "fit_linear_regression": (
        "Train a StandardScaler + LinearRegression pipeline for regression targets. "
        "Regression-only. Supports regularization='none' (OLS) | 'ridge' (L2, default) | "
        "'lasso' (L1) | 'elasticnet'. Primary value is stack_models diversity when "
        "gradient boosters have saturated on the same feature space — linear inductive "
        "bias produces uncorrelated errors. Stored as 'model' and 'model_linear_regression'."
    ),
    "grid_search": "Run GridSearchCV over XGBoost. Stored as 'model' and 'model_xgboost'.",
    "optuna_search": "Bayesian hyperparameter optimization using Optuna. Model-agnostic (xgboost, lightgbm, catboost). Searches a comprehensive param space automatically.",
    "blend_models": "Blend predictions from multiple models (mode='average' for proba-averaging, 'rank_average' for rank-averaged predictions). Use ledger keys like 'model_xgboost', 'model_lightgbm', 'model_catboost'.",
    "hill_climb_ensemble": (
        "Greedy hill-climbing ensemble over OOF predictions: iteratively "
        "adds the model that maximizes holdout metric. Models can be "
        "selected multiple times. Pass model names as shown by "
        "diversity_report (e.g. ['fit_lightgbm', 'fit_catboost', "
        "'fit_realmlp']). Also accepts ledger keys like 'model_lightgbm'."
    ),
    "logit_stack": (
        "Cross-model logit stacking: builds a meta-learner (LogisticRegression "
        "for classification, Ridge for regression) over logit-transformed OOF "
        "predictions from all models fit during this run. OOF predictions are "
        "saved automatically by each fit_* call. Pass models=None to use all "
        "available, or specify a subset. Set load_prior_oofs=true to also "
        "include OOF arrays from prior runs (results/*/oofs/) for cross-run "
        "stacking — dramatically increases diversity."
    ),
    "diversity_report": (
        "Pairwise Spearman correlation between all OOF predictions, plus "
        "leave-one-out marginal contribution. Helps decide whether adding "
        "another model variant adds diversity or is redundant."
    ),
    "rank_average_ensembles": (
        "Rank-average the holdout outputs of two or more fitted ensembles "
        "(default: logit_stack + hill_climb). They combine the same base "
        "OOFs by different mechanisms, so averaging their per-row RANKS "
        "smooths the residual disagreement — a cheap final polish. Also "
        "rank-averages the paired unlabeled-test arrays into "
        "'rank_average_pred' for generate_submission. CAUTION: outputs are "
        "averaged ranks, NOT calibrated probabilities — only ranking "
        "metrics (roc_auc, average_precision) are meaningful on them."
    ),
    "stack_models": "Build a stacking ensemble: OOF predictions from base models + meta-learner (LogisticRegression/Ridge). Superior to simple blending.",
    "blend_iteration_models": (
        "Blend the best model from each prior FE->Modeling iteration "
        "(archived as '_iteration_best_model_*'). Each was fit on a "
        "different feature set, so the blend captures decorrelation the "
        "within-iteration stack_models can't reach. Meta-learner: "
        "logistic (default) / rank_average / isotonic."
    ),
    "archive_iteration_best_model": (
        "Engine-internal: snapshot the current best_model into a "
        "versioned archive slot at each Modeling-phase exit. Not for "
        "direct specialist use."
    ),
    "train_final_model": "Retrain a model on 100% of data (no train/test split).",
    "optimize_threshold": (
        "Post-hoc classification calibration: find per-class probability "
        "weights that maximize a threshold-dependent metric on the held-"
        "out test set. Wraps the model in a ThresholdAdjustedModel that "
        "applies the weights at predict time. Useful when class imbalance "
        "caps minority-class recall. Requires predict_proba. "
        "'metric' accepts only balanced_accuracy / f1_macro / f1_weighted "
        "— threshold-independent metrics (roc_auc, log_loss, "
        "average_precision) cannot be optimized this way. If your workflow "
        "targets roc_auc, OMIT the metric arg."
    ),
    "cross_val": "Run cross-validation and return scores.",
    "calc_metrics": (
        "Compute classification or regression metrics on the held-out split. "
        "Optional breakdown_by='<column>' adds a per-group table of the "
        "configured target metric plus task-appropriate distribution fields "
        "(positive-class rate / per-class rates / target mean+std) and flags "
        "any group whose target distribution diverges from the rest by more "
        "than the regime threshold — the failure mode where the model uses "
        "the column as an implicit regime indicator and overall metric "
        "looks fine while one slice collapses. Use on any categorical "
        "column suspected of carrying a regime signal (Year, Region, "
        "device_type, etc.). max_breakdown_cardinality (default 50) caps "
        "the unique-value count; raise it for deliberately fine breakdowns."
    ),
    "generate_submission": (
        "Write a competition submission CSV from blended predictions. "
        "Maps the prediction array (default 'logit_stack_pred') back to "
        "the original test-set IDs and writes id_col + prediction_col to "
        "a CSV. The 'id_source' key (default 'test') must point to the "
        "raw test DataFrame in the ledger. For binary classification the "
        "positive-class probability is extracted automatically."
    ),
    "eval_report": (
        "One-call diagnostic dump for the Evaluation phase. "
        "Classification: confusion matrix + per-class precision/recall/F1 "
        "+ ROC and PR curve points + binary calibration curve. "
        "Regression: residual stats + absolute-residual quartiles + "
        "quantile-quantile calibration. Structured artifact written to "
        "ledger key 'eval_report'; human-readable summary in the result "
        "message."
    ),
    "feature_importance": "Extract and rank feature importance from a trained tree model.",
    "drop_low_importance_features": (
        "Drop features below a model.feature_importances_ threshold (or keep "
        "only top-N). Requires a fit tree model in the ledger. Protect columns "
        "via the 'protect' list. Reduces feature bloat between "
        "FeatureEngineering cycles."
    ),
    # Forecasting
    "fit_prophet": "Train a Prophet model for time-series forecasting.",
    "fit_arima": "Train an ARIMA model (auto-ARIMA if no order given).",
    "fit_xgboost_ts": "Train XGBoost with lag/rolling features for time series.",
    "cross_val_ts": "Time-series cross-validation with expanding window.",
    "calc_forecast_metrics": "Compute forecasting metrics: MAE, RMSE, RMSLE, MAPE, SMAPE.",
}
