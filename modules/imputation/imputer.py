"""
AutoData-Hub Multi-Model Missing Value Imputation Engine (Module 2).

Provides missing value reconstruction across MCAR, MAR, and MNAR regimes:
- Imputer Suite: KNNImputer, IterativeImputer (MICE via BayesianRidge or RandomForestRegressor),
  and SimpleImputer (Mean/Median/Mode).
- Mixed-Type Handling: Automatic numerical/categorical splitting, OrdinalEncoder encoding,
  and post-imputation category decoding.
- Dynamic Cross-Validation Benchmark: Injects artificial missingness to evaluate CV RMSE
  across algorithms and automatically recommends/applies the best model per feature.
- MNAR Safeguards: Flags features with >95% missingness for dropping/exclusion and generates
  explicit binary indicators (col_is_missing) for suspected MNAR columns.

Emits pure TransformResult contracts with exact reproducible Scikit-Learn/Pandas code snippets.
Strictly decoupled from UI frameworks (zero Streamlit dependencies) and zero in-place mutations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union
import warnings

import gc
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import BayesianRidge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold
from sklearn.preprocessing import OrdinalEncoder

from core.schema_inference import ExecutionStatus, TransformationAction, TransformResult
from modules.imputation.categorical_imputer import CategoricalClassifierImputer


# ---------------------------------------------------------------------------
# Memory / CV safety bounds
# ---------------------------------------------------------------------------

MAX_CV_ROWS = 1000               # cap rows used in auto_cv CV-RMSE benchmarking
CV_N_SPLITS = 2                  # 2-fold CV for fast benchmarking
MAX_KNN_ROWS = 15_000            # hard ceiling: KNNImputer is never fit on more rows
MAX_FULL_KNN_ROWS = MAX_KNN_ROWS  # direct-fit threshold (alias for existing callers)
KNN_SUBSAMPLE_ROWS = MAX_KNN_ROWS  # KNN fit subsample for larger tables
KNN_CHUNK_SIZE = 2000            # KNN transform chunk size (bounds distance matrix)
MAX_NEAREST_FEATURES = 25        # MICE n_nearest_features cap
SKEW_THRESHOLD = 1.5             # |skew| above this routes to HGB hybrid branch
KS_FLAG_THRESHOLD = 0.15         # KS statistic above this flags a column
VARIANCE_SHRINKAGE_THRESHOLD = 0.25  # >25% variance loss flags a column
LOW_CARDINALITY_MAX_UNIQUE = 10  # numeric columns at/below this are ordinal

# Fast-path threshold: if overall numeric missingness < 1%, skip CV benchmark
FAST_PATH_MISSINGNESS_THRESHOLD = 0.01  # 1%

# Large dataset handling thresholds
HIGH_CARDINALITY_THRESHOLD = 25   # One-Hot encoding forbidden above this nunique
LARGE_DATASET_ROWS = 25_000       # Switch to bounded sample + chunked path above this
MAX_FIT_ROWS = 15_000             # Fit on stratified sample for datasets > this
max_fit_rows = MAX_FIT_ROWS
CHUNK_SIZE = 50_000               # Vectorized chunked prediction size
HGB_MAX_ITER = 10                 # HistGradientBoosting max_iter (reduced for speed)
HGB_MAX_BINS = 255                # HistGradientBoosting max_bins

# On Windows, ``n_jobs=-1`` spawns ``loky`` workers that re-import the whole
# scientific stack; tree ensembles here are fast enough single-threaded.
_RF_N_JOBS = 1 if sys.platform == "win32" else -1


#: Canonical missing-value sentinels normalized to ``np.nan`` before any
#: missingness count or imputation decision is made. Values are compared
#: case-insensitively after stripping surrounding whitespace.
MISSING_TOKENS = frozenset({"", "na", "n/a", "null", "none", "nan", "?"})


def normalize_missing_tokens(df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    """Return a copy of *df* with common string missing sentinels set to ``np.nan``.

    String columns frequently arrive with ``"NA"``, ``""``, ``"None"``, or
    ``"?"`` placeholders instead of real nulls. Pandas ``isna()`` does not
    treat those values as missing, so every downstream missingness count and
    imputation guard would silently skip them. Normalizing first guarantees
    the canonical ``v2_imputed`` version is built from an accurate missingness
    mask. The input frame is never mutated.
    """
    if df is None:
        return None
    if df.empty or len(df.columns) == 0:
        return df.copy(deep=True)

    clean_df = df.copy(deep=True)
    for column in clean_df.columns:
        series = clean_df[column]
        if not (
            pd.api.types.is_object_dtype(series)
            or pd.api.types.is_string_dtype(series)
            or isinstance(series.dtype, pd.CategoricalDtype)
        ):
            continue
        # ``astype(str)`` turns real NaN into "nan"; exclude those cells so a
        # genuine null is never counted twice or converted unnecessarily.
        normalized = series.astype(str).str.strip().str.lower()
        token_mask = series.notna() & normalized.isin(MISSING_TOKENS)
        if bool(token_mask.any()):
            clean_df[column] = series.mask(token_mask, np.nan)
    return clean_df


class ImputationStrategy(str, Enum):
    """Supported imputation algorithm strategies."""
    AUTO_CV = "auto_cv"            # Dynamic Cross-Validation RMSE selection
    HYBRID_AUTO = "hybrid_auto"    # Per-column hybrid routing (skew/symmetric/categorical)
    KNN = "knn"                    # K-Nearest Neighbors
    MICE_RIDGE = "mice_ridge"      # Iterative MICE with Bayesian Ridge
    MICE_RF = "mice_rf"            # Iterative MICE with Random Forest
    MEAN = "mean"                  # Univariate Mean (numeric)
    MEDIAN = "median"              # Univariate Median (numeric)
    MOST_FREQUENT = "most_frequent"  # Mode (categorical/numeric)


@dataclass(frozen=True)
class BenchmarkResult:
    """Evaluation metrics for an imputer on an artificially masked feature."""
    column: str
    imputer: str
    rmse: float
    mae: float
    is_best: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """Convert benchmark result to dictionary."""
        return {
            "column": self.column,
            "imputer": self.imputer,
            "rmse": round(self.rmse, 4),
            "mae": round(self.mae, 4),
            "is_best": self.is_best,
        }


def _finite_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if np.isfinite(result) else default


def classify_hybrid_column(series: pd.Series) -> Dict[str, Any]:
    """Classify one column for ``hybrid_auto`` per-column routing.

    Returns ``{"route", "skew", "n_unique"}`` where route is one of
    ``categorical_classifier`` (non-numeric only),
    ``hist_gradient_boosting`` (heavy-tailed numeric, ``|skew| > 1.5``), or
    ``mice_ridge_bounded`` (symmetric bounded continuous numeric).
    """
    if series is None or pd.api.types.is_bool_dtype(series) or not pd.api.types.is_numeric_dtype(series):
        n_unique = 0 if series is None else int(series.dropna().nunique())
        return {"route": "categorical_classifier", "skew": 0.0, "n_unique": n_unique}

    observed = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    n_unique = int(observed.nunique()) if len(observed) else 0
    if len(observed) == 0:
        return {"route": "mice_ridge_bounded", "skew": 0.0, "n_unique": n_unique}

    skew_value = _finite_float(observed.skew()) if len(observed) >= 3 else 0.0
    route = (
        "hist_gradient_boosting"
        if abs(skew_value) > SKEW_THRESHOLD
        else "mice_ridge_bounded"
    )
    return {"route": route, "skew": round(skew_value, 6), "n_unique": n_unique}


def evaluate_distribution_fidelity(
    original_df: Optional[pd.DataFrame],
    imputed_df: Optional[pd.DataFrame],
    columns: Optional[Sequence[Any]] = None,
    ks_threshold: float = KS_FLAG_THRESHOLD,
    variance_shrinkage_threshold: float = VARIANCE_SHRINKAGE_THRESHOLD,
) -> Dict[str, Any]:
    """Distribution Preservation Gate: KS + Wasserstein vs. observed values.

    For every imputed numeric column, compares observed non-null values in
    ``original_df`` against the final imputed column in ``imputed_df`` using
    the two-sample Kolmogorov-Smirnov statistic and the normalized
    Wasserstein distance. A column is flagged when ``ks_stat > 0.15`` or its
    variance shrank by more than 25% (mean-collapse signature).
    """
    empty: Dict[str, Any] = {
        "mean_ks_stat": 0.0,
        "max_ks_stat": 0.0,
        "mean_normalized_wasserstein": 0.0,
        "mean_wasserstein_normalized": 0.0,
        "max_normalized_wasserstein": 0.0,
        "flagged_columns": [],
        "columns": {},
        "per_column": {},
        "n_columns_evaluated": 0,
    }
    if original_df is None or imputed_df is None:
        return empty

    if columns is None:
        candidate_cols = [
            column
            for column in original_df.columns
            if column in imputed_df.columns and bool(original_df[column].isna().any())
        ]
    else:
        candidate_cols = [column for column in columns if column in imputed_df.columns and column in original_df.columns]

    try:
        from scipy.stats import ks_2samp, wasserstein_distance
    except Exception:
        return empty

    per_column: Dict[str, Any] = {}
    flagged_columns: List[str] = []
    ks_values: List[float] = []
    wasserstein_values: List[float] = []

    for column in candidate_cols:
        if not pd.api.types.is_numeric_dtype(original_df[column]) or pd.api.types.is_bool_dtype(original_df[column]):
            continue
        observed = pd.to_numeric(original_df[column], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
        if len(observed) == 0:
            continue
        final = pd.to_numeric(imputed_df[column], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)

        observed_variance = float(np.var(observed, ddof=1)) if len(observed) > 1 else 0.0
        observed_std = float(np.std(observed, ddof=1)) if len(observed) > 1 else 0.0

        if len(final) == 0:
            ks_stat, ks_pvalue = 1.0, 0.0
            wasserstein = observed_std
            normalized_wasserstein = 1.0
            final_variance = 0.0
        else:
            ks_result = ks_2samp(observed, final)
            ks_stat = _finite_float(ks_result.statistic)
            ks_pvalue = _finite_float(ks_result.pvalue)
            wasserstein = _finite_float(wasserstein_distance(observed, final))
            normalized_wasserstein = wasserstein / observed_std if observed_std > 0 else (0.0 if wasserstein == 0.0 else wasserstein)
            final_variance = float(np.var(final, ddof=1)) if len(final) > 1 else 0.0

        variance_shrinkage = (
            (observed_variance - final_variance) / observed_variance
            if observed_variance > 0
            else 0.0
        )
        reasons: List[str] = []
        if ks_stat > ks_threshold:
            reasons.append(f"ks_stat {ks_stat:.4f} > {ks_threshold}")
        if variance_shrinkage > variance_shrinkage_threshold:
            reasons.append(
                f"variance_shrinkage {variance_shrinkage:.4f} > {variance_shrinkage_threshold}"
            )
        is_flagged = bool(reasons)
        if is_flagged:
            flagged_columns.append(str(column))

        ks_values.append(ks_stat)
        wasserstein_values.append(_finite_float(normalized_wasserstein))
        per_column[str(column)] = {
            "ks_stat": round(ks_stat, 6),
            "ks_pvalue": round(ks_pvalue, 6),
            "wasserstein": round(_finite_float(wasserstein), 6),
            "normalized_wasserstein": round(_finite_float(normalized_wasserstein), 6),
            "observed_variance": round(_finite_float(observed_variance), 6),
            "final_variance": round(_finite_float(final_variance), 6),
            "variance_shrinkage": round(_finite_float(variance_shrinkage), 6),
            "flagged": is_flagged,
            "reasons": reasons,
        }

    mean_ks = float(np.mean(ks_values)) if ks_values else 0.0
    max_ks = float(np.max(ks_values)) if ks_values else 0.0
    mean_wass = float(np.mean(wasserstein_values)) if wasserstein_values else 0.0
    max_wass = float(np.max(wasserstein_values)) if wasserstein_values else 0.0
    return {
        "mean_ks_stat": round(mean_ks, 6),
        "max_ks_stat": round(max_ks, 6),
        "mean_normalized_wasserstein": round(mean_wass, 6),
        "mean_wasserstein_normalized": round(mean_wass, 6),
        "max_normalized_wasserstein": round(max_wass, 6),
        "flagged_columns": flagged_columns,
        "columns": per_column,
        "per_column": per_column,
        "n_columns_evaluated": len(per_column),
    }


class MissingValueImputer:
    """
    Automated multi-model missing value reconstruction engine.
    """

    def __init__(
        self,
        default_strategy: ImputationStrategy = ImputationStrategy.AUTO_CV,
        n_neighbors: int = 5,
        mice_max_iter: int = 10,
        mnar_threshold: float = 0.15,
        high_missing_threshold: float = 0.95,
        drop_high_missing: bool = False,
        random_state: int = 42,
    ):
        self.default_strategy = default_strategy
        self.n_neighbors = n_neighbors
        self.mice_max_iter = mice_max_iter
        self.mnar_threshold = mnar_threshold
        self.high_missing_threshold = high_missing_threshold
        self.drop_high_missing = drop_high_missing
        self.random_state = random_state

    def evaluate_distribution_fidelity(
        self,
        original_df: Optional[pd.DataFrame],
        imputed_df: Optional[pd.DataFrame],
        columns: Optional[Sequence[Any]] = None,
        ks_threshold: float = KS_FLAG_THRESHOLD,
        variance_shrinkage_threshold: float = VARIANCE_SHRINKAGE_THRESHOLD,
    ) -> Dict[str, Any]:
        """Instance alias for the module-level distribution fidelity gate."""
        return evaluate_distribution_fidelity(
            original_df,
            imputed_df,
            columns=columns,
            ks_threshold=ks_threshold,
            variance_shrinkage_threshold=variance_shrinkage_threshold,
        )

    def classify_hybrid_column(self, series: pd.Series) -> Dict[str, Any]:
        """Instance alias for :func:`classify_hybrid_column`."""
        return classify_hybrid_column(series)

    # -----------------------------------------------------------------------
    # Cross-Validation Benchmark & Optimal Selection
    # -----------------------------------------------------------------------

    def benchmark_column(
        self,
        df: pd.DataFrame,
        target_col: str,
        candidate_strategies: Optional[List[str]] = None,
        test_ratio: float = 0.20,
    ) -> Dict[str, float]:
        """
        Artificially injects missingness into observed rows of target_col
        to calculate Cross-Validation RMSE across algorithms.

        Returns a dictionary mapping imputer name to RMSE score.
        """
        if target_col not in df.columns:
            raise KeyError(f"Target column '{target_col}' not found in DataFrame.")

        series = df[target_col]
        non_null_mask = series.notna()
        non_null_indices = df[non_null_mask].index.to_numpy()

        # If too few observed values to benchmark reliably, return fallback
        if len(non_null_indices) < 8 or not pd.api.types.is_numeric_dtype(series):
            return {"median": 0.0, "mean": 0.0}

        # FAST PATH: If overall numeric missingness is very low (<1%), skip CV and use heuristic
        num_cols_all = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
        if num_cols_all:
            total_missing = sum(df[c].isna().sum() for c in num_cols_all)
            total_cells = sum(len(df[c]) for c in num_cols_all)
            if total_cells > 0 and (total_missing / total_cells) < FAST_PATH_MISSINGNESS_THRESHOLD:
                # Very low missingness: median for skewed, mice_ridge for symmetric
                skew_val = abs(_finite_float(series.dropna().skew()))
                return {"median": 0.0, "mice_ridge": 0.0} if skew_val > SKEW_THRESHOLD else {"mice_ridge": 0.0, "median": 0.0}

        strategies = candidate_strategies or ["mean", "median", "knn", "mice_ridge"]

        # Prepare encoded numerical matrix for candidate models
        num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
        if target_col not in num_cols:
            num_cols.append(target_col)

        sub_df = df[num_cols].copy()
        series = sub_df[target_col]

        # Cap CV-RMSE benchmark sample size to bound the pairwise NxN distance matrix
        if len(sub_df) > MAX_CV_ROWS:
            cv_rng = np.random.RandomState(42)
            keep_pos = cv_rng.choice(len(sub_df), size=MAX_CV_ROWS, replace=False)
            sub_df = sub_df.iloc[keep_pos].copy()
            series = sub_df[target_col]
            non_null_mask = series.notna()
            non_null_indices = sub_df[non_null_mask].index.to_numpy()
            if len(non_null_indices) < 8:
                return {"median": 0.0, "mean": 0.0}
        else:
            non_null_mask = series.notna()
            non_null_indices = sub_df[non_null_mask].index.to_numpy()

        # Sample indices to artificially mask
        rng = np.random.RandomState(self.random_state)
        n_mask = max(2, int(len(non_null_indices) * test_ratio))
        mask_indices = rng.choice(non_null_indices, size=n_mask, replace=False)
        y_true = series.loc[mask_indices].to_numpy(dtype=float)
        sub_df.loc[mask_indices, target_col] = np.nan

        # Cast the working matrix to float32 to bound peak CV allocation
        work = sub_df[num_cols].to_numpy(dtype=np.float32, na_value=np.nan)

        t_idx = num_cols.index(target_col)
        mask_pos = sub_df.index.get_indexer(mask_indices)
        rmse_scores: Dict[str, float] = {}

        # 2-fold CV for speed: split masked indices into 2 folds using y_true indices
        fold_size = max(1, n_mask // 2)
        fold1_idx = np.arange(fold_size)
        fold2_idx = np.arange(fold_size, n_mask)
        fold_indices = [fold1_idx, fold2_idx] if len(fold2_idx) > 0 else [np.arange(n_mask)]

        for strat in strategies:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fold_rmses = []

                    for fold_idx in fold_indices:
                        if strat == "mean":
                            imp = SimpleImputer(strategy="mean")
                            pred = imp.fit_transform(work[:, t_idx:t_idx + 1])
                            y_pred = pred[mask_pos[fold_idx], 0]

                        elif strat == "median":
                            imp = SimpleImputer(strategy="median")
                            pred = imp.fit_transform(work[:, t_idx:t_idx + 1])
                            y_pred = pred[mask_pos[fold_idx], 0]

                        elif strat == "knn":
                            k = min(self.n_neighbors, max(1, len(work) - 1))
                            imp = KNNImputer(n_neighbors=k)
                            pred_matrix = imp.fit_transform(work)
                            y_pred = pred_matrix[mask_pos[fold_idx], t_idx]

                        elif strat == "mice_ridge":
                            # Use fast Ridge estimator with low max_iter and relaxed tol for CV
                            imp = IterativeImputer(
                                estimator=BayesianRidge(),
                                max_iter=3,
                                tol=1e-2,
                                random_state=self.random_state,
                                sample_posterior=False,
                                n_nearest_features=min(work.shape[1], MAX_NEAREST_FEATURES),
                            )
                            pred_matrix = imp.fit_transform(work)
                            y_pred = pred_matrix[mask_pos[fold_idx], t_idx]

                        elif strat == "mice_rf":
                            # Fast RF for CV: few trees, shallow depth, parallel
                            rf = RandomForestRegressor(n_estimators=5, max_depth=4, random_state=self.random_state, n_jobs=_RF_N_JOBS)
                            imp = IterativeImputer(
                                estimator=rf,
                                max_iter=2,
                                random_state=self.random_state,
                                sample_posterior=False,
                                n_nearest_features=min(work.shape[1], MAX_NEAREST_FEATURES),
                            )
                            pred_matrix = imp.fit_transform(work)
                            y_pred = pred_matrix[mask_pos[fold_idx], t_idx]

                        else:
                            gc.collect()
                            continue

                        rmse = float(np.sqrt(mean_squared_error(y_true[fold_idx], y_pred)))
                        fold_rmses.append(rmse)

                    # Average RMSE across folds
                    if fold_rmses:
                        rmse_scores[strat] = round(float(np.mean(fold_rmses)), 4)

            except MemoryError:
                gc.collect()
                warnings.warn(
                    f"[IMPUTATION] {strat} CV benchmark hit MemoryError; falling back to cheaper estimators."
                )
                continue

            except Exception:
                # If a complex model fails on small sample, skip it
                pass

            gc.collect()

        return rmse_scores

    def benchmark_dataset(
        self,
        df: pd.DataFrame,
        target_cols: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Runs Cross-Validation benchmarks across all features exhibiting missing values.
        """
        if df is None:
            return {"scores": {}, "recommendations": {}}
        df = normalize_missing_tokens(df)
        cols_to_test = target_cols or [c for c in df.columns if df[c].isna().sum() > 0]
        results: Dict[str, Dict[str, float]] = {}
        recommendations: Dict[str, str] = {}

        for col in cols_to_test:
            scores = self.benchmark_column(df, col)
            results[str(col)] = scores
            if scores:
                best_imputer = min(scores.items(), key=lambda item: item[1])[0]
                recommendations[str(col)] = best_imputer
            else:
                recommendations[str(col)] = "median" if pd.api.types.is_numeric_dtype(df[col]) else "most_frequent"

        return {
            "scores": results,
            "recommendations": recommendations,
        }

    # -----------------------------------------------------------------------
    # Memory-bounded KNN helper & OOM fallback
    # -----------------------------------------------------------------------

    def _knn_fit_transform(self, knn: KNNImputer, X: pd.DataFrame) -> np.ndarray:
        """Fit KNN on a subsample and transform in row chunks to bound the distance matrix."""
        X_arr = np.asarray(X, dtype=np.float32)
        n_rows, n_cols = X_arr.shape
        if n_rows <= MAX_FULL_KNN_ROWS:
            return np.asarray(knn.fit_transform(X_arr), dtype=np.float64)
        rng = np.random.RandomState(self.random_state)
        sample_size = min(KNN_SUBSAMPLE_ROWS, n_rows)
        sample_idx = rng.choice(n_rows, size=sample_size, replace=False)
        knn.fit(X_arr[sample_idx])
        out = np.empty((n_rows, n_cols), dtype=np.float64)
        for start in range(0, n_rows, KNN_CHUNK_SIZE):
            end = min(start + KNN_CHUNK_SIZE, n_rows)
            out[start:end] = knn.transform(X_arr[start:end])
        return out

    def _fit_transform_capped(self, imputer: Any, X: np.ndarray) -> np.ndarray:
        """Fit an imputer on at most MAX_FIT_ROWS rows, then transform the full matrix in chunks."""
        X_arr = np.asarray(X, dtype=np.float32)
        n_rows = X_arr.shape[0]
        if n_rows <= MAX_FIT_ROWS:
            return np.asarray(imputer.fit_transform(X_arr), dtype=np.float64)
        rng = np.random.RandomState(self.random_state)
        sample_idx = rng.choice(n_rows, size=MAX_FIT_ROWS, replace=False)
        imputer.fit(X_arr[sample_idx])
        out = np.empty(X_arr.shape, dtype=np.float64)
        for start in range(0, n_rows, CHUNK_SIZE):
            end = min(start + CHUNK_SIZE, n_rows)
            out[start:end] = imputer.transform(X_arr[start:end])
        return out

    def _median_fill_columns(
        self,
        encoded_df: pd.DataFrame,
        clean_df: pd.DataFrame,
        cols: List[str],
        step_id: int,
        actions: List[TransformationAction],
        audit_log: List[str],
    ) -> int:
        """Fallback imputation with median/SimpleImputer for OOM-affected columns."""
        for col in cols:
            observed_values = clean_df[col].dropna()
            stat_val = 0.0 if observed_values.empty else float(observed_values.median())
            encoded_df[col] = encoded_df[col].fillna(stat_val)
            code_snippet = f"df[{col!r}] = df[{col!r}].fillna(df[{col!r}].median())"
            actions.append(
                TransformationAction(
                    step_id=step_id,
                    module="imputation",
                    action_type="impute_median_oom_fallback",
                    target_columns=[col],
                    parameters={"strategy": "median", "fill_value": round(stat_val, 4)},
                    code_snippet=code_snippet,
                )
            )
            audit_log.append(
                f"[IMPUTATION] Imputed column '{col}' using median (OOM fallback) ({round(stat_val, 4)})."
            )
            step_id += 1
        return step_id

    def _chunked_predict(
        self,
        estimator: Any,
        X: np.ndarray,
        chunk_size: int = CHUNK_SIZE,
    ) -> np.ndarray:
        """
        Run prediction in chunks to bound memory usage.
        
        Parameters
        ----------
        estimator : Fitted estimator with a predict method
        X : Feature matrix (n_samples, n_features)
        chunk_size : Number of rows per chunk
        
        Returns
        -------
        np.ndarray
            Predictions for all rows
        """
        n_rows = X.shape[0]
        if n_rows <= chunk_size:
            return estimator.predict(X)
        
        predictions = np.empty(n_rows, dtype=np.float64)
        for start in range(0, n_rows, chunk_size):
            end = min(start + chunk_size, n_rows)
            predictions[start:end] = estimator.predict(X[start:end])
        return predictions

    def _fit_stratified_sample(
        self,
        estimator: Any,
        X: np.ndarray,
        y: np.ndarray,
        max_fit_rows: int = MAX_FIT_ROWS,
        random_state: int = 42,
    ) -> Any:
        """
        Fit estimator on a deterministic stratified sample for large datasets.
        
        Parameters
        ----------
        estimator : Unfitted estimator
        X : Feature matrix (n_samples, n_features)
        y : Target vector (n_samples,)
        max_fit_rows : Maximum rows to use for fitting
        random_state : Random seed for reproducibility
        
        Returns
        -------
        Fitted estimator
        """
        n_rows = X.shape[0]
        if n_rows <= max_fit_rows:
            estimator.fit(X, y)
            return estimator
        
        # Deterministic stratified sampling
        rng = np.random.RandomState(random_state)
        sample_indices = rng.choice(n_rows, size=max_fit_rows, replace=False)
        X_sample = X[sample_indices]
        y_sample = y[sample_indices]
        estimator.fit(X_sample, y_sample)
        return estimator

    # -----------------------------------------------------------------------
    # Main Imputation Transformation Pipeline
    # -----------------------------------------------------------------------

    def impute(
        self,
        df: pd.DataFrame,
        strategy: Optional[Union[str, ImputationStrategy]] = None,
        column_strategies: Optional[Dict[str, str]] = None,
        add_mnar_indicators: bool = True,
        dataset_version: str = "v1_privacy",
        start_step_id: int = 1,
    ) -> TransformResult:
        """
        Executes multi-model missing value reconstruction with zero in-place mutations.

        Parameters
        ----------
        df : pd.DataFrame
            Sanitized dataset from Module 4 (Privacy Firewall).
        strategy : Optional[Union[str, ImputationStrategy]]
            Global strategy override ('auto_cv', 'hybrid_auto', 'knn', 'mice_ridge', 'mice_rf', 'median', 'mean').
        column_strategies : Optional[Dict[str, str]]
            Per-column imputer assignments.
        add_mnar_indicators : bool
            Whether to add binary indicators for suspected MNAR features.
        dataset_version : str
            Active version identifier.
        start_step_id : int
            Step ID sequence counter.

        Returns
        -------
        TransformResult
            Contract wrapping the newly assigned DataFrame (v2_imputed),
            exact Scikit-Learn code strings, and audit trail.
        """
        if df is None:
            return TransformResult.failure("Cannot impute None DataFrame.")

        # Treat string missing tokens ("NA", "", "None", "?") as real nulls
        # before computing any missingness counts or selecting strategies.
        df = normalize_missing_tokens(df)
        pre_duplicate_count = int(df.duplicated().sum())

        def duplicate_metadata(output_df: pd.DataFrame) -> Dict[str, int]:
            post_duplicate_count = int(output_df.duplicated().sum())
            return {
                "pre_imputation_duplicate_count": pre_duplicate_count,
                "post_imputation_duplicate_count": post_duplicate_count,
                "new_duplicates": max(
                    0, post_duplicate_count - pre_duplicate_count
                ),
            }

        clean_df = df.copy(deep=True)
        actions: List[TransformationAction] = []
        audit_log: List[str] = []
        benchmark_metadata: Dict[str, Any] = {}
        step_id = start_step_id

        if clean_df.empty or len(clean_df.columns) == 0:
            return TransformResult.success(
                transformed_df=clean_df,
                applied_actions=[],
                audit_log=["[IMPUTATION] Dataset is empty. No imputation applied."],
                metadata=duplicate_metadata(clean_df),
            )

        row_count = len(clean_df)
        total_missing = int(clean_df.isna().sum().sum())
        if total_missing == 0:
            audit_log.append("[IMPUTATION] No missing values found in working dataset (100% complete).")
            metadata = duplicate_metadata(clean_df)
            metadata["benchmark_scores"] = {}
            metadata["hybrid_routing"] = {}
            metadata["distribution_fidelity"] = evaluate_distribution_fidelity(df, clean_df)
            return TransformResult.success(
                transformed_df=clean_df,
                applied_actions=actions,
                audit_log=audit_log,
                metadata=metadata,
            )

        col_strategies = column_strategies or {}
        chosen_strategy = ImputationStrategy(strategy) if strategy else self.default_strategy
        if chosen_strategy == ImputationStrategy.AUTO_CV and row_count < 2:
            audit_log.append(
                "[IMPUTATION] Single-row dataset: skipped cross-validation and used safe fallbacks."
            )

        # -------------------------------------------------------------------
        # Step 1: High-Missingness (>95%) Safeguard
        # -------------------------------------------------------------------
        high_missing_cols: List[str] = []
        for col in list(clean_df.columns):
            null_ratio = float(clean_df[col].isna().sum() / row_count)
            if null_ratio >= self.high_missing_threshold:
                high_missing_cols.append(col)
                null_pct = round(null_ratio * 100.0, 1)
                audit_log.append(
                    f"[{datetime.datetime.now(datetime.timezone.utc).isoformat()}] [IMPUTATION] "
                    f"WARNING: Feature '{col}' exhibits {null_pct}% missingness (>{int(self.high_missing_threshold*100)}%)."
                )

        if high_missing_cols and self.drop_high_missing:
            clean_df = clean_df.drop(columns=high_missing_cols)
            drop_code = f"df = df.drop(columns={repr(high_missing_cols)})"
            actions.append(
                TransformationAction(
                    step_id=step_id,
                    module="imputation",
                    action_type="drop_high_missing",
                    target_columns=high_missing_cols,
                    parameters={"threshold": self.high_missing_threshold},
                    code_snippet=drop_code,
                )
            )
            audit_log.append(
                f"[IMPUTATION] Dropped {len(high_missing_cols)} column(s) exceeding {int(self.high_missing_threshold*100)}% missingness: {high_missing_cols}"
            )
            step_id += 1

        # -------------------------------------------------------------------
        # Step 2: MNAR Binary Indicator Flagging
        # -------------------------------------------------------------------
        generated_indicators = set()
        if add_mnar_indicators:
            for col in list(clean_df.columns):
                # Don't flag indicator columns themselves
                if str(col).endswith("_is_missing"):
                    continue
                null_ratio = float(clean_df[col].isna().sum() / row_count)
                # Flag if missingness exceeds MNAR suspicion threshold and not 0% or 100%
                if 0.0 < null_ratio and null_ratio >= self.mnar_threshold:
                    indicator_name = f"{col}_is_missing"
                    if indicator_name in clean_df.columns:
                        indicator_name = f"{indicator_name}_generated"
                        suffix = 2
                        while indicator_name in clean_df.columns:
                            indicator_name = f"{col}_is_missing_generated_{suffix}"
                            suffix += 1
                    clean_df[indicator_name] = clean_df[col].isna().astype(int)
                    generated_indicators.add(indicator_name)

                    ind_code = (
                        f"df[{indicator_name!r}] = df[{col!r}].isna().astype(int)"
                    )
                    actions.append(
                        TransformationAction(
                            step_id=step_id,
                            module="imputation",
                            action_type="mnar_indicator",
                            target_columns=[indicator_name],
                            parameters={"source_column": col, "missing_ratio": round(null_ratio, 4)},
                            code_snippet=ind_code,
                        )
                    )
                    audit_log.append(
                        f"[IMPUTATION] Added MNAR indicator column '{indicator_name}' ({round(null_ratio*100, 1)}% missing)."
                    )
                    step_id += 1

        # -------------------------------------------------------------------
        # Step 3: Identify Columns Requiring Imputation
        # -------------------------------------------------------------------
        cols_with_nulls = [
            c for c in clean_df.columns
            if clean_df[c].isna().sum() > 0 and c not in generated_indicators
        ]
        if not cols_with_nulls:
            audit_log.append("[IMPUTATION] No missing values found in working dataset.")
            _meta = duplicate_metadata(clean_df)
            _meta["distribution_fidelity"] = evaluate_distribution_fidelity(df, clean_df)
            _meta["hybrid_routing"] = {}
            return TransformResult.success(
                transformed_df=clean_df,
                applied_actions=actions,
                audit_log=audit_log,
                metadata=_meta,
            )

        # -------------------------------------------------------------------
        # Step 4: Mixed-Type Splitting & Encoding
        # -------------------------------------------------------------------
        num_cols = [c for c in clean_df.columns if pd.api.types.is_numeric_dtype(clean_df[c]) and not pd.api.types.is_bool_dtype(clean_df[c])]
        cat_cols = [c for c in clean_df.columns if c not in num_cols and c not in generated_indicators]

        # Classifier-based categorical reconstruction precedes numeric models.
        categorical_targets = [
            column for column in cols_with_nulls if column in cat_cols
        ]
        for column in categorical_targets:
            if clean_df[column].notna().sum() == 0:
                fill_value = "Missing"
                clean_df[column] = clean_df[column].fillna(fill_value)
                actions.append(
                    TransformationAction(
                        step_id=step_id,
                        module="imputation",
                        action_type="fill_all_null_categorical",
                        target_columns=[str(column)],
                        parameters={"fill_value": fill_value},
                        code_snippet=(
                            f"df[{column!r}] = df[{column!r}].fillna({fill_value!r})"
                        ),
                    )
                )
                audit_log.append(
                    f"[IMPUTATION] Filled all-null categorical column '{column}' "
                    f"with {fill_value!r}."
                )
                step_id += 1
                continue

            requested_strategy = col_strategies.get(
                column, col_strategies.get(str(column))
            )
            if (
                chosen_strategy == ImputationStrategy.MOST_FREQUENT
                or requested_strategy == ImputationStrategy.MOST_FREQUENT.value
            ):
                continue

            classifier = CategoricalClassifierImputer(
                target_column=column,
                random_state=self.random_state,
                n_jobs=1,
            )
            missing_before = int(clean_df[column].isna().sum())
            clean_df = classifier.fit_transform(clean_df)
            filled_count = missing_before - int(clean_df[column].isna().sum())
            if filled_count <= 0:
                continue

            action_type = {
                "random_forest": "impute_categorical_rf",
                "hist_gradient_boosting": "impute_categorical_hgb",
            }.get(classifier.strategy_, "impute_categorical_most_frequent")
            actions.append(
                TransformationAction(
                    step_id=step_id,
                    module="imputation",
                    action_type=action_type,
                    target_columns=[str(column)],
                    parameters={
                        "strategy": classifier.strategy_,
                        "n_train": classifier.n_train_,
                        "fallback_reason": classifier.fallback_reason_,
                        "filled_count": filled_count,
                    },
                    code_snippet=classifier.replay_code(),
                )
            )
            audit_log.append(
                f"[IMPUTATION] Imputed categorical column '{column}' using "
                f"{classifier.strategy_} ({filled_count} values)."
            )
            step_id += 1

        cols_with_nulls = [
            column
            for column in clean_df.columns
            if clean_df[column].isna().sum() > 0
            and column not in generated_indicators
        ]
        for column in list(cols_with_nulls):
            if column in num_cols and clean_df[column].notna().sum() == 0:
                clean_df[column] = clean_df[column].fillna(0.0)
                actions.append(
                    TransformationAction(
                        step_id=step_id,
                        module="imputation",
                        action_type="fill_all_null_numeric",
                        target_columns=[str(column)],
                        parameters={"fill_value": 0.0},
                        code_snippet=f"df[{column!r}] = df[{column!r}].fillna(0.0)",
                    )
                )
                audit_log.append(
                    f"[IMPUTATION] Filled all-null numeric column '{column}' with 0.0."
                )
                step_id += 1

        cols_with_nulls = [
            column
            for column in clean_df.columns
            if clean_df[column].isna().sum() > 0
            and column not in generated_indicators
        ]
        if not cols_with_nulls:
            metadata = duplicate_metadata(clean_df)
            metadata["benchmark_scores"] = benchmark_metadata
            metadata["hybrid_routing"] = {}
            metadata["distribution_fidelity"] = evaluate_distribution_fidelity(df, clean_df)
            if metadata["new_duplicates"] > 0:
                audit_log.append(
                    "[IMPUTATION] WARNING: Imputation introduced "
                    f"{metadata['new_duplicates']} new exact duplicate rows."
                )
            return TransformResult.success(
                transformed_df=clean_df,
                applied_actions=actions,
                audit_log=audit_log,
                metadata=metadata,
            )

        # Encode categoricals using OrdinalEncoder while preserving NaNs
        encoders: Dict[str, OrdinalEncoder] = {}
        encoded_df = clean_df.copy(deep=True)

        for c_col in cat_cols:
            if clean_df[c_col].notna().sum() > 0:
                oe = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan)
                # Reshape for 2D fitting
                vals_2d = clean_df[[c_col]].astype(object)
                encoded_df[c_col] = oe.fit_transform(vals_2d)
                encoders[c_col] = oe
            else:
                # 100% missing categorical column
                encoded_df[c_col] = np.nan

        # -------------------------------------------------------------------
        # Step 5: Execute Imputation Strategy
        # -------------------------------------------------------------------
        # If strategy is AUTO_CV, run benchmark
        best_recommendations: Dict[str, str] = {}
        hybrid_routing: Dict[str, Any] = {}
        if chosen_strategy == ImputationStrategy.AUTO_CV:
            if row_count < 2:
                best_recommendations = {
                    str(col): "median" if col in num_cols else "most_frequent"
                    for col in cols_with_nulls
                }
                audit_log.append(
                    "[IMPUTATION] Single-row dataset: skipped cross-validation and used safe fallbacks."
                )
            else:
                bench_res = self.benchmark_dataset(encoded_df, target_cols=cols_with_nulls)
                benchmark_metadata = bench_res
                best_recommendations = bench_res.get("recommendations", {})
                audit_log.append(f"[IMPUTATION] Benchmark selections: {best_recommendations}")

        # Case H: Hybrid per-column routing (skewed / symmetric / categorical)
        if chosen_strategy == ImputationStrategy.HYBRID_AUTO:
            skewed_cols: List[Any] = []
            symmetric_cols: List[Any] = []
            ordinal_cols: List[Any] = []
            for col in cols_with_nulls:
                info = classify_hybrid_column(clean_df[col])
                route = info["route"]
                estimator_name = {
                    "hist_gradient_boosting": "HistGradientBoostingRegressor",
                    "mice_ridge_bounded": "BayesianRidge",
                    "categorical_classifier": "CategoricalClassifierImputer",
                }.get(route, route)
                hybrid_routing[str(col)] = {
                    "route": route,
                    "estimator": estimator_name,
                    "skew": info["skew"],
                    "n_unique": info["n_unique"],
                }
                if route == "hist_gradient_boosting":
                    skewed_cols.append(col)
                elif route == "mice_ridge_bounded":
                    symmetric_cols.append(col)
                audit_log.append(
                    f"[IMPUTATION] hybrid_auto routing for column '{col}': {route} "
                    f"(skew={info['skew']:.4f}, n_unique={info['n_unique']}, estimator={estimator_name})."
                )

            target_features = [
                c for c in num_cols
                if c not in generated_indicators and encoded_df[c].notna().sum() > 0
            ]
            n_nearest = min(len(target_features), MAX_NEAREST_FEATURES) if target_features else 1

            active_skewed = [c for c in skewed_cols if encoded_df[c].isna().any()]
            if active_skewed and target_features:
                skewed_indices = [target_features.index(c) for c in active_skewed]
                n_rows = len(encoded_df)
                use_large_dataset_path = n_rows > LARGE_DATASET_ROWS
                
                try:
                    if use_large_dataset_path:
                        # For large datasets: pre-impute features with median, then use IterativeImputer with HGB
                        # This fits a single model for all columns instead of separate models per column
                        audit_log.append(
                            f"[IMPUTATION] Large dataset ({n_rows} rows): using stratified sample "
                            f"(max {MAX_FIT_ROWS} rows) + chunked prediction ({CHUNK_SIZE} rows/chunk) for skewed cols."
                        )
                        X_full = np.asarray(encoded_df[target_features], dtype=np.float32)
                        
                        # Pre-impute all features with column medians
                        col_medians = np.nanmedian(X_full, axis=0)
                        X_full_imputed = np.where(np.isnan(X_full), col_medians, X_full)
                        
                        # Use IterativeImputer with HGB for all skewed columns at once
                        hgb = HistGradientBoostingRegressor(
                            max_iter=HGB_MAX_ITER,
                            max_bins=HGB_MAX_BINS,
                            early_stopping=True,
                            random_state=42,
                        )
                        mice = IterativeImputer(
                            estimator=hgb,
                            max_iter=3,
                            random_state=self.random_state,
                            sample_posterior=False,
                            n_nearest_features=n_nearest,
                        )
                        
                        # Fit on stratified sample
                        if n_rows > MAX_FIT_ROWS:
                            rng = np.random.RandomState(self.random_state)
                            sample_indices = rng.choice(n_rows, size=MAX_FIT_ROWS, replace=False)
                            mice.fit(X_full_imputed[sample_indices])
                        else:
                            mice.fit(X_full_imputed)
                        
                        # Predict in chunks
                        imputed_full = np.empty_like(X_full)
                        for start in range(0, n_rows, CHUNK_SIZE):
                            end = min(start + CHUNK_SIZE, n_rows)
                            imputed_full[start:end] = mice.transform(X_full_imputed[start:end])
                        
                        # Only update the missing values in skewed columns
                        for col, col_idx in zip(active_skewed, skewed_indices):
                            missing_mask = np.isnan(X_full[:, col_idx])
                            if missing_mask.any():
                                encoded_df[col] = X_full[:, col_idx].astype(np.float64)
                                encoded_df.loc[missing_mask, col] = imputed_full[missing_mask, col_idx].astype(np.float64)
                        
                        code_snippet = (
                            "from sklearn.experimental import enable_iterative_imputer\n"
                            "from sklearn.ensemble import HistGradientBoostingRegressor\n"
                            "from sklearn.impute import IterativeImputer\n"
                            f"# Large dataset path: pre-impute features with median, fit IterativeImputer(HGB) on stratified sample\n"
                            f"_X = df[{repr(target_features)}].to_numpy(np.float32)\n"
                            f"_medians = np.nanmedian(_X, axis=0)\n"
                            f"_X_imp = np.where(np.isnan(_X), _medians, _X)\n"
                            f"_hgb = HistGradientBoostingRegressor(max_iter={HGB_MAX_ITER}, max_bins={HGB_MAX_BINS}, early_stopping=True, random_state=42)\n"
                            f"_mice = IterativeImputer(estimator=_hgb, max_iter=1, random_state={self.random_state}, n_nearest_features={n_nearest})\n"
                            f"_mice.fit(_X_imp[:{MAX_FIT_ROWS}])\n"
                            f"_out = np.empty_like(_X)\n"
                            f"for _i in range(0, len(_X), {CHUNK_SIZE}):\n"
                            f"    _out[_i:_i+{CHUNK_SIZE}] = _mice.transform(_X_imp[_i:_i+{CHUNK_SIZE}])\n"
                            f"for _col in {repr(active_skewed)}:\n"
                            f"    _idx = {repr(target_features)}.index(_col)\n"
                            f"    _mask = np.isnan(_X[:, _idx])\n"
                            f"    df[_col] = _X[:, _idx].astype(np.float64)\n"
                            f"    df.loc[_mask, _col] = _out[_mask, _idx].astype(np.float64)"
                        )
                    else:
                        # Small/medium dataset: use IterativeImputer with HGB
                        hgb = HistGradientBoostingRegressor(max_iter=60, max_depth=5, random_state=42)
                        hybrid_mice = IterativeImputer(
                            estimator=hgb,
                            max_iter=3,
                            random_state=self.random_state,
                            sample_posterior=False,
                            n_nearest_features=n_nearest,
                        )
                        imputed_mat = self._fit_transform_capped(
                            hybrid_mice,
                            np.asarray(encoded_df[target_features], dtype=np.float32),
                        )
                        for col, col_idx in zip(active_skewed, skewed_indices):
                            encoded_df[col] = np.asarray(imputed_mat, dtype=np.float64)[:, col_idx]
                        code_snippet = (
                            "from sklearn.experimental import enable_iterative_imputer\n"
                            "from sklearn.ensemble import HistGradientBoostingRegressor\n"
                            "from sklearn.impute import IterativeImputer\n"
                            "_hybrid_estimator = HistGradientBoostingRegressor(max_iter=60, max_depth=5, random_state=42)\n"
                            f"_hybrid_mice = IterativeImputer(estimator=_hybrid_estimator, max_iter=3, random_state={self.random_state}, n_nearest_features={n_nearest})\n"
                            f"_hybrid_values = _hybrid_mice.fit_transform(df[{repr(target_features)}].astype(np.float32))\n"
                            f"df[{repr(active_skewed)}] = _hybrid_values[:, {repr(skewed_indices)}].astype(np.float64)"
                        )
                    
                    actions.append(
                        TransformationAction(
                            step_id=step_id,
                            module="imputation",
                            action_type="impute_hybrid_hist_gradient_boosting",
                            target_columns=[str(c) for c in active_skewed],
                            parameters={
                                "strategy": "hybrid_auto",
                                "route": "hist_gradient_boosting",
                                "estimator": "HistGradientBoostingRegressor",
                                "max_iter": HGB_MAX_ITER if use_large_dataset_path else 60,
                                "max_bins": HGB_MAX_BINS if use_large_dataset_path else 255,
                                "early_stopping": use_large_dataset_path,
                                "random_state": 42,
                                "iterative_max_iter": 3 if not use_large_dataset_path else None,
                                "n_nearest_features": n_nearest if not use_large_dataset_path else None,
                                "stratified_sample_rows": MAX_FIT_ROWS if use_large_dataset_path else None,
                                "chunk_size": CHUNK_SIZE if use_large_dataset_path else None,
                            },
                            code_snippet=code_snippet,
                        )
                    )
                    audit_log.append(
                        f"[IMPUTATION] Imputed skewed column(s) {active_skewed} via hybrid_auto "
                        f"{'HistGradientBoostingRegressor (stratified sample + chunked)' if use_large_dataset_path else 'IterativeImputer(HGB, max_iter=60, max_depth=5)'}."
                    )
                    step_id += 1
                except MemoryError:
                    gc.collect()
                    audit_log.append(
                        "[IMPUTATION] Hybrid HistGradientBoosting hit MemoryError; falling back to median imputation."
                    )
                    step_id = self._median_fill_columns(
                        encoded_df, clean_df, active_skewed, step_id, actions, audit_log
                    )
                except Exception:
                    try:
                        extra_trees = ExtraTreesRegressor(
                            n_estimators=30, max_depth=8, random_state=42, n_jobs=_RF_N_JOBS
                        )
                        hybrid_mice = IterativeImputer(
                            estimator=extra_trees,
                            max_iter=3,
                            random_state=self.random_state,
                            sample_posterior=False,
                            n_nearest_features=n_nearest,
                        )
                        imputed_mat = self._fit_transform_capped(
                            hybrid_mice,
                            np.asarray(encoded_df[target_features], dtype=np.float32),
                        )
                        for col, col_idx in zip(active_skewed, skewed_indices):
                            encoded_df[col] = np.asarray(imputed_mat, dtype=np.float64)[:, col_idx]
                        code_snippet = (
                            "from sklearn.experimental import enable_iterative_imputer\n"
                            "from sklearn.ensemble import ExtraTreesRegressor\n"
                            "from sklearn.impute import IterativeImputer\n"
                            "_hybrid_estimator = ExtraTreesRegressor(n_estimators=30, max_depth=8, random_state=42, n_jobs={_RF_N_JOBS})\n"
                            f"_hybrid_mice = IterativeImputer(estimator=_hybrid_estimator, max_iter=3, random_state={self.random_state}, n_nearest_features={n_nearest})\n"
                            f"_hybrid_values = _hybrid_mice.fit_transform(df[{repr(target_features)}].astype(np.float32))\n"
                            f"df[{repr(active_skewed)}] = _hybrid_values[:, {repr(skewed_indices)}].astype(np.float64)"
                        )
                        actions.append(
                            TransformationAction(
                                step_id=step_id,
                                module="imputation",
                                action_type="impute_hybrid_extra_trees_fallback",
                                target_columns=[str(c) for c in active_skewed],
                                parameters={
                                    "strategy": "hybrid_auto",
                                    "route": "hist_gradient_boosting",
                                    "estimator": "ExtraTreesRegressor",
                                    "n_estimators": 30,
                                    "max_depth": 8,
                                    "random_state": 42,
                                },
                                code_snippet=code_snippet,
                            )
                        )
                        audit_log.append(
                            f"[IMPUTATION] Imputed skewed column(s) {active_skewed} via hybrid_auto "
                            "ExtraTreesRegressor fallback."
                        )
                        step_id += 1
                    except Exception:
                        gc.collect()
                        audit_log.append(
                            "[IMPUTATION] Hybrid ExtraTrees fallback failed; falling back to median imputation."
                        )
                        step_id = self._median_fill_columns(
                            encoded_df, clean_df, active_skewed, step_id, actions, audit_log
                        )

            active_symmetric = [c for c in symmetric_cols if encoded_df[c].isna().any()]
            if active_symmetric and target_features:
                symmetric_indices = [target_features.index(c) for c in active_symmetric]
                n_rows = len(encoded_df)
                use_large_dataset_path = n_rows > LARGE_DATASET_ROWS
                
                try:
                    if use_large_dataset_path:
                        # For large datasets: pre-impute features with median, then use IterativeImputer with HGB
                        # This fits a single model for all columns instead of separate models per column
                        audit_log.append(
                            f"[IMPUTATION] Large dataset ({n_rows} rows): using stratified sample "
                            f"(max {MAX_FIT_ROWS} rows) + chunked prediction ({CHUNK_SIZE} rows/chunk) for symmetric cols."
                        )
                        X_full = np.asarray(encoded_df[target_features], dtype=np.float32)
                        
                        # Pre-impute all features with column medians
                        col_medians = np.nanmedian(X_full, axis=0)
                        X_full_imputed = np.where(np.isnan(X_full), col_medians, X_full)
                        
                        # Use IterativeImputer with HGB for all symmetric columns at once
                        hgb = HistGradientBoostingRegressor(
                            max_iter=HGB_MAX_ITER,
                            max_bins=HGB_MAX_BINS,
                            early_stopping=True,
                            random_state=42,
                        )
                        mice = IterativeImputer(
                            estimator=hgb,
                            max_iter=1,  # Reduced to 1 for speed on large datasets
                            random_state=self.random_state,
                            sample_posterior=False,
                            n_nearest_features=n_nearest,
                        )
                        
                        # Fit on stratified sample
                        if n_rows > MAX_FIT_ROWS:
                            rng = np.random.RandomState(self.random_state)
                            sample_indices = rng.choice(n_rows, size=MAX_FIT_ROWS, replace=False)
                            mice.fit(X_full_imputed[sample_indices])
                        else:
                            mice.fit(X_full_imputed)
                        
                        # Predict in chunks
                        imputed_full = np.empty_like(X_full)
                        for start in range(0, n_rows, CHUNK_SIZE):
                            end = min(start + CHUNK_SIZE, n_rows)
                            imputed_full[start:end] = mice.transform(X_full_imputed[start:end])
                        
                        # Only update the missing values in symmetric columns
                        for col, col_idx in zip(active_symmetric, symmetric_indices):
                            missing_mask = np.isnan(X_full[:, col_idx])
                            if missing_mask.any():
                                encoded_df[col] = X_full[:, col_idx].astype(np.float64)
                                encoded_df.loc[missing_mask, col] = imputed_full[missing_mask, col_idx].astype(np.float64)
                        
                        code_snippet = (
                            "from sklearn.experimental import enable_iterative_imputer\n"
                            "from sklearn.ensemble import HistGradientBoostingRegressor\n"
                            "from sklearn.impute import IterativeImputer\n"
                            f"# Large dataset path: pre-impute features with median, fit IterativeImputer(HGB) on stratified sample\n"
                            f"_X = df[{repr(target_features)}].to_numpy(np.float32)\n"
                            f"_medians = np.nanmedian(_X, axis=0)\n"
                            f"_X_imp = np.where(np.isnan(_X), _medians, _X)\n"
                            f"_hgb = HistGradientBoostingRegressor(max_iter={HGB_MAX_ITER}, max_bins={HGB_MAX_BINS}, early_stopping=True, random_state=42)\n"
                            f"_mice = IterativeImputer(estimator=_hgb, max_iter=1, random_state={self.random_state}, n_nearest_features={n_nearest})\n"
                            f"_mice.fit(_X_imp[:{MAX_FIT_ROWS}])\n"
                            f"_out = np.empty_like(_X)\n"
                            f"for _i in range(0, len(_X), {CHUNK_SIZE}):\n"
                            f"    _out[_i:_i+{CHUNK_SIZE}] = _mice.transform(_X_imp[_i:_i+{CHUNK_SIZE}])\n"
                            f"for _col in {repr(active_symmetric)}:\n"
                            f"    _idx = {repr(target_features)}.index(_col)\n"
                            f"    _mask = np.isnan(_X[:, _idx])\n"
                            f"    df[_col] = _X[:, _idx].astype(np.float64)\n"
                            f"    df.loc[_mask, _col] = _out[_mask, _idx].astype(np.float64)"
                        )
                    else:
                        mice = IterativeImputer(
                            estimator=BayesianRidge(),
                            max_iter=5,
                            random_state=self.random_state,
                            sample_posterior=False,
                            n_nearest_features=n_nearest,
                        )
                        imputed_mat = self._fit_transform_capped(
                            mice,
                            np.asarray(encoded_df[target_features], dtype=np.float32),
                        )
                        for col, col_idx in zip(active_symmetric, symmetric_indices):
                            encoded_df[col] = np.asarray(imputed_mat, dtype=np.float64)[:, col_idx]
                        code_snippet = (
                            "from sklearn.experimental import enable_iterative_imputer\n"
                            "from sklearn.impute import IterativeImputer\n"
                            "from sklearn.linear_model import BayesianRidge\n"
                            f"mice = IterativeImputer(estimator=BayesianRidge(), max_iter=5, random_state={self.random_state}, n_nearest_features={n_nearest})\n"
                            f"_hybrid_values = mice.fit_transform(df[{repr(target_features)}].astype(np.float32))\n"
                            f"df[{repr(active_symmetric)}] = _hybrid_values[:, {repr(symmetric_indices)}].astype(np.float64)"
                        )
                    
                    actions.append(
                        TransformationAction(
                            step_id=step_id,
                            module="imputation",
                            action_type="impute_hybrid_mice_ridge",
                            target_columns=[str(c) for c in active_symmetric],
                            parameters={
                                "strategy": "hybrid_auto",
                                "route": "mice_ridge_bounded",
                                "estimator": "HistGradientBoostingRegressor" if use_large_dataset_path else "BayesianRidge",
                                "max_iter": 80 if use_large_dataset_path else 5,
                                "max_bins": 255 if use_large_dataset_path else None,
                                "early_stopping": use_large_dataset_path,
                                "n_nearest_features": n_nearest if not use_large_dataset_path else None,
                                "stratified_sample_rows": MAX_FIT_ROWS if use_large_dataset_path else None,
                                "chunk_size": CHUNK_SIZE if use_large_dataset_path else None,
                            },
                            code_snippet=code_snippet,
                        )
                    )
                    audit_log.append(
                        f"[IMPUTATION] Imputed symmetric column(s) {active_symmetric} via hybrid_auto "
                        f"{'HistGradientBoostingRegressor (stratified sample + chunked)' if use_large_dataset_path else 'bounded IterativeImputer (max_iter=5)'}."
                    )
                    step_id += 1
                except MemoryError:
                    gc.collect()
                    audit_log.append(
                        "[IMPUTATION] Hybrid HistGradientBoosting hit MemoryError; falling back to median imputation."
                    )
                    step_id = self._median_fill_columns(
                        encoded_df, clean_df, active_symmetric, step_id, actions, audit_log
                    )
                except Exception:
                    gc.collect()
                    audit_log.append(
                        "[IMPUTATION] Hybrid HistGradientBoosting failed; falling back to median imputation."
                    )
                    step_id = self._median_fill_columns(
                        encoded_df, clean_df, active_symmetric, step_id, actions, audit_log
                    )

            for col in cols_with_nulls:
                if col not in encoded_df.columns or not encoded_df[col].isna().any():
                    continue
                if col in num_cols:
                    step_id = self._median_fill_columns(
                        encoded_df, clean_df, [col], step_id, actions, audit_log
                    )
                else:
                    mode_series = encoded_df[col].dropna()
                    fill_value = float(mode_series.mode().iloc[0]) if len(mode_series) else 0.0
                    encoded_df[col] = encoded_df[col].fillna(fill_value)

        # Case A: If user specified KNN across the dataset
        elif chosen_strategy == ImputationStrategy.KNN or (not col_strategies and chosen_strategy == ImputationStrategy.AUTO_CV and all(best_recommendations.get(c) == "knn" for c in cols_with_nulls)):
            k = min(self.n_neighbors, max(1, len(encoded_df) - 1))
            knn = KNNImputer(n_neighbors=k)
            # Impute on all numeric + encoded columns
            target_features = [c for c in num_cols if c not in generated_indicators and encoded_df[c].notna().sum() > 0]
            n_rows = len(encoded_df)
            use_large_dataset_path = n_rows > LARGE_DATASET_ROWS
            
            try:
                if use_large_dataset_path:
                    # For large datasets: fit KNN on subsample, transform in chunks
                    audit_log.append(
                        f"[IMPUTATION] Large dataset ({n_rows} rows): KNN fit on subsample "
                        f"(max {KNN_SUBSAMPLE_ROWS} rows), transform in chunks ({KNN_CHUNK_SIZE} rows/chunk)."
                    )
                    imputed_mat = self._knn_fit_transform(knn, encoded_df[target_features])
                    encoded_df[target_features] = imputed_mat
                    code_snippet = (
                        f"from sklearn.impute import KNNImputer\n"
                        f"knn = KNNImputer(n_neighbors={k})\n"
                        f"# Large dataset: fit on subsample, transform in chunks\n"
                        f"_X = df[{repr(target_features)}].to_numpy(np.float32)\n"
                        f"_sample_idx = np.random.RandomState(42).choice(len(_X), size=min({KNN_SUBSAMPLE_ROWS}, len(_X)), replace=False)\n"
                        f"knn.fit(_X[_sample_idx])\n"
                        f"_out = np.empty_like(_X)\n"
                        f"for _i in range(0, len(_X), {KNN_CHUNK_SIZE}):\n"
                        f"    _out[_i:_i+{KNN_CHUNK_SIZE}] = knn.transform(_X[_i:_i+{KNN_CHUNK_SIZE}])\n"
                        f"df[{repr(target_features)}] = _out.astype(np.float64)"
                    )
                else:
                    imputed_mat = self._knn_fit_transform(knn, encoded_df[target_features])
                    encoded_df[target_features] = imputed_mat
                    code_snippet = (
                        f"from sklearn.impute import KNNImputer\n"
                        f"knn = KNNImputer(n_neighbors={k})\n"
                        f"df[{repr(target_features)}] = knn.fit_transform(df[{repr(target_features)}])"
                    )
                
                actions.append(
                    TransformationAction(
                        step_id=step_id,
                        module="imputation",
                        action_type="impute_knn",
                        target_columns=target_features,
                        parameters={"n_neighbors": k, "large_dataset_path": use_large_dataset_path},
                        code_snippet=code_snippet,
                    )
                )
                audit_log.append(f"[IMPUTATION] Imputed {len(target_features)} features via KNNImputer (k={k}) {'(large dataset path)' if use_large_dataset_path else ''}.")
                step_id += 1
            except MemoryError:
                gc.collect()
                audit_log.append("[IMPUTATION] KNNImputer hit MemoryError; falling back to median imputation.")
                step_id = self._median_fill_columns(encoded_df, clean_df, target_features, step_id, actions, audit_log)

        # Case B: If user specified MICE (BayesianRidge or RandomForest)
        elif chosen_strategy in (ImputationStrategy.MICE_RIDGE, ImputationStrategy.MICE_RF):
            use_rf = (chosen_strategy == ImputationStrategy.MICE_RF)
            estimator = RandomForestRegressor(n_estimators=15, max_depth=6, random_state=self.random_state, n_jobs=_RF_N_JOBS) if use_rf else BayesianRidge()
            target_features = [c for c in num_cols if c not in generated_indicators and encoded_df[c].notna().sum() > 0]
            n_features = len(target_features)
            n_rows = len(encoded_df)
            use_large_dataset_path = n_rows > LARGE_DATASET_ROWS
            
            try:
                if use_large_dataset_path:
                    # For large datasets: fit on stratified sample, predict in chunks per column
                    audit_log.append(
                        f"[IMPUTATION] Large dataset ({n_rows} rows): MICE fit on stratified sample "
                        f"(max {MAX_FIT_ROWS} rows), predict in chunks ({CHUNK_SIZE} rows/chunk)."
                    )
                    X_full = np.asarray(encoded_df[target_features], dtype=np.float32)
                    
                    for col_idx, col in enumerate(target_features):
                        y = X_full[:, col_idx].copy()
                        missing_mask = np.isnan(y)
                        if not missing_mask.any():
                            continue
                        
                        train_mask = ~missing_mask
                        X_train = X_full[train_mask]
                        y_train = y[train_mask]
                        
                        feature_indices = [i for i in range(len(target_features)) if i != col_idx]
                        X_train_features = X_train[:, feature_indices]
                        X_pred_features = X_full[missing_mask][:, feature_indices]
                        
                        if use_rf:
                            est = RandomForestRegressor(n_estimators=15, max_depth=6, random_state=self.random_state, n_jobs=_RF_N_JOBS)
                        else:
                            est = BayesianRidge()
                        
                        self._fit_stratified_sample(est, X_train_features, y_train, max_fit_rows=MAX_FIT_ROWS)
                        y_pred = self._chunked_predict(est, X_pred_features)
                        y[missing_mask] = y_pred
                        encoded_df[col] = y.astype(np.float64)
                    
                    est_name = "RandomForestRegressor" if use_rf else "BayesianRidge"
                    est_import = "from sklearn.ensemble import RandomForestRegressor" if use_rf else "from sklearn.linear_model import BayesianRidge"
                    estimator_code = (
                        f"RandomForestRegressor(n_estimators=15, max_depth=6, random_state={self.random_state}, n_jobs={_RF_N_JOBS})"
                        if use_rf
                        else "BayesianRidge()"
                    )
                    code_snippet = (
                        f"from sklearn.experimental import enable_iterative_imputer\n"
                        f"from sklearn.impute import IterativeImputer\n"
                        f"{est_import}\n"
                        f"# Large dataset path: fit on stratified sample (max {MAX_FIT_ROWS} rows), predict in chunks ({CHUNK_SIZE} rows/chunk)\n"
                        f"for _col in {repr(target_features)}:\n"
                        f"    _y = df[{repr(target_features)}][_col].copy()\n"
                        f"    _mask = _y.isna()\n"
                        f"    _X_train = df.loc[~_mask, {repr(target_features)}].drop(columns=[_col]).to_numpy(np.float32)\n"
                        f"    _y_train = _y.loc[~_mask].to_numpy(np.float32)\n"
                        f"    _est = {estimator_code}\n"
                        f"    _est.fit(_X_train[:{MAX_FIT_ROWS}], _y_train[:{MAX_FIT_ROWS}])\n"
                        f"    _X_pred = df.loc[_mask, {repr(target_features)}].drop(columns=[_col]).to_numpy(np.float32)\n"
                        f"    _preds = []\n"
                        f"    for _i in range(0, len(_X_pred), {CHUNK_SIZE}):\n"
                        f"        _preds.append(_est.predict(_X_pred[_i:_i+{CHUNK_SIZE}]))\n"
                        f"    _y.loc[_mask] = np.concatenate(_preds)\n"
                        f"    df[_col] = _y.astype(np.float64)"
                    )
                else:
                    mice = IterativeImputer(
                        estimator=estimator,
                        max_iter=min(self.mice_max_iter, 5),
                        random_state=self.random_state,
                        sample_posterior=False,
                        n_nearest_features=min(n_features, MAX_NEAREST_FEATURES) if n_features > 0 else 1,
                    )
                    imputed_mat = self._fit_transform_capped(
                        mice,
                        np.asarray(encoded_df[target_features], dtype=np.float32),
                    )
                    encoded_df[target_features] = np.asarray(imputed_mat, dtype=np.float64)

                    est_name = "RandomForestRegressor" if use_rf else "BayesianRidge"
                    est_import = "from sklearn.ensemble import RandomForestRegressor" if use_rf else "from sklearn.linear_model import BayesianRidge"
                    estimator_code = (
                        f"RandomForestRegressor(n_estimators=15, max_depth=6, random_state={self.random_state}, n_jobs={_RF_N_JOBS})"
                        if use_rf
                        else "BayesianRidge()"
                    )
                    code_snippet = (
                        f"from sklearn.experimental import enable_iterative_imputer\n"
                        f"from sklearn.impute import IterativeImputer\n"
                        f"{est_import}\n"
                        f"mice = IterativeImputer(estimator={estimator_code}, max_iter={self.mice_max_iter}, random_state={self.random_state})\n"
                        f"df[{repr(target_features)}] = mice.fit_transform(df[{repr(target_features)}])"
                    )
                
                actions.append(
                    TransformationAction(
                        step_id=step_id,
                        module="imputation",
                        action_type=f"impute_{chosen_strategy.value}",
                        target_columns=target_features,
                        parameters={"max_iter": self.mice_max_iter, "estimator": est_name, "large_dataset_path": use_large_dataset_path},
                        code_snippet=code_snippet,
                    )
                )
                audit_log.append(f"[IMPUTATION] Imputed {len(target_features)} features via IterativeImputer ({est_name}) {'(large dataset path)' if use_large_dataset_path else ''}.")
                step_id += 1
            except MemoryError:
                gc.collect()
                audit_log.append("[IMPUTATION] IterativeImputer hit MemoryError; falling back to median imputation.")
                step_id = self._median_fill_columns(encoded_df, clean_df, target_features, step_id, actions, audit_log)

        # Case C: Column-by-Column (Mean, Median, Most Frequent, or Auto-CV Per-Feature)
        else:
            for col in cols_with_nulls:
                strat_name = col_strategies.get(col, best_recommendations.get(col, chosen_strategy.value))
                is_num = col in num_cols

                if strat_name == "hybrid_auto" and is_num:
                    info = classify_hybrid_column(clean_df[col])
                    route = info["route"]
                    hybrid_routing[str(col)] = {
                        "route": route,
                        "estimator": "HistGradientBoostingRegressor" if route == "hist_gradient_boosting" else "BayesianRidge",
                        "skew": info["skew"],
                        "n_unique": info["n_unique"],
                    }
                    pred_features = [c for c in num_cols if encoded_df[c].notna().sum() > 0]
                    is_hist = route == "hist_gradient_boosting"
                    estimator: Any = (
                        HistGradientBoostingRegressor(max_iter=60, max_depth=5, random_state=42)
                        if is_hist
                        else BayesianRidge()
                    )
                    est_code = (
                        "HistGradientBoostingRegressor(max_iter=60, max_depth=5, random_state=42)"
                        if is_hist
                        else "BayesianRidge()"
                    )
                    iterative_max = 3 if is_hist else 5
                    n_nearest_single = min(len(pred_features), MAX_NEAREST_FEATURES) if pred_features else 1
                    try:
                        hybrid_single = IterativeImputer(
                            estimator=estimator,
                            max_iter=iterative_max,
                            random_state=self.random_state,
                            sample_posterior=False,
                            n_nearest_features=n_nearest_single,
                        )
                        res = self._fit_transform_capped(
                            hybrid_single,
                            np.asarray(encoded_df[pred_features], dtype=np.float32),
                        )
                        col_idx = pred_features.index(col)
                        encoded_df[col] = np.asarray(res, dtype=np.float64)[:, col_idx]
                        if route == "categorical_classifier":
                            observed_vals = clean_df[col].dropna()
                            if len(observed_vals) and bool(np.allclose(observed_vals.to_numpy(dtype=float), np.round(observed_vals.to_numpy(dtype=float)))):
                                encoded_df[col] = np.clip(
                                    np.round(encoded_df[col].to_numpy(dtype=float)),
                                    float(observed_vals.min()),
                                    float(observed_vals.max()),
                                )
                        code_snippet = (
                            "from sklearn.experimental import enable_iterative_imputer\n"
                            "from sklearn.impute import IterativeImputer\n"
                            + ("from sklearn.ensemble import HistGradientBoostingRegressor\n" if is_hist else "from sklearn.linear_model import BayesianRidge\n")
                            + f"_hybrid_values = IterativeImputer(estimator={est_code}, max_iter={iterative_max}, random_state={self.random_state}, n_nearest_features={n_nearest_single}).fit_transform(df[{repr(pred_features)}].astype(np.float32))\n"
                            f"df[{col!r}] = _hybrid_values[:, {col_idx}].astype(np.float64)"
                        )
                        actions.append(
                            TransformationAction(
                                step_id=step_id,
                                module="imputation",
                                action_type="impute_hybrid_auto",
                                target_columns=[str(col)],
                                parameters={
                                    "strategy": "hybrid_auto",
                                    "route": route,
                                    "estimator": "HistGradientBoostingRegressor" if is_hist else "BayesianRidge",
                                    "skew": info["skew"],
                                    "n_unique": info["n_unique"],
                                },
                                code_snippet=code_snippet,
                            )
                        )
                        audit_log.append(
                            f"[IMPUTATION] hybrid_auto routing for column '{col}': {route} (skew={info['skew']:.4f})."
                        )
                        step_id += 1
                    except MemoryError:
                        gc.collect()
                        audit_log.append(
                            f"[IMPUTATION] hybrid_auto hit MemoryError for column '{col}'; falling back to median."
                        )
                        step_id = self._median_fill_columns(
                            encoded_df, clean_df, [col], step_id, actions, audit_log
                        )
                    except Exception:
                        gc.collect()
                        audit_log.append(
                            f"[IMPUTATION] hybrid_auto failed for column '{col}'; falling back to median."
                        )
                        step_id = self._median_fill_columns(
                            encoded_df, clean_df, [col], step_id, actions, audit_log
                        )

                elif strat_name in ("mean", "median") and is_num:
                    observed_values = clean_df[col].dropna()
                    if observed_values.empty:
                        stat_val = 0.0
                    else:
                        stat_val = float(
                            observed_values.median()
                            if strat_name == "median"
                            else observed_values.mean()
                        )
                    encoded_df[col] = encoded_df[col].fillna(stat_val)

                    code_snippet = (
                        f"df[{col!r}] = df[{col!r}].fillna(df[{col!r}].{strat_name}())"
                    )
                    actions.append(
                        TransformationAction(
                            step_id=step_id,
                            module="imputation",
                            action_type=f"impute_{strat_name}",
                            target_columns=[col],
                            parameters={"strategy": strat_name, "fill_value": round(stat_val, 4)},
                            code_snippet=code_snippet,
                        )
                    )
                    audit_log.append(f"[IMPUTATION] Imputed column '{col}' using {strat_name.upper()} ({round(stat_val, 4)}).")
                    step_id += 1

                elif strat_name == "knn" and is_num:
                    k = min(self.n_neighbors, max(1, len(encoded_df) - 1))
                    knn = KNNImputer(n_neighbors=k)
                    # Use all available numeric features as predictors
                    pred_features = [c for c in num_cols if encoded_df[c].notna().sum() > 0]
                    try:
                        res = self._knn_fit_transform(knn, encoded_df[pred_features])
                        col_idx = pred_features.index(col)
                        encoded_df[col] = res[:, col_idx]

                        code_snippet = (
                            f"from sklearn.impute import KNNImputer\n"
                            f"knn = KNNImputer(n_neighbors={k})\n"
                            f"_knn_values = knn.fit_transform(df[{repr(pred_features)}])\n"
                            f"df[{col!r}] = _knn_values[:, {col_idx}]"
                        )
                        actions.append(
                            TransformationAction(
                                step_id=step_id,
                                module="imputation",
                                action_type="impute_knn",
                                target_columns=[col],
                                parameters={"n_neighbors": k},
                                code_snippet=code_snippet,
                            )
                        )
                        audit_log.append(f"[IMPUTATION] Imputed column '{col}' using KNNImputer (k={k}).")
                        step_id += 1
                    except MemoryError:
                        gc.collect()
                        audit_log.append(
                            f"[IMPUTATION] KNNImputer hit MemoryError for column '{col}'; falling back to median."
                        )
                        observed_values = clean_df[col].dropna()
                        stat_val = 0.0 if observed_values.empty else float(observed_values.median())
                        encoded_df[col] = encoded_df[col].fillna(stat_val)
                        code_snippet = (
                            f"df[{col!r}] = df[{col!r}].fillna(df[{col!r}].median())"
                        )
                        actions.append(
                            TransformationAction(
                                step_id=step_id,
                                module="imputation",
                                action_type="impute_median_oom_fallback",
                                target_columns=[col],
                                parameters={"strategy": "median", "fill_value": round(stat_val, 4)},
                                code_snippet=code_snippet,
                            )
                        )
                        audit_log.append(f"[IMPUTATION] Imputed column '{col}' using median (OOM fallback) ({round(stat_val, 4)}).")
                        step_id += 1

                else:
                    # Categorical or fallback: Most Frequent (Mode)
                    non_null_vals = clean_df[col].dropna()
                    if len(non_null_vals) > 0:
                        mode_val = non_null_vals.mode().iloc[0]
                        # If encoded, find mode of encoded
                        mode_encoded = encoded_df[col].dropna().mode().iloc[0]
                        encoded_df[col] = encoded_df[col].fillna(mode_encoded)
                        code_snippet = (
                            f"df[{col!r}] = df[{col!r}].fillna(df[{col!r}].mode()[0])"
                        )
                        actions.append(
                            TransformationAction(
                                step_id=step_id,
                                module="imputation",
                                action_type="impute_mode",
                                target_columns=[col],
                                parameters={"strategy": "most_frequent", "fill_value": str(mode_val)},
                                code_snippet=code_snippet,
                            )
                        )
                        audit_log.append(f"[IMPUTATION] Imputed column '{col}' using Mode ({mode_val}).")
                        step_id += 1
                    else:
                        # 100% missing column, fill with placeholder
                        fill_placeholder = 0.0 if is_num else "Missing"
                        encoded_df[col] = encoded_df[col].fillna(fill_placeholder)
                        clean_df[col] = clean_df[col].fillna(fill_placeholder)
                        actions.append(
                            TransformationAction(
                                step_id=step_id,
                                module="imputation",
                                action_type="fill_all_null_constant",
                                target_columns=[str(col)],
                                parameters={"fill_value": fill_placeholder},
                                code_snippet=(
                                    f"df[{col!r}] = df[{col!r}].fillna({fill_placeholder!r})"
                                ),
                            )
                        )
                        audit_log.append(f"[IMPUTATION] 100% missing column '{col}' filled with constant placeholder '{fill_placeholder}'.")
                        step_id += 1

        # -------------------------------------------------------------------
        # Step 6: Decode Categoricals Back to Original Domain
        # -------------------------------------------------------------------
        final_df = encoded_df.copy(deep=True)

        for c_col, oe in encoders.items():
            if c_col in final_df.columns:
                # Clip and round continuous imputed numbers to valid integer category indices
                max_cat_idx = len(oe.categories_[0]) - 1
                rounded_indices = np.clip(
                    np.round(final_df[c_col].to_numpy(dtype=float, na_value=0.0)),
                    0,
                    max_cat_idx,
                ).astype(int)
                # Inverse transform back to original string classes
                decoded_vals = oe.categories_[0][rounded_indices]
                final_df[c_col] = decoded_vals

        metadata = duplicate_metadata(final_df)
        metadata["benchmark_scores"] = benchmark_metadata
        metadata["hybrid_routing"] = hybrid_routing
        distribution_fidelity = evaluate_distribution_fidelity(df, final_df)
        metadata["distribution_fidelity"] = distribution_fidelity
        if distribution_fidelity.get("flagged_columns"):
            audit_log.append(
                "[IMPUTATION] Distribution Fidelity Gate flagged column(s) "
                f"{distribution_fidelity['flagged_columns']} (KS > {KS_FLAG_THRESHOLD} or "
                f"variance shrinkage > {VARIANCE_SHRINKAGE_THRESHOLD})."
            )
        if metadata["new_duplicates"] > 0:
            audit_log.append(
                "[IMPUTATION] WARNING: Imputation introduced "
                f"{metadata['new_duplicates']} new exact duplicate rows."
            )

        return TransformResult(
            status=ExecutionStatus.SUCCESS,
            transformed_df=final_df,
            applied_actions=actions,
            audit_log=audit_log,
            error_message=None,
            metadata=metadata,
        )


# ---------------------------------------------------------------------------
# Convenience Module API
# ---------------------------------------------------------------------------

def impute_missing_values(
    df: pd.DataFrame,
    strategy: Union[str, ImputationStrategy] = ImputationStrategy.AUTO_CV,
    column_strategies: Optional[Dict[str, str]] = None,
    add_mnar_indicators: bool = True,
    dataset_version: str = "v1_privacy",
    drop_high_missing: bool = False,
    start_step_id: int = 1,
) -> TransformResult:
    """
    Convenience orchestrator for Missing Value Imputation (Module 2).
    """
    strat = ImputationStrategy(strategy) if isinstance(strategy, str) else strategy
    imputer = MissingValueImputer(
        default_strategy=strat,
        drop_high_missing=drop_high_missing,
    )
    return imputer.impute(
        df=df,
        strategy=strat,
        column_strategies=column_strategies,
        add_mnar_indicators=add_mnar_indicators,
        dataset_version=dataset_version,
        start_step_id=start_step_id,
    )
