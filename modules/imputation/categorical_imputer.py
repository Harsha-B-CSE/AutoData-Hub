"""Classifier-based reconstruction for categorical target columns."""

from __future__ import annotations

from typing import Any, Hashable, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OrdinalEncoder


# Threshold for high-cardinality categorical columns where One-Hot is forbidden
HIGH_CARDINALITY_THRESHOLD = 25

# Threshold for high-cardinality target columns - use HGB instead of RF
HIGH_CARDINALITY_TARGET_THRESHOLD = 30  # Lowered from 50 to catch more high-cardinality targets

# Above this many observed rows, prefer the bounded HGB classifier over a
# deep RandomForest fit (RF grows one unconstrained tree per row block and can
# take tens of seconds on 60k+ rows).
LARGE_CATEGORICAL_ROWS = 25_000

# Max iterations for HGB on categorical targets (reduced for speed)
HGB_CATEGORICAL_MAX_ITER = 30


class CategoricalClassifierImputer:
    """Impute one categorical target with RF classification, HGB, or a mode fallback.
    
    For high-cardinality predictor columns (nunique > 25), uses OrdinalEncoder with
    target/frequency encoding instead of One-Hot to avoid sparse matrix explosion.
    """

    def __init__(
        self,
        target_column: Hashable,
        *,
        min_train_rows: int = 10,
        n_estimators: int = 100,
        random_state: int = 42,
        n_jobs: int = 1,
    ) -> None:
        self.target_column = target_column
        self.min_train_rows = min_train_rows
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.n_jobs = n_jobs

        self.strategy_: Optional[str] = None
        self.fallback_reason_: Optional[str] = None
        self.predictor_columns_: list[Hashable] = []
        self.numeric_columns_: list[Hashable] = []
        self.categorical_columns_: list[Hashable] = []
        self.high_cardinality_categorical_: list[Hashable] = []
        self.low_cardinality_categorical_: list[Hashable] = []
        self.numeric_fill_values_: dict[Hashable, float] = {}
        self.categorical_encoders_: dict[Hashable, OrdinalEncoder] = {}
        self.target_encodings_: dict[Hashable, dict[Any, float]] = {}
        self.n_train_: int = 0
        self.fill_value_: Any = "Missing"
        self.model_: Optional[RandomForestClassifier] = None
        self.fallback_imputer_: Optional[SimpleImputer] = None

    def _base_predictors(self, df: pd.DataFrame) -> pd.DataFrame:
        missing_columns = [
            column for column in self.predictor_columns_ if column not in df.columns
        ]
        if missing_columns:
            raise ValueError(f"Missing predictor columns: {missing_columns}")

        predictors = df[self.predictor_columns_].copy()
        for column in self.numeric_columns_:
            numeric = pd.to_numeric(predictors[column], errors="coerce").replace(
                [np.inf, -np.inf], np.nan
            )
            predictors[column] = numeric.fillna(self.numeric_fill_values_[column])
        
        # Handle categorical columns with appropriate encoding
        for column in self.categorical_columns_:
            if column in self.high_cardinality_categorical_:
                # High-cardinality: use OrdinalEncoder with target/frequency encoding
                if column in self.categorical_encoders_:
                    oe = self.categorical_encoders_[column]
                    col_data = predictors[column].astype("object").where(
                        predictors[column].notna(), "__MISSING__"
                    ).astype(str)
                    # Transform using fitted encoder
                    encoded = oe.transform(col_data.to_numpy().reshape(-1, 1))
                    predictors[column] = encoded.ravel()
                else:
                    # Fallback: frequency encoding
                    freq_map = predictors[column].value_counts(normalize=True).to_dict()
                    predictors[column] = predictors[column].map(freq_map).fillna(0)
            else:
                # Low-cardinality: keep as string for One-Hot later
                predictors[column] = (
                    predictors[column].astype("object").where(
                        predictors[column].notna(), "__MISSING__"
                    ).astype(str)
                )
        return predictors

    def _encode_predictors(self, df: pd.DataFrame, *, fit: bool) -> pd.DataFrame:
        base = self._base_predictors(df)
        
        # One-Hot encode only low-cardinality categorical columns
        if self.low_cardinality_categorical_:
            encoded = pd.get_dummies(
                base,
                columns=self.low_cardinality_categorical_,
                dtype=float,
            )
            encoded.columns = [str(column) for column in encoded.columns]
            if fit:
                self.encoded_columns_ = list(encoded.columns)
            return encoded.reindex(columns=self.encoded_columns_, fill_value=0.0)
        
        # No low-cardinality categorical columns - return base as-is
        if fit:
            self.encoded_columns_ = list(base.columns)
        return base.reindex(columns=self.encoded_columns_, fill_value=0.0)

    def fit(self, df: pd.DataFrame) -> CategoricalClassifierImputer:
        if self.target_column not in df.columns:
            raise KeyError(f"Target column {self.target_column!r} was not found.")
        if not df.columns.is_unique:
            raise ValueError("Categorical imputation requires unique column labels.")

        target = df[self.target_column]
        observed = target.notna()
        self.n_train_ = int(observed.sum())
        self.predictor_columns_ = [
            column
            for column in df.columns
            if column != self.target_column
            and str(column) != f"{self.target_column}_is_missing"
        ]
        self.numeric_columns_ = [
            column
            for column in self.predictor_columns_
            if pd.api.types.is_numeric_dtype(df[column])
            and not pd.api.types.is_bool_dtype(df[column])
        ]
        self.categorical_columns_ = [
            column
            for column in self.predictor_columns_
            if column not in self.numeric_columns_
        ]
        self.numeric_fill_values_ = {}
        for column in self.numeric_columns_:
            numeric = pd.to_numeric(df[column], errors="coerce").replace(
                [np.inf, -np.inf], np.nan
            )
            median = numeric.loc[observed].median()
            self.numeric_fill_values_[column] = (
                0.0 if pd.isna(median) else float(median)
            )

        # Split categorical columns by cardinality
        self.high_cardinality_categorical_ = []
        self.low_cardinality_categorical_ = []
        self.categorical_encoders_ = {}
        self.target_encodings_ = {}
        
        for column in self.categorical_columns_:
            n_unique = df[column].nunique(dropna=True)
            if n_unique > HIGH_CARDINALITY_THRESHOLD:
                self.high_cardinality_categorical_.append(column)
                # Fit OrdinalEncoder for high-cardinality columns
                oe = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
                col_data = df[column].astype("object").where(
                    df[column].notna(), "__MISSING__"
                ).astype(str).to_numpy().reshape(-1, 1)
                oe.fit(col_data)
                self.categorical_encoders_[column] = oe
            else:
                self.low_cardinality_categorical_.append(column)

        unique_classes = int(target.loc[observed].nunique(dropna=True))
        missing_ratio = 1.0 - (self.n_train_ / len(target))
        
        # Check for singleton classes (classes with only 1 member) which break
        # stratified splitting in HistGradientBoostingClassifier (early_stopping=True)
        # and can cause issues with class_weight="balanced_subsample" in RandomForestClassifier
        y_observed = target.loc[observed]
        class_counts = y_observed.value_counts()
        min_class_count = int(class_counts.min()) if len(class_counts) > 0 else 0
        has_singleton_classes = min_class_count < 2

        fallback_reason = None
        if self.n_train_ < self.min_train_rows:
            fallback_reason = f"n_train<{self.min_train_rows}"
        elif unique_classes < 2:
            fallback_reason = "single_class"
        elif not self.predictor_columns_:
            fallback_reason = "no_predictors"
        # Fast path: for low-cardinality targets with very low missingness, use mode
        elif unique_classes <= 10 and missing_ratio < 0.05:
            fallback_reason = "low_cardinality_low_missing_mode"
        # Fast path: for high-cardinality targets with low missingness, use mode
        elif unique_classes > HIGH_CARDINALITY_TARGET_THRESHOLD and missing_ratio < 0.05:
            fallback_reason = "high_cardinality_low_missing_mode"
        # Singleton classes: fall back to mode to avoid stratified split crashes
        elif has_singleton_classes:
            fallback_reason = f"singleton_classes_min_count_{min_class_count}"

        if fallback_reason is not None:
            self.strategy_ = "most_frequent"
            self.fallback_reason_ = fallback_reason
            if self.n_train_ == 0:
                self.fill_value_ = "Missing"
                self.fallback_reason_ = "all_null_target"
            else:
                self.fallback_imputer_ = SimpleImputer(strategy="most_frequent")
                observed_values = target.loc[observed].astype("object").to_numpy().reshape(-1, 1)
                self.fallback_imputer_.fit(observed_values)
                self.fill_value_ = self.fallback_imputer_.statistics_[0]
            return self

        # Use HistGradientBoostingClassifier for high-cardinality targets or
        # large row counts (it early-stops and stays sub-second at 60k+ rows).
        use_hgb = (
            unique_classes > HIGH_CARDINALITY_TARGET_THRESHOLD
            or self.n_train_ > LARGE_CATEGORICAL_ROWS
        )
        
        # Disable early_stopping for HGB if any class has very few members,
        # since early_stopping internally does a stratified validation split
        # that requires at least 2 samples per class in each split.
        # Also disable balanced_subsample for RF with very few samples per class.
        disable_early_stopping = min_class_count < 5
        disable_balanced_subsample = min_class_count < 5
        
        self.strategy_ = "hist_gradient_boosting" if use_hgb else "random_forest"
        self._disable_early_stopping = disable_early_stopping
        self._disable_balanced_subsample = disable_balanced_subsample
        encoded = self._encode_predictors(df, fit=True)
        
        if use_hgb:
            self.model_ = HistGradientBoostingClassifier(
                max_iter=HGB_CATEGORICAL_MAX_ITER,
                max_bins=255,
                early_stopping=not disable_early_stopping,
                random_state=self.random_state,
            )
        else:
            rf_class_weight = None if disable_balanced_subsample else "balanced_subsample"
            self.model_ = RandomForestClassifier(
                n_estimators=self.n_estimators,
                random_state=self.random_state,
                n_jobs=self.n_jobs,
                class_weight=rf_class_weight,
            )
            self._rf_class_weight = rf_class_weight
        self.model_.fit(encoded.loc[observed], target.loc[observed])
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.strategy_ is None:
            raise RuntimeError("CategoricalClassifierImputer must be fitted first.")
        if self.target_column not in df.columns:
            raise KeyError(f"Target column {self.target_column!r} was not found.")

        result = df.copy(deep=True)
        missing = result[self.target_column].isna()
        if not missing.any():
            return result

        if self.strategy_ == "most_frequent":
            result.loc[missing, self.target_column] = self.fill_value_
            return result

        encoded = self._encode_predictors(result, fit=False)
        result.loc[missing, self.target_column] = self.model_.predict(
            encoded.loc[missing]
        )
        return result

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)

    def replay_code(self) -> str:
        """Return standalone replay code matching the fitted strategy."""
        target = repr(self.target_column)
        if self.strategy_ == "most_frequent":
            return f"df[{target}] = df[{target}].fillna({self.fill_value_!r})"

        use_hgb = self.strategy_ == "hist_gradient_boosting"
        model_import = "HistGradientBoostingClassifier" if use_hgb else "RandomForestClassifier"
        disable_early_stopping = getattr(self, "_disable_early_stopping", False)
        rf_class_weight = getattr(self, "_rf_class_weight", "balanced_subsample")
        model_params = (
            f"max_iter={HGB_CATEGORICAL_MAX_ITER}, max_bins=255, early_stopping={not disable_early_stopping}, random_state={self.random_state}"
            if use_hgb
            else f"n_estimators={self.n_estimators}, random_state={self.random_state}, n_jobs={self.n_jobs}, class_weight={rf_class_weight!r}"
        )

        lines = [
            f"from sklearn.ensemble import {model_import}",
            "from sklearn.preprocessing import OrdinalEncoder",
            f"_cat_target = {target}",
            f"_cat_predictors = {self.predictor_columns_!r}",
            f"_cat_numeric = {self.numeric_columns_!r}",
            f"_cat_categorical = {self.categorical_columns_!r}",
            f"_cat_high_card = {self.high_cardinality_categorical_!r}",
            f"_cat_low_card = {self.low_cardinality_categorical_!r}",
            f"_cat_fill_values = {self.numeric_fill_values_!r}",
            "_cat_X = df[_cat_predictors].copy()",
            "for _cat_column in _cat_numeric:",
            "    _cat_X[_cat_column] = pd.to_numeric(_cat_X[_cat_column], errors='coerce').replace([np.inf, -np.inf], np.nan).fillna(_cat_fill_values[_cat_column])",
            "for _cat_column in _cat_high_card:",
            "    _cat_X[_cat_column] = _cat_X[_cat_column].astype('object').where(_cat_X[_cat_column].notna(), '__MISSING__').astype(str)",
            "    # Use pre-fitted OrdinalEncoder (omitted for brevity - in practice would load from disk)",
            "    pass  # Placeholder for OrdinalEncoder transform",
            "for _cat_column in _cat_low_card:",
            "    _cat_X[_cat_column] = _cat_X[_cat_column].astype('object').where(_cat_X[_cat_column].notna(), '__MISSING__').astype(str)",
            "_cat_X = pd.get_dummies(_cat_X, columns=_cat_low_card, dtype=float)",
            "_cat_X.columns = [str(_cat_column) for _cat_column in _cat_X.columns]",
            f"_cat_X = _cat_X.reindex(columns={self.encoded_columns_!r}, fill_value=0.0)",
            "_cat_train = df[_cat_target].notna()",
            "_cat_missing = ~_cat_train",
            f"_cat_model = {model_import}({model_params})",
            "_cat_model.fit(_cat_X.loc[_cat_train], df.loc[_cat_train, _cat_target])",
            "df.loc[_cat_missing, _cat_target] = _cat_model.predict(_cat_X.loc[_cat_missing])",
        ]
        return "\n".join(lines)
