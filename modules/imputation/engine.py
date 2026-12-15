"""Compatibility façade for the integrated multi-model imputation engine."""

from modules.imputation.categorical_imputer import CategoricalClassifierImputer
from modules.imputation.imputer import (
    MAX_FIT_ROWS,
    MAX_KNN_ROWS,
    BenchmarkResult,
    ImputationStrategy,
    MissingValueImputer,
    classify_hybrid_column,
    evaluate_distribution_fidelity,
    impute_missing_values,
)

ImputationEngine = MissingValueImputer

__all__ = [
    "MAX_FIT_ROWS",
    "MAX_KNN_ROWS",
    "BenchmarkResult",
    "CategoricalClassifierImputer",
    "ImputationEngine",
    "ImputationStrategy",
    "MissingValueImputer",
    "classify_hybrid_column",
    "evaluate_distribution_fidelity",
    "impute_missing_values",
]
