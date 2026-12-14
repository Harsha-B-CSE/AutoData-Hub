"""
AutoData-Hub Missing Value Imputation Module (Module 2).
Exposes MissingValueImputer, ImputationStrategy, and impute_missing_values.
"""

from modules.imputation.imputer import (
    BenchmarkResult,
    ImputationStrategy,
    MissingValueImputer,
    classify_hybrid_column,
    evaluate_distribution_fidelity,
    impute_missing_values,
)
from modules.imputation.categorical_imputer import CategoricalClassifierImputer

ImputationEngine = MissingValueImputer

__all__ = [
    "ImputationStrategy",
    "BenchmarkResult",
    "MissingValueImputer",
    "impute_missing_values",
    "evaluate_distribution_fidelity",
    "classify_hybrid_column",
    "CategoricalClassifierImputer",
    "ImputationEngine",
]
