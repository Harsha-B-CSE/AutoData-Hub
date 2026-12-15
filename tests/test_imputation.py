import sys
from pathlib import Path
repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import pytest
import pandas as pd
import numpy as np

from core.schema_inference import ExecutionStatus, TransformResult, TransformationAction
from modules.imputation import (
    CategoricalClassifierImputer,
    ImputationEngine,
    ImputationStrategy,
    MissingValueImputer,
    impute_missing_values,
)
from modules.imputation.engine import MissingValueImputer as EngineMissingValueImputer
from modules.imputation.imputer import MAX_FULL_KNN_ROWS, _RF_N_JOBS
from utils.ast_sandbox import validate_code


def _numeric_missing_frame():
    return pd.DataFrame({
        "x1": [1.0, 2.0, 3.0, 4.0, 5.0, np.nan, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
        "x2": [2.0, 4.0, 6.0, 8.0, np.nan, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 24.0],
    })


def test_mixed_type_imputation_knn():
    """Validates mixed-type imputation using KNNImputer with categorical encoding and decoding."""
    df = pd.DataFrame({
        "num1": [1.0, 2.0, np.nan, 4.0, 5.0, 6.0],
        "num2": [10.0, 20.0, 30.0, np.nan, 50.0, 60.0],
        "cat1": ["Low", "High", "Low", "Medium", np.nan, "High"],
        "label": [1, 1, 0, 0, 1, 0],
    })

    result = impute_missing_values(
        df=df,
        strategy=ImputationStrategy.KNN,
        add_mnar_indicators=False,
    )

    assert isinstance(result, TransformResult)
    assert result.status == ExecutionStatus.SUCCESS
    assert result.error_message is None

    transformed = result.transformed_df
    assert transformed is not None
    # No NaNs remaining in imputed columns
    assert transformed["num1"].isna().sum() == 0
    assert transformed["num2"].isna().sum() == 0
    assert transformed["cat1"].isna().sum() == 0

    # Categorical preserved as string domain
    assert set(transformed["cat1"].unique()).issubset({"Low", "Medium", "High"})

    # Immutability check
    assert df["num1"].isna().sum() == 1


def test_mice_iterative_imputer():
    """Validates IterativeImputer (MICE) using BayesianRidge."""
    df = pd.DataFrame({
        "feature_a": [10.0, 20.0, 30.0, np.nan, 50.0, 60.0, 70.0, 80.0],
        "feature_b": [100.0, 200.0, np.nan, 400.0, 500.0, 600.0, 700.0, 800.0],
        "feature_c": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
    })

    result = impute_missing_values(
        df=df,
        strategy=ImputationStrategy.MICE_RIDGE,
        add_mnar_indicators=False,
    )

    assert result.status == ExecutionStatus.SUCCESS
    assert result.transformed_df["feature_a"].isna().sum() == 0
    assert result.transformed_df["feature_b"].isna().sum() == 0
    assert len(result.applied_actions) >= 1
    assert "IterativeImputer" in result.applied_actions[0].code_snippet


def test_cv_benchmark_and_model_selection():
    """Tests dynamic Cross-Validation RMSE benchmark on features with artificial missingness."""
    df = pd.DataFrame({
        "x1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, np.nan, 12.0],
        "x2": [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 24.0],
        "category": ["A", "B", "A", "B", "A", "B", "A", "B", "A", "B", "A", "B"],
    })

    imputer = MissingValueImputer(default_strategy=ImputationStrategy.AUTO_CV)
    benchmark_res = imputer.benchmark_dataset(df)

    assert "scores" in benchmark_res
    assert "recommendations" in benchmark_res
    assert "x1" in benchmark_res["scores"]
    assert len(benchmark_res["scores"]["x1"]) >= 2
    # Verify recommended imputer chosen
    rec = benchmark_res["recommendations"]["x1"]
    assert rec in ("mean", "median", "knn", "mice_ridge")

    # Run full imputation using AUTO_CV
    res_auto = imputer.impute(df, strategy=ImputationStrategy.AUTO_CV)
    assert res_auto.status == ExecutionStatus.SUCCESS
    assert res_auto.transformed_df["x1"].isna().sum() == 0


def test_mnar_flagging_and_high_missingness_safeguard():
    """Validates MNAR binary indicator column creation and >95% high missingness safeguard."""
    # 20 rows, col_high has 19 nulls (95%), col_mnar has 5 nulls (25% > 15% threshold)
    df = pd.DataFrame({
        "id": list(range(20)),
        "col_high": [np.nan] * 19 + [42.0],  # 95% missing
        "col_mnar": [10.0] * 15 + [np.nan] * 5,  # 25% missing
        "col_clean": list(range(20)),
    })

    imputer = MissingValueImputer(
        high_missing_threshold=0.90,
        mnar_threshold=0.15,
        drop_high_missing=True,
    )
    result = imputer.impute(df)

    assert result.status == ExecutionStatus.SUCCESS
    transformed = result.transformed_df

    # 1. High missing column (>90%) should be dropped when drop_high_missing=True
    assert "col_high" not in transformed.columns

    # 2. MNAR indicator column created for col_mnar
    assert "col_mnar_is_missing" in transformed.columns
    # Indicator is 1 where col_mnar was null, and 0 where it was observed
    assert (transformed["col_mnar_is_missing"] == df["col_mnar"].isna().astype(int)).all()

    # 3. No row dropping (all 20 rows preserved)
    assert len(transformed) == 20

    # 4. Immutability
    assert len(df.columns) == 4


def test_zero_framework_leakage():
    """Verifies that modules/imputation/ contains zero Streamlit or UI library imports."""
    import inspect
    import modules.imputation.imputer as imputer_module
    source = inspect.getsource(imputer_module)
    assert "import streamlit" not in source
    assert "from streamlit" not in source
    # Check for st. as a module access pattern (st.something), not substrings
    import re
    st_pattern = re.compile(r'\bst\.\w+')
    assert not st_pattern.search(source), f"Found Streamlit usage: {st_pattern.findall(source)}"


def test_single_row_auto_cv_skips_cross_validation():
    frame = pd.DataFrame({"value": [np.nan], "label": ["only-row"]})
    result = impute_missing_values(
        frame,
        strategy=ImputationStrategy.AUTO_CV,
        add_mnar_indicators=False,
    )

    assert result.status == ExecutionStatus.SUCCESS
    assert result.transformed_df["value"].iloc[0] == 0.0
    assert any("skipped cross-validation" in entry for entry in result.audit_log)


def test_categorical_classifier_uses_random_forest_deterministically():
    frame = pd.DataFrame({
        "signal": list(range(20)),
        "segment": ["low" if value < 10 else "high" for value in range(20)],
        "region": ["north", "south"] * 10,
    })
    frame.loc[[2, 7, 12, 17], "segment"] = np.nan
    original = frame.copy(deep=True)

    first = CategoricalClassifierImputer("segment", random_state=7, n_jobs=1)
    second = CategoricalClassifierImputer("segment", random_state=7, n_jobs=1)
    first_output = first.fit_transform(frame)
    second_output = second.fit_transform(frame)

    assert first.strategy_ == "random_forest"
    assert first.n_train_ == 16
    assert first_output["segment"].isna().sum() == 0
    assert set(first_output["segment"]) <= {"low", "high"}
    pd.testing.assert_series_equal(first_output["segment"], second_output["segment"])
    pd.testing.assert_frame_equal(frame, original)


def test_categorical_classifier_fallback_and_unknown_predictors():
    training = pd.DataFrame({
        "value": range(9),
        "region": ["north"] * 6 + ["south"] * 3,
        "target": ["A"] * 7 + ["B", np.nan],
    })
    imputer = CategoricalClassifierImputer("target")
    output = imputer.fit_transform(training)
    assert imputer.strategy_ == "most_frequent"
    assert imputer.fallback_reason_ == "n_train<10"
    assert output["target"].iloc[-1] == "A"

    transform_frame = training.copy(deep=True)
    transform_frame.loc[8, "region"] = "unknown-region"
    assert imputer.transform(transform_frame)["target"].isna().sum() == 0


def test_integrated_categorical_action_and_duplicate_metadata_replay():
    frame = pd.DataFrame({"x": [1, 1], "category": ["A", np.nan]})
    result = impute_missing_values(
        frame,
        strategy=ImputationStrategy.AUTO_CV,
        add_mnar_indicators=False,
    )

    assert {
        key: result.metadata[key]
        for key in (
            "pre_imputation_duplicate_count",
            "post_imputation_duplicate_count",
            "new_duplicates",
        )
    } == {
        "pre_imputation_duplicate_count": 0,
        "post_imputation_duplicate_count": 1,
        "new_duplicates": 1,
    }
    assert result.applied_actions[0].action_type == "impute_categorical_most_frequent"
    validate_code(result.applied_actions[0].code_snippet)

    replay = frame.copy(deep=True)
    exec(result.applied_actions[0].code_snippet, {"df": replay, "pd": pd, "np": np})
    pd.testing.assert_frame_equal(replay, result.transformed_df)


def test_engine_facade_preserves_public_class_identity():
    assert ImputationEngine is MissingValueImputer
    assert EngineMissingValueImputer is MissingValueImputer


def test_integrated_random_forest_action_replays_exactly():
    frame = pd.DataFrame({
        "signal": list(range(20)),
        "target": ["low" if value < 10 else "high" for value in range(20)],
    })
    frame.loc[[1, 6, 13, 18], "target"] = np.nan
    result = impute_missing_values(
        frame,
        strategy=ImputationStrategy.AUTO_CV,
        add_mnar_indicators=False,
    )
    action = next(
        item
        for item in result.applied_actions
        if item.action_type == "impute_categorical_rf"
    )
    validate_code(action.code_snippet)

    replay = frame.copy(deep=True)
    exec(action.code_snippet, {"df": replay, "pd": pd, "np": np})
    pd.testing.assert_series_equal(
        replay["target"],
        result.transformed_df["target"],
    )


def test_all_null_columns_are_filled_and_recorded():
    frame = pd.DataFrame({
        "numeric": [np.nan] * 12,
        "category": pd.Series([None] * 12, dtype="object"),
    })
    result = impute_missing_values(
        frame,
        strategy=ImputationStrategy.KNN,
        add_mnar_indicators=False,
    )

    assert result.status == ExecutionStatus.SUCCESS
    assert not result.transformed_df.isna().any().any()
    assert result.transformed_df["numeric"].eq(0.0).all()
    assert result.transformed_df["category"].eq("Missing").all()
    action_types = {action.action_type for action in result.applied_actions}
    assert "fill_all_null_numeric" in action_types
    assert "fill_all_null_categorical" in action_types


def test_auto_cv_scores_survive_in_transform_metadata():
    frame = _numeric_missing_frame()
    result = impute_missing_values(
        frame,
        strategy=ImputationStrategy.AUTO_CV,
        add_mnar_indicators=False,
    )
    benchmark = result.metadata["benchmark_scores"]
    assert benchmark["scores"]
    assert benchmark["recommendations"]


def test_per_column_knn_replay_does_not_overwrite_other_targets():
    frame = pd.DataFrame({
        "x": [1.0, np.nan, 3.0, 4.0, 5.0],
        "y": [10.0, 20.0, np.nan, 40.0, 50.0],
    })
    result = impute_missing_values(
        frame,
        strategy=ImputationStrategy.MEDIAN,
        column_strategies={"x": "knn", "y": "median"},
        add_mnar_indicators=False,
    )
    replay = frame.copy(deep=True)
    for action in result.applied_actions:
        validate_code(action.code_snippet)
        exec(action.code_snippet, {"df": replay, "pd": pd, "np": np})
    pd.testing.assert_frame_equal(replay, result.transformed_df)


def test_mice_rf_replay_serializes_runtime_estimator_configuration():
    result = impute_missing_values(
        _numeric_missing_frame(),
        strategy=ImputationStrategy.MICE_RF,
        add_mnar_indicators=False,
    )
    code = result.applied_actions[-1].code_snippet
    assert "n_estimators=15" in code
    assert "max_depth=6" in code
    assert "random_state=42" in code
    assert f"n_jobs={_RF_N_JOBS}" in code


def test_total_missing_zero_fast_path_skips_cv():
    """total_missing == 0 must skip CV benchmarking and return immediately."""
    df = pd.DataFrame({
        "a": [1.0, 2.0, 3.0],
        "b": [4.0, 5.0, 6.0],
        "cat": ["x", "y", "z"],
    })

    result = impute_missing_values(
        df,
        strategy=ImputationStrategy.AUTO_CV,
        add_mnar_indicators=False,
    )

    assert result.status == ExecutionStatus.SUCCESS
    assert result.transformed_df is not None
    assert not result.transformed_df.isna().any().any()
    # CV benchmarking skipped: no benchmark scores produced
    assert result.metadata.get("benchmark_scores") == {}
    assert any("100% complete" in entry for entry in result.audit_log)

    # Immutability of the source frame
    assert df["a"].isna().sum() == 0
    assert df["b"].isna().sum() == 0


def test_large_dataset_chunked_knn_auto_cv_no_nxn_matrix(monkeypatch):
    """6000-row dataset must impute via chunked KNN without an NxN distance matrix."""
    from sklearn.impute import KNNImputer

    rng = np.random.RandomState(42)
    n = 6000
    df = pd.DataFrame({
        "f1": rng.normal(size=n),
        "f2": rng.normal(size=n),
        "f3": rng.normal(size=n),
    })
    mask = rng.rand(n) < 0.1
    df.loc[mask, "f1"] = np.nan

    seen = {"max_fit_rows": 0}
    original_fit = KNNImputer.fit

    def recording_fit(self, X, y=None):
        seen["max_fit_rows"] = max(seen["max_fit_rows"], len(X))
        return original_fit(self, X, y)

    monkeypatch.setattr(KNNImputer, "fit", recording_fit)

    # Chunked KNN on the full 6000-row dataset must succeed without OOM
    result = impute_missing_values(
        df,
        strategy=ImputationStrategy.KNN,
        add_mnar_indicators=False,
    )
    assert result.status == ExecutionStatus.SUCCESS
    assert not result.transformed_df.isna().any().any()
    # KNN was fit on at most the subsample cap, never on all 6000 rows
    assert seen["max_fit_rows"] <= MAX_FULL_KNN_ROWS

    # auto_cv on the same large table (capped at 1500 rows, float32) must succeed
    imputer = MissingValueImputer(default_strategy=ImputationStrategy.AUTO_CV)
    bench = imputer.benchmark_dataset(df)
    assert bench["scores"]
    assert bench["recommendations"]


def test_memory_error_knn_falls_back_to_median(monkeypatch):
    """A KNN MemoryError must release memory and fall back to median, not crash."""
    from sklearn.impute import KNNImputer

    df = pd.DataFrame({
        "a": [1.0, 2.0, np.nan, 4.0, 5.0] * 20,
        "b": [10.0, np.nan, 30.0, 40.0, 50.0] * 20,
    })

    def boom(self, X):
        raise MemoryError("could not allocate 171048960 byte")

    monkeypatch.setattr(KNNImputer, "fit_transform", boom)

    result = impute_missing_values(
        df,
        strategy=ImputationStrategy.KNN,
        add_mnar_indicators=False,
    )

    assert result.status == ExecutionStatus.SUCCESS
    assert not result.transformed_df.isna().any().any()
    assert any(
        "MemoryError" in entry and "falling back to median" in entry
        for entry in result.audit_log
    )


def test_memory_error_mice_falls_back_to_median(monkeypatch):
    """A MICE MemoryError must release memory and fall back to median, not crash."""
    from sklearn.impute import IterativeImputer

    df = pd.DataFrame({
        "a": [1.0, 2.0, np.nan, 4.0, 5.0] * 20,
        "b": [10.0, np.nan, 30.0, 40.0, 50.0] * 20,
    })

    def boom(self, X):
        raise MemoryError("could not allocate 171048960 byte")

    monkeypatch.setattr(IterativeImputer, "fit_transform", boom)

    result = impute_missing_values(
        df,
        strategy=ImputationStrategy.MICE_RIDGE,
        add_mnar_indicators=False,
    )

    assert result.status == ExecutionStatus.SUCCESS
    assert not result.transformed_df.isna().any().any()
    assert any(
        "MemoryError" in entry and "falling back to median" in entry
        for entry in result.audit_log
    )


def _singleton_mixed_frame(seed: int = 42, n: int = 100):
    """
    Create a mixed-type dataset with singleton classes for regression testing.
    
    Contains:
    - Continuous float64 columns with unique values and missing cells
    - High-cardinality object column ('society') with singleton categories (count == 1) and missing cells
    - Low-cardinality object column ('area_type') with missing cells
    """
    rng = np.random.RandomState(seed)
    
    # Continuous numeric columns with unique values
    n_unique_vals = n
    continuous_1 = rng.normal(size=n) * 100 + 500  # Unique float values
    continuous_2 = rng.exponential(scale=2.0, size=n)  # Unique positive values
    
    # High-cardinality categorical: 'society' with many singleton categories
    # Create n_unique_societies societies, most with count=1, a few with count>1
    n_societies = max(50, n // 2)
    societies = [f"society_{i}" for i in range(n_societies)]
    # Assign societies such that many are singletons
    society_col = rng.choice(societies, size=n, replace=True)
    
    # Low-cardinality categorical: 'area_type' with few categories
    area_types = ["urban", "suburban", "rural", "commercial"]
    area_type_col = rng.choice(area_types, size=n, replace=True)
    
    df = pd.DataFrame({
        "continuous_1": continuous_1,
        "continuous_2": continuous_2,
        "society": society_col,
        "area_type": area_type_col,
    })
    
    # Introduce missing values
    mask_cont = rng.rand(n) < 0.15
    mask_society = rng.rand(n) < 0.15
    mask_area = rng.rand(n) < 0.15
    
    df.loc[mask_cont, "continuous_1"] = np.nan
    df.loc[mask_cont, "continuous_2"] = np.nan
    df.loc[mask_society, "society"] = np.nan
    df.loc[mask_area, "area_type"] = np.nan
    
    return df


@pytest.mark.parametrize("strategy", [
    "hybrid_auto",
    "auto_cv",
    "mice_ridge",
    "mice_rf",
    "knn",
    "median",
    "mean",
    "most_frequent",
])
def test_all_strategies_handle_singleton_classes(strategy):
    """
    Regression test: All imputation strategies must work cleanly on mixed datasets
    with singleton classes (categories with count == 1).
    
    Asserts for every strategy:
    1. Zero exceptions (ValueError never occurs)
    2. 0 remaining missing values in the imputed DataFrame
    3. Valid TransformResult / metrics returned
    """
    df = _singleton_mixed_frame(seed=42, n=100)
    
    # Verify the dataset has the expected properties
    assert df["continuous_1"].isna().sum() > 0
    assert df["continuous_2"].isna().sum() > 0
    assert df["society"].isna().sum() > 0
    assert df["area_type"].isna().sum() > 0
    # Verify singleton classes exist in 'society'
    society_counts = df["society"].value_counts()
    singleton_count = (society_counts == 1).sum()
    assert singleton_count > 0, "Test setup failed: no singleton classes in 'society'"
    
    # Run imputation with the given strategy
    try:
        result = impute_missing_values(
            df,
            strategy=strategy,
            add_mnar_indicators=False,
        )
    except ValueError as e:
        if "least populated classes in y have only 1 member" in str(e):
            pytest.fail(f"Strategy {strategy!r} raised singleton class ValueError: {e}")
        raise
    except Exception as e:
        pytest.fail(f"Strategy {strategy!r} raised unexpected exception: {type(e).__name__}: {e}")
    
    # Assert: Valid TransformResult returned
    assert isinstance(result, TransformResult), f"Strategy {strategy!r} did not return TransformResult"
    assert result.status == ExecutionStatus.SUCCESS, f"Strategy {strategy!r} failed: {result.error_message}"
    assert result.error_message is None, f"Strategy {strategy!r} has error: {result.error_message}"
    
    # Assert: 0 remaining missing values in imputed DataFrame
    transformed = result.transformed_df
    assert transformed is not None, f"Strategy {strategy!r} returned None transformed_df"
    total_missing = int(transformed.isna().sum().sum())
    assert total_missing == 0, f"Strategy {strategy!r} left {total_missing} missing values"
    
    # Assert: Categorical columns preserve valid domain
    assert set(transformed["area_type"].unique()).issubset({"urban", "suburban", "rural", "commercial", "Missing"})
    # Society column should have imputed values (may include original societies or mode)
    assert transformed["society"].isna().sum() == 0
    
    # Assert: Numeric columns have no NaN and reasonable values
    assert transformed["continuous_1"].isna().sum() == 0
    assert transformed["continuous_2"].isna().sum() == 0
    assert np.isfinite(transformed["continuous_1"]).all()
    assert np.isfinite(transformed["continuous_2"]).all()
    
    # Assert: Metadata contains expected keys
    assert "benchmark_scores" in result.metadata
    assert "distribution_fidelity" in result.metadata
    assert "hybrid_routing" in result.metadata
    assert "pre_imputation_duplicate_count" in result.metadata
    assert "post_imputation_duplicate_count" in result.metadata
    assert "new_duplicates" in result.metadata
