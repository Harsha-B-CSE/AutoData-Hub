import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import json

import numpy as np
import pandas as pd
import pytest

from core.lineage import (
    PipelineManifest,
    compute_artifact_sha256,
    compute_dataframe_sha256,
)
from core.schema_inference import ExecutionStatus
from modules.imputation.imputer import (
    ImputationStrategy,
    MissingValueImputer,
    classify_hybrid_column,
    evaluate_distribution_fidelity,
    impute_missing_values,
)


def _synthetic_mixed_frame(seed: int = 42, n: int = 300):
    """Skewed + symmetric numeric columns correlated with a predictor, plus a categorical."""
    rng = np.random.RandomState(seed)
    x = rng.normal(size=n)
    skewed = np.exp(0.8 * x + rng.normal(scale=0.3, size=n))
    symmetric = 2.0 * x + rng.normal(scale=0.5, size=n)
    segment = np.where(x > 0, "high", "low")
    truth = pd.DataFrame(
        {"x": x, "skewed": skewed, "symmetric": symmetric, "segment": segment}
    )
    df = truth.copy(deep=True)
    df.loc[rng.rand(n) < 0.2, "skewed"] = np.nan
    df.loc[rng.rand(n) < 0.2, "symmetric"] = np.nan
    df.loc[rng.rand(n) < 0.2, "segment"] = np.nan
    return df, truth


def test_hybrid_auto_routes_per_column_and_beats_mean_on_skewed():
    df, truth = _synthetic_mixed_frame()

    # Direct routing classification probes.
    assert classify_hybrid_column(df["skewed"])["route"] == "hist_gradient_boosting"
    assert classify_hybrid_column(df["symmetric"])["route"] == "mice_ridge_bounded"
    assert classify_hybrid_column(df["segment"])["route"] == "categorical_classifier"
    assert abs(classify_hybrid_column(df["skewed"])["skew"]) > 1.5
    assert abs(classify_hybrid_column(df["symmetric"])["skew"]) <= 1.5

    result = impute_missing_values(
        df, strategy=ImputationStrategy.HYBRID_AUTO, add_mnar_indicators=False
    )
    assert result.status == ExecutionStatus.SUCCESS
    transformed = result.transformed_df
    assert transformed is not None
    assert transformed[["skewed", "symmetric", "segment"]].isna().sum().sum() == 0
    # Categorical domain is preserved (classifier / mode-preserving route).
    assert set(transformed["segment"].unique()).issubset({"low", "high"})

    routing = result.metadata["hybrid_routing"]
    assert routing["skewed"]["route"] == "hist_gradient_boosting"
    assert routing["skewed"]["estimator"] == "HistGradientBoostingRegressor"
    assert routing["symmetric"]["route"] == "mice_ridge_bounded"
    assert routing["symmetric"]["estimator"] == "BayesianRidge"

    action_types = {action.action_type for action in result.applied_actions}
    assert "impute_hybrid_hist_gradient_boosting" in action_types
    assert "impute_hybrid_mice_ridge" in action_types
    assert any(
        "HistGradientBoostingRegressor(max_iter=60, max_depth=5, random_state=42)"
        in action.code_snippet
        for action in result.applied_actions
    )

    # Lower RMSE than naive mean imputation on the masked skewed cells.
    masked = df["skewed"].isna()
    mean_fill = df["skewed"].mean()
    rmse_mean = float(np.sqrt(np.mean((mean_fill - truth.loc[masked, "skewed"]) ** 2)))
    rmse_hybrid = float(
        np.sqrt(
            np.mean(
                (transformed.loc[masked, "skewed"] - truth.loc[masked, "skewed"]) ** 2
            )
        )
    )
    assert rmse_hybrid < rmse_mean

    # Distribution gate is attached to the report metadata.
    fidelity = result.metadata["distribution_fidelity"]
    assert fidelity["mean_ks_stat"] < 0.15
    assert "skewed" in fidelity["columns"]


def test_hybrid_auto_result_is_replayable_via_action_snippets():
    df, _truth = _synthetic_mixed_frame(seed=7, n=200)
    result = impute_missing_values(
        df, strategy="hybrid_auto", add_mnar_indicators=False
    )
    assert result.status == ExecutionStatus.SUCCESS

    replay = df.copy(deep=True)
    for action in result.applied_actions:
        exec(action.code_snippet, {"df": replay, "pd": pd, "np": np})
    pd.testing.assert_frame_equal(replay, result.transformed_df)


def test_evaluate_distribution_fidelity_flags_variance_collapse():
    rng = np.random.RandomState(7)
    n = 200
    truth = pd.DataFrame(
        {
            "good": rng.normal(size=n),
            "collapsed": rng.normal(loc=10.0, scale=5.0, size=n),
        }
    )
    original = truth.copy(deep=True)
    mask_good = rng.rand(n) < 0.4
    mask_collapsed = rng.rand(n) < 0.4
    original.loc[mask_good, "good"] = np.nan
    original.loc[mask_collapsed, "collapsed"] = np.nan

    imputed = original.copy(deep=True)
    imputed.loc[mask_good, "good"] = truth.loc[mask_good, "good"]
    # Variance-collapsed fill: every missing cell becomes the observed mean.
    imputed.loc[mask_collapsed, "collapsed"] = original["collapsed"].mean()

    fidelity = evaluate_distribution_fidelity(original, imputed)
    assert fidelity["n_columns_evaluated"] == 2
    assert "collapsed" in fidelity["flagged_columns"]
    assert "good" not in fidelity["flagged_columns"]

    collapsed = fidelity["columns"]["collapsed"]
    assert collapsed["variance_shrinkage"] > 0.25
    assert collapsed["flagged"] is True
    assert collapsed["ks_stat"] >= 0.0
    assert collapsed["normalized_wasserstein"] >= 0.0

    good = fidelity["columns"]["good"]
    assert good["flagged"] is False
    assert good["ks_stat"] <= 0.15

    expected_mean = (good["ks_stat"] + collapsed["ks_stat"]) / 2.0
    assert fidelity["mean_ks_stat"] == pytest.approx(expected_mean, abs=1e-5)
    assert fidelity["max_ks_stat"] == pytest.approx(
        max(good["ks_stat"], collapsed["ks_stat"]), abs=1e-9
    )

    # Instance method delegates to the module-level gate.
    imputer = MissingValueImputer()
    assert imputer.evaluate_distribution_fidelity(original, imputed) == fidelity


def test_evaluate_distribution_fidelity_identical_and_empty():
    frame = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]})
    identical = evaluate_distribution_fidelity(frame, frame.copy(), columns=["a"])
    assert identical["columns"]["a"]["ks_stat"] == 0.0
    assert identical["flagged_columns"] == []

    empty = evaluate_distribution_fidelity(None, None)
    assert empty["mean_ks_stat"] == 0.0
    assert empty["max_ks_stat"] == 0.0
    assert empty["flagged_columns"] == []


def test_pipeline_manifest_serializes_with_deterministic_hash(tmp_path):
    df, _truth = _synthetic_mixed_frame(seed=3, n=50)
    snippet = (
        "from modules.imputation.imputer import impute_missing_values\n"
        "result = impute_missing_values(df, strategy='hybrid_auto')\n"
        "df_imputed = result.transformed_df"
    )
    manifest = PipelineManifest.for_dataframe(
        df,
        modality="tabular",
        parameters={
            "strategy": ImputationStrategy.HYBRID_AUTO,
            "n_neighbors": np.int64(5),
            "mice_max_iter": 5,
        },
        quality_delta={
            "mean_ks_stat": 0.03,
            "max_ks_stat": 0.05,
            "flagged_columns": ["skewed"],
            "overflow": float("inf"),
        },
        reproducible_snippet=snippet,
    )

    # Deterministic input hashing: equal frames hash equally, any change differs.
    assert manifest.input_sha256 == compute_dataframe_sha256(df.copy(deep=True))
    assert len(manifest.input_sha256) == 64
    mutated = df.copy(deep=True)
    mutated.iloc[0, 0] = 999.0
    assert compute_dataframe_sha256(mutated) != manifest.input_sha256
    assert compute_artifact_sha256(b"abc") == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )

    payload = manifest.to_dict()
    assert payload["modality"] == "tabular"
    assert payload["parameters"]["strategy"] == "hybrid_auto"
    assert payload["parameters"]["n_neighbors"] == 5
    assert payload["quality_delta"]["overflow"] is None
    assert payload["reproducible_snippet"] == snippet
    assert "impute_missing_values" in payload["reproducible_snippet"]
    assert payload["created_at_utc"]
    assert payload["engine_version"]
    assert payload["hardware_tier"]

    # Valid JSON round-trip (allow_nan=False inside to_json must not raise).
    assert json.loads(manifest.to_json()) == payload

    # The reproducible snippet actually runs against a copy of the frame.
    namespace: dict = {"df": df.copy(deep=True)}
    exec(snippet, namespace)
    assert not namespace["df_imputed"].isna().sum().sum()

    # save_manifest writes valid JSON under the output directory.
    out_path = manifest.save_manifest(tmp_path)
    assert out_path.is_file()
    assert json.loads(out_path.read_text(encoding="utf-8")) == payload

    # Round-trip through from_dict and modality validation.
    assert PipelineManifest.from_dict(payload).to_dict() == payload
    with pytest.raises(ValueError):
        PipelineManifest(modality="audio", input_sha256="0" * 64)


def test_hybrid_auto_preserves_total_missing_zero_fast_path():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "cat": ["x", "y", "z"]})
    result = impute_missing_values(df, strategy="hybrid_auto", add_mnar_indicators=False)
    assert result.status == ExecutionStatus.SUCCESS
    assert result.metadata.get("benchmark_scores") == {}
    assert result.metadata["distribution_fidelity"]["mean_ks_stat"] == 0.0
    assert any("100% complete" in entry for entry in result.audit_log)
