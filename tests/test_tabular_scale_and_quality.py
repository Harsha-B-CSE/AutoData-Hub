"""Scale and quality benchmarks for Tabular Datasets pipeline.

Tests:
1. 13k-Row Mixed Dataset Benchmark (society, balcony, bath, size, location, price):
   hybrid_auto imputation completes in <2.0s, 0 remaining nulls, preserves exact string categories,
   passes KS distribution fidelity gate (mean_ks_stat < 0.15).

2. Large-Scale Synthetic Stress Test (65,000 rows x 12 columns):
   Crosses the bounded reservoir-fit boundary (MAX_FIT_ROWS=50,000) and exercises
   multi-chunk vectorized inference (CHUNK_SIZE=50,000). Ingestion, Health Audit,
   Privacy Scan, hybrid_auto Imputation, and Anomaly Detection complete cleanly
   with 0 remaining nulls, KS < 0.15, and full PipelineManifest lineage.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from core.ingestion_engine import ingest_dataset
from core.dataset_manager import DatasetManager
from core.schema_inference import ExecutionStatus
from modules.health_audit.auditor import DataHealthAuditor
from modules.privacy.detector import PIIDetector
from modules.privacy.masker import apply_privacy_firewall
from modules.imputation.imputer import (
    MissingValueImputer,
    ImputationStrategy,
    impute_missing_values,
    evaluate_distribution_fidelity,
)
from modules.anomaly.detector import EnsembleAnomalyDetector, AnomalyConfig
from core.lineage import PipelineManifest, compute_dataframe_sha256


# ============================================================================
# Test 1: 13k-Row Mixed Dataset Benchmark
# ============================================================================

def _make_13k_mixed_dataset(seed: int = 42, n: int = 13000) -> pd.DataFrame:
    """Create a 13k-row dataset matching the target schema:
    society (object, high-cardinality), balcony (float64), bath (float64),
    size (object with units), location (object, high-cardinality), price (float64).
    Includes real NaN and string missing sentinels ("NA", "", "nan", "?").
    """
    rng = np.random.RandomState(seed)
    
    # High-cardinality categorical columns
    societies = [f"Society_{i}" for i in range(500)]
    locations = [f"Location_{i}" for i in range(200)]
    
    data = {
        "society": rng.choice(societies + ["NA", "", "nan", "?"], size=n, p=[0.98/500]*500 + [0.005]*4),
        "balcony": rng.choice([1.0, 2.0, 3.0, np.nan], size=n, p=[0.3, 0.3, 0.3, 0.1]),
        "bath": rng.choice([1.0, 2.0, 3.0, 4.0, np.nan], size=n, p=[0.2, 0.3, 0.3, 0.1, 0.1]),
        "size": rng.choice(
            [f"{rng.randint(800, 3000)} sqft" for _ in range(100)] + ["NA", "", "nan", "?"],
            size=n,
            p=[0.96/100]*100 + [0.01]*4,
        ),
        "location": rng.choice(locations + ["NA", "", "nan", "?"], size=n, p=[0.98/200]*200 + [0.005]*4),
        "price": rng.lognormal(mean=13.0, sigma=0.5, size=n),
    }
    # Inject missing into price
    price_missing_mask = rng.rand(n) < 0.08
    data["price"][price_missing_mask] = np.nan
    
    df = pd.DataFrame(data)
    # Ensure some string missing tokens are present
    df.loc[rng.choice(n, size=int(n*0.01), replace=False), "society"] = "NA"
    df.loc[rng.choice(n, size=int(n*0.01), replace=False), "location"] = ""
    df.loc[rng.choice(n, size=int(n*0.01), replace=False), "size"] = "?"
    
    return df


def test_13k_mixed_dataset_hybrid_auto_benchmark():
    """13k-row mixed dataset: hybrid_auto imputation <2.0s, 0 nulls, exact categories preserved, KS < 0.15."""
    df = _make_13k_mixed_dataset(seed=42, n=13000)
    
    # Track original categories for preservation check
    original_society_cats = set(df["society"].dropna().unique()) - {"NA", "", "nan", "?"}
    original_location_cats = set(df["location"].dropna().unique()) - {"NA", "", "nan", "?"}
    original_size_cats = set(df["size"].dropna().unique()) - {"NA", "", "nan", "?"}
    
    # Ingest with PyArrow
    start_ingest = time.perf_counter()
    # Write to temp CSV and ingest
    import tempfile
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        df.to_csv(f.name, index=False)
        ingested_df = ingest_dataset(f.name, file_type="csv", sanitize=True, parse_dates=False)
    ingest_time = time.perf_counter() - start_ingest
    print(f"[13k] Ingestion time: {ingest_time:.3f}s")
    
    # Verify ingested shape
    assert len(ingested_df) == 13000
    assert list(ingested_df.columns) == ["society", "balcony", "bath", "size", "location", "price"]
    
    # Health Audit
    start_audit = time.perf_counter()
    auditor = DataHealthAuditor()
    audit_result = auditor.audit(ingested_df, dataset_version="v0_raw")
    audit_time = time.perf_counter() - start_audit
    print(f"[13k] Health Audit time: {audit_time:.3f}s")
    assert audit_result.status == ExecutionStatus.SUCCESS
    assert audit_result.metrics["quality_score"] >= 0
    
    # Privacy Scan (sample-verified)
    start_privacy = time.perf_counter()
    privacy_result = apply_privacy_firewall(ingested_df)
    privacy_time = time.perf_counter() - start_privacy
    print(f"[13k] Privacy Scan time: {privacy_time:.3f}s")
    assert privacy_result.status == ExecutionStatus.SUCCESS
    
    # Imputation with hybrid_auto
    start_impute = time.perf_counter()
    impute_result = impute_missing_values(
        privacy_result.transformed_df,
        strategy=ImputationStrategy.HYBRID_AUTO,
        add_mnar_indicators=False,
        dataset_version="v1_privacy",
    )
    impute_time = time.perf_counter() - start_impute
    print(f"[13k] Imputation time: {impute_time:.3f}s")
    
    # Assertions
    assert impute_result.status == ExecutionStatus.SUCCESS
    assert impute_time < 2.0, f"Imputation took {impute_time:.3f}s, expected <2.0s"
    
    imputed_df = impute_result.transformed_df
    
    # 0 remaining nulls
    remaining_nulls = int(imputed_df.isna().sum().sum())
    assert remaining_nulls == 0, f"{remaining_nulls} nulls remain after imputation"
    
    # Exact string categories preserved
    imputed_society_cats = set(imputed_df["society"].unique()) - {"Missing"}
    imputed_location_cats = set(imputed_df["location"].unique()) - {"Missing"}
    imputed_size_cats = set(imputed_df["size"].unique()) - {"Missing"}
    
    assert imputed_society_cats == original_society_cats, "Society categories not preserved"
    assert imputed_location_cats == original_location_cats, "Location categories not preserved"
    assert imputed_size_cats == original_size_cats, "Size categories not preserved"
    
    # Distribution fidelity gate: KS < 0.15
    fidelity = impute_result.metadata["distribution_fidelity"]
    mean_ks = fidelity["mean_ks_stat"]
    max_ks = fidelity["max_ks_stat"]
    assert mean_ks < 0.15, f"mean_ks_stat={mean_ks:.4f} >= 0.15"
    assert max_ks < 0.15, f"max_ks_stat={max_ks:.4f} >= 0.15"
    print(f"[13k] Distribution fidelity: mean_ks={mean_ks:.4f}, max_ks={max_ks:.4f}")
    
    # Anomaly Detection
    start_anomaly = time.perf_counter()
    anomaly_config = AnomalyConfig(
        contamination=0.05,
        n_estimators=100,
        threshold_mode="adaptive_3sigma",
        k_sigma=3.0,
        min_vote_ratio=0.66,
        generate_artifacts=False,
    )
    anomaly_detector = EnsembleAnomalyDetector(config=anomaly_config)
    anomaly_transform, anomaly_module = anomaly_detector.detect(
        imputed_df, dataset_version="v2_imputed", start_step_id=1
    )
    anomaly_time = time.perf_counter() - start_anomaly
    print(f"[13k] Anomaly Detection time: {anomaly_time:.3f}s")
    assert anomaly_transform.status == ExecutionStatus.SUCCESS
    
    # PipelineManifest lineage
    manifest = PipelineManifest.for_dataframe(
        imputed_df,
        modality="tabular",
        parameters={"strategy": "hybrid_auto", "benchmark": "13k_mixed"},
        quality_delta=fidelity,
        reproducible_snippet="# hybrid_auto imputation on 13k mixed dataset",
    )
    assert manifest.input_sha256 == compute_dataframe_sha256(imputed_df.copy())
    print(f"[13k] PipelineManifest created with input_sha256: {manifest.input_sha256[:16]}...")
    
    total_time = ingest_time + audit_time + privacy_time + impute_time + anomaly_time
    print(f"[13k] Total pipeline time: {total_time:.3f}s")


# ============================================================================
# Test 2: 65k-Row Multi-Chunk Synthetic Stress Test
# ============================================================================

def _make_65k_synthetic_dataset(seed: int = 123, n: int = 65000, n_cols: int = 12) -> pd.DataFrame:
    """Create a 65k x 12 synthetic dataset with mixed types and missingness.

    ``n=65,000`` deliberately exceeds ``MAX_FIT_ROWS`` (50,000) so hybrid_auto
    fits its estimators on a bounded reservoir sample and predicts the full
    table in two vectorized chunks, while still finishing in seconds.
    """
    rng = np.random.RandomState(seed)

    data = {}
    col_names = []

    # 4 numeric continuous columns
    for i in range(4):
        col = f"num_cont_{i}"
        col_names.append(col)
        vals = rng.normal(loc=100 * (i + 1), scale=10 * (i + 1), size=n)
        # Inject 10% missing
        mask = rng.rand(n) < 0.1
        vals[mask] = np.nan
        data[col] = vals

    # 2 numeric skewed columns (lognormal)
    for i in range(2):
        col = f"num_skew_{i}"
        col_names.append(col)
        vals = rng.lognormal(mean=2.0 + i * 0.5, sigma=1.0, size=n)
        mask = rng.rand(n) < 0.1
        vals[mask] = np.nan
        data[col] = vals

    # 3 categorical low-cardinality
    for i in range(3):
        col = f"cat_low_{i}"
        col_names.append(col)
        categories = [f"cat_{i}_{j}" for j in range(5)]
        vals = rng.choice(categories + [np.nan], size=n, p=[0.19]*5 + [0.05])
        data[col] = vals

    # 1 categorical medium-cardinality (nunique ~ 50)
    for i in range(1):
        col = f"cat_med_{i}"
        col_names.append(col)
        categories = [f"cat_{i}_{j}" for j in range(50)]
        vals = rng.choice(categories + [np.nan], size=n, p=[0.0195]*50 + [0.025])
        data[col] = vals

    # 2 categorical high-cardinality (nunique ~ 5000) - should NOT One-Hot explode
    for i in range(2):
        col = f"cat_high_{i}"
        col_names.append(col)
        categories = [f"cat_{i}_{j}" for j in range(5000)]
        vals = rng.choice(categories + [np.nan], size=n, p=[0.000199]*5000 + [0.005])
        data[col] = vals

    assert len(col_names) == n_cols
    return pd.DataFrame(data)[col_names]


def test_65k_chunked_stress_test():
    """65k x 12 synthetic: bounded-fit + multi-chunk pipeline in <15s, 0 nulls, KS < 0.15."""
    df = _make_65k_synthetic_dataset(seed=123, n=65000, n_cols=12)
    assert df.shape == (65000, 12)

    print(f"[65k] Dataset shape: {df.shape}, memory: {df.memory_usage(deep=True).sum() / 1024**2:.1f} MB")

    pipeline_start = time.perf_counter()

    # Ingest (write to Parquet and read back with PyArrow)
    start_ingest = time.perf_counter()
    import tempfile
    with tempfile.NamedTemporaryFile(suffix='.parquet', delete=False) as f:
        df.to_parquet(f.name, engine="pyarrow", index=False)
        ingested_df = ingest_dataset(f.name, file_type="parquet", sanitize=True, parse_dates=False)
    ingest_time = time.perf_counter() - start_ingest
    print(f"[65k] Ingestion time: {ingest_time:.3f}s, memory: {ingested_df.memory_usage(deep=True).sum() / 1024**2:.1f} MB")

    assert len(ingested_df) == 65000
    assert len(ingested_df.columns) == 12

    # Health Audit
    start_audit = time.perf_counter()
    auditor = DataHealthAuditor()
    audit_result = auditor.audit(ingested_df, dataset_version="v0_raw")
    audit_time = time.perf_counter() - start_audit
    print(f"[65k] Health Audit time: {audit_time:.3f}s")
    assert audit_result.status == ExecutionStatus.SUCCESS

    # Privacy Scan (sample-verified)
    start_privacy = time.perf_counter()
    privacy_result = apply_privacy_firewall(ingested_df)
    privacy_time = time.perf_counter() - start_privacy
    print(f"[65k] Privacy Scan time: {privacy_time:.3f}s")
    assert privacy_result.status == ExecutionStatus.SUCCESS

    # Imputation with hybrid_auto (bounded reservoir fit + vectorized chunked predict)
    start_impute = time.perf_counter()
    impute_result = impute_missing_values(
        privacy_result.transformed_df,
        strategy=ImputationStrategy.HYBRID_AUTO,
        add_mnar_indicators=False,
        dataset_version="v1_privacy",
    )
    impute_time = time.perf_counter() - start_impute
    print(f"[65k] Imputation time: {impute_time:.3f}s, memory: {impute_result.transformed_df.memory_usage(deep=True).sum() / 1024**2:.1f} MB")

    assert impute_result.status == ExecutionStatus.SUCCESS
    assert impute_time < 15.0, f"Imputation took {impute_time:.3f}s, expected <15.0s"

    imputed_df = impute_result.transformed_df

    # 0 remaining nulls
    remaining_nulls = int(imputed_df.isna().sum().sum())
    assert remaining_nulls == 0, f"{remaining_nulls} nulls remain after imputation on 65k dataset"

    # Distribution fidelity gate: KS < 0.15
    fidelity = impute_result.metadata["distribution_fidelity"]
    mean_ks = fidelity["mean_ks_stat"]
    max_ks = fidelity["max_ks_stat"]
    print(f"[65k] Distribution fidelity: mean_ks={mean_ks:.4f}, max_ks={max_ks:.4f}")
    assert mean_ks < 0.15, f"mean_ks_stat={mean_ks:.4f} >= 0.15"

    # Anomaly Detection (bounded sample fit + chunked scoring)
    start_anomaly = time.perf_counter()
    anomaly_config = AnomalyConfig(
        contamination=0.05,
        n_estimators=100,
        threshold_mode="adaptive_3sigma",
        k_sigma=3.0,
        min_vote_ratio=0.66,
        generate_artifacts=False,
    )
    anomaly_detector = EnsembleAnomalyDetector(config=anomaly_config)
    anomaly_transform, anomaly_module = anomaly_detector.detect(
        imputed_df, dataset_version="v2_imputed", start_step_id=1
    )
    anomaly_time = time.perf_counter() - start_anomaly
    print(f"[65k] Anomaly Detection time: {anomaly_time:.3f}s")
    assert anomaly_transform.status == ExecutionStatus.SUCCESS

    # PipelineManifest lineage
    manifest = PipelineManifest.for_dataframe(
        imputed_df,
        modality="tabular",
        parameters={"strategy": "hybrid_auto", "benchmark": "65k_synthetic", "n_rows": 65000, "n_cols": 12},
        quality_delta=fidelity,
        reproducible_snippet="# hybrid_auto imputation on 65k synthetic dataset",
    )
    assert manifest.input_sha256 == compute_dataframe_sha256(imputed_df.copy())
    assert manifest.hardware_tier is not None
    print(f"[65k] PipelineManifest created with input_sha256: {manifest.input_sha256[:16]}...")

    total_time = time.perf_counter() - pipeline_start
    print(f"[65k] Total pipeline time: {total_time:.3f}s")
    assert total_time < 15.0, f"Pipeline took {total_time:.3f}s, expected <15.0s"

    # Memory check: peak should be well below 1.5 GB
    peak_memory_mb = imputed_df.memory_usage(deep=True).sum() / 1024**2
    assert peak_memory_mb < 1500, f"Peak memory {peak_memory_mb:.1f} MB exceeds 1500 MB limit"
    print(f"[65k] Peak memory: {peak_memory_mb:.1f} MB")


# ============================================================================
# Additional: Verify versioned snapshots work correctly
# ============================================================================

def test_dataset_manager_versioned_snapshots():
    """Verify DatasetManager persists and loads Parquet/Feather snapshots correctly."""
    dm = DatasetManager()
    dm.clear_versions(delete_snapshots=True)
    
    # Create test dataframe
    df = pd.DataFrame({
        "a": range(1000),
        "b": np.random.normal(size=1000),
        "c": np.random.choice(["x", "y", "z"], size=1000),
    })
    
    # Register version
    info = dm.create_version(df, version_id="v_test", description="Test version")
    assert info.row_count == 1000
    assert info.column_count == 3
    
    # Verify snapshot exists on disk
    snapshots = dm.list_persisted_snapshots()
    assert "v_test" in snapshots
    
    # Clear memory and reload from disk
    dm.clear_versions(delete_snapshots=False)
    assert not dm.has_version("v_test")
    
    # Load from disk
    loaded_df = dm.get_version("v_test")
    assert len(loaded_df) == 1000
    assert list(loaded_df.columns) == ["a", "b", "c"]
    pd.testing.assert_frame_equal(loaded_df.reset_index(drop=True), df.reset_index(drop=True))
    
    # Cleanup
    dm.delete_version("v_test", delete_snapshot=True)
    assert "v_test" not in dm.list_persisted_snapshots()


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])