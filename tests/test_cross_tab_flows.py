"""End-to-end cross-tab state continuity tests for all four modalities.

These tests guard the contracts that broke when tabs kept private copies of
their data:

* Tabular imputation must normalize string missing tokens, commit ``v2_imputed``
  to the canonical ``dataset_versions`` ledger, and survive downstream anomaly
  detection, export resolution, and modality switches.
* Image, voice, and video processing outputs live in canonical session keys
  that their Export sub-tabs read; switching modalities must not wipe them.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import streamlit as st

from core.modality_lifecycle import switch_active_modality
from modules.image.pipeline_image import ImagePipelineBuffer, bind_image_buffer
from modules.imputation.imputer import (
    MissingValueImputer,
    normalize_missing_tokens,
)
from ui.tabs.tab_export import _resolve_active_dataframe
from ui.tabs.tab_impute import _commit_imputed_dataset


def _token_missing_frame() -> pd.DataFrame:
    """30-row frame mixing real NaNs with common string missing sentinels."""
    ages = [20 + 2 * index for index in range(30)]
    ages[3] = np.nan
    ages[17] = np.nan
    income = [30_000 + 2_500 * index for index in range(30)]
    income[8] = np.nan
    cities = [
        "NY", "NA", "LA", "", "SF", "NY", "LA", "SF", "CHI", "?",
        "NY", "LA", "SF", "CHI", "None", "NY", "LA", "SF", "CHI", "NY",
        "LA", "SF", "CHI", "NY", "LA", "null", "SF", "CHI", "NY", "LA",
    ]
    return pd.DataFrame({"age": ages, "income": income, "city": cities})


def _tabular_state(frame: pd.DataFrame) -> dict:
    return {
        "active_modality": "tabular",
        "dataset_versions": {
            "v0_raw": frame.copy(deep=True),
            "v1_privacy": frame.copy(deep=True),
        },
        "active_version": "v1_privacy",
        "module_results": {},
        "transform_results": {},
        "action_ledger": [],
        "audit_logs": [],
    }


def test_missing_token_normalization_is_non_mutating_and_complete():
    frame = _token_missing_frame()
    original = frame.copy(deep=True)

    normalized = normalize_missing_tokens(frame)

    assert int(normalized.isna().sum().sum()) == 8  # 3 numeric + 5 string cells
    assert frame.equals(original), "normalize_missing_tokens mutated its input"
    observed_city = normalized["city"].dropna().astype(str).str.lower()
    assert not observed_city.isin({"na", "", "none", "null", "?", "nan"}).any()


@pytest.mark.parametrize("strategy", ["hybrid_auto", "auto_cv"])
def test_tabular_imputation_commits_and_flows_through_downstream_tabs(
    strategy, monkeypatch
):
    frame = _token_missing_frame()
    state = _tabular_state(frame)

    result = MissingValueImputer().impute(
        frame,
        strategy=strategy,
        add_mnar_indicators=False,
        dataset_version="v1_privacy",
    )
    assert result.status.value == "success"
    assert int(result.transformed_df.isna().sum().sum()) == 0

    committed = _commit_imputed_dataset(result, "v1_privacy", strategy, state)

    # Canonical in-memory ledger used by Anomaly, Audit, Export, and Sidebar.
    assert state["active_version"] == "v2_imputed"
    assert state["dataset_versions"]["v2_imputed"].isna().sum().sum() == 0
    assert committed.metrics["n_missing_imputed"] >= 5
    assert state["module_results"]["imputation"] is committed
    assert state["transform_results"]["imputation"] is result

    # Anomaly reads v2_imputed and commits v3_anomaly without losing the data.
    from modules.anomaly.detector import detect_anomalies

    anomaly_tr, anomaly_mr = detect_anomalies(
        state["dataset_versions"]["v2_imputed"],
        contamination=0.1,
        algorithms=["isolation_forest"],
        vote_threshold=1,
        threshold_mode="fixed_quantile",
        generate_artifacts=False,
    )
    assert anomaly_tr.status.value in {"success", "partial"}
    assert anomaly_tr.transformed_df is not None
    state["dataset_versions"]["v3_anomaly"] = anomaly_tr.transformed_df.copy(deep=True)
    state["module_results"]["anomaly"] = anomaly_mr
    state["active_version"] = "v3_anomaly"

    # Export resolves the active canonical version, not a stale tab-local copy.
    monkeypatch.setattr(st, "session_state", state)
    export_version, export_frame = _resolve_active_dataframe(None)
    assert export_version == "v3_anomaly"
    assert isinstance(export_frame, pd.DataFrame) and not export_frame.empty
    assert "anomaly_flag" in export_frame.columns

    # Modality movement must not purge the active canonical dataset/artifacts.
    switch_active_modality("image", state)
    switch_active_modality("tabular", state)

    preserved = state["dataset_versions"]
    assert set(preserved) == {"v0_raw", "v1_privacy", "v2_imputed", "v3_anomaly"}
    assert preserved["v2_imputed"].isna().sum().sum() == 0
    assert "anomaly_flag" in preserved["v3_anomaly"].columns


def test_image_processed_artifact_survives_modality_switch():
    raw = np.zeros((8, 12, 3), dtype=np.uint8)
    restored = np.full((8, 12, 3), (10, 20, 30), dtype=np.uint8)
    buffer = ImagePipelineBuffer(raw).with_restoration(
        restored, {"status": "success", "runtime": "test"}
    )

    state = {
        "active_modality": "image",
        "dataset_versions": {},
        "module_results": {},
        "transform_results": {},
        "image_selected_name": "sample.png",
        "image_buffers": {},
        "image_recipes": {},
    }
    bind_image_buffer(state, buffer)

    # The canonical artifact read by Sharpness, Color, and Export.
    np.testing.assert_array_equal(state["processed_image_bgr"], restored)
    assert state["image_buffer"] is buffer

    switch_active_modality("tabular", state)
    switch_active_modality("image", state)

    assert state["image_buffer"] is buffer
    np.testing.assert_array_equal(
        state["image_buffer"].get_final_output(), restored
    )
    np.testing.assert_array_equal(state["processed_image_bgr"], restored)


def test_voice_enhanced_result_survives_modality_switch():
    enhanced = np.linspace(-0.25, 0.25, 480, dtype=np.float32)
    voice_result = SimpleNamespace(
        transformed_audio=enhanced,
        sample_rate=48_000,
        module_result=SimpleNamespace(
            metrics={"mastering": {"output_lufs": -16.0}, "enhanced": {"snr_db": 12.0}}
        ),
    )
    state = {
        "active_modality": "voice",
        "dataset_versions": {},
        "module_results": {},
        "transform_results": {},
        "voice_transform_result": voice_result,
        "voice_source_fingerprint": "abc123",
    }

    switch_active_modality("tabular", state)
    switch_active_modality("voice", state)

    # tab_telemetry and tab_voice_export read this canonical result.
    assert state["voice_transform_result"] is voice_result
    np.testing.assert_array_equal(
        state["voice_transform_result"].transformed_audio, enhanced
    )


def test_video_processed_output_survives_modality_switch():
    signature = (1, 2, 3, 4)
    video_result = SimpleNamespace(
        module_result=SimpleNamespace(metrics={"coverage_summary": "test"}),
        metadata={"video_artifact_signatures": {"processed.mp4": signature}},
    )
    state = {
        "active_modality": "video",
        "dataset_versions": {},
        "module_results": {},
        "transform_results": {},
        "video_transform_result": video_result,
        "video_output_path": "storage/out/processed.mp4",
        "video_zip_path": "storage/out/processed_frames.zip",
        "video_artifact_signatures": {"processed.mp4": signature},
        "video_custom_preview_frame": np.zeros((4, 4, 3), dtype=np.uint8),
    }

    switch_active_modality("image", state)
    switch_active_modality("video", state)

    # tab_video_quality reads video_transform_result; tab_video_export reads
    # the published paths and signatures.
    assert state["video_transform_result"] is video_result
    assert state["video_output_path"].endswith(".mp4")
    assert state["video_zip_path"].endswith(".zip")
    assert state["video_artifact_signatures"]["processed.mp4"] == signature
    # Only the disposable preview buffer is released.
    assert "video_custom_preview_frame" not in state
