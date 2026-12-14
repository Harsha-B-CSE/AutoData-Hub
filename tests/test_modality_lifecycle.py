"""Unit tests for cross-modality memory lifecycle and tabular/image optimizers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.ingestion_engine import optimize_dataframe_memory
from core.modality_lifecycle import (
    VALID_MODALITIES,
    release_cuda_workspace,
    switch_active_modality,
)
from ui.tabs_image.common import make_ui_proxy_image


def test_switch_active_modality_purges_heavy_buffers_and_keeps_metadata():
    state = {
        "active_modality": "tabular",
        "imputed_df": pd.DataFrame({"a": [1]}),
        "anomaly_df": pd.DataFrame({"a": [1]}),
        "cleaned_df": pd.DataFrame({"a": [1]}),
        "image_restored_bgr": np.zeros((4, 4, 3), dtype=np.uint8),
        "image_original_bgr": np.zeros((4, 4, 3), dtype=np.uint8),
        "image_batch_buffers": [np.zeros((4, 4, 3), dtype=np.uint8)],
        "voice_enhanced_audio": np.zeros(16, dtype=np.float32),
        "voice_raw_audio": np.zeros(16, dtype=np.float32),
        "video_custom_preview_frame": np.zeros((4, 4, 3), dtype=np.uint8),
        # Lightweight state that must survive the switch.
        "dataset_versions": {"v0_raw": pd.DataFrame({"a": [1]})},
        "current_filename": "records.csv",
        "cfg_contamination": 0.05,
        "voice_export_path": "storage/out/enhanced.wav",
        "video_output_path": "storage/out/clip.mp4",
    }

    result = switch_active_modality("image", state)

    assert result["previous_modality"] == "tabular"
    assert result["active_modality"] == "image"
    assert state["active_modality"] == "image"
    for heavy_key in (
        "voice_enhanced_audio",
        "voice_raw_audio",
        "video_custom_preview_frame",
    ):
        assert heavy_key not in state
    # Canonical tabular DataFrames must survive a modality switch.
    for canonical_key in ("imputed_df", "anomaly_df", "cleaned_df"):
        assert canonical_key in state
    # The newly active modality's buffers are kept.
    assert "image_restored_bgr" in state
    # Lightweight paths, datasets, and config survive.
    assert "v0_raw" in state["dataset_versions"]
    assert state["current_filename"] == "records.csv"
    assert state["cfg_contamination"] == 0.05
    assert state["voice_export_path"].endswith(".wav")
    assert state["video_output_path"].endswith(".mp4")


@pytest.mark.parametrize(
    ("previous", "new", "purged", "kept"),
    [
        (
            "image",
            "tabular",
            {"image_restored_bgr", "image_original_bgr", "image_batch_buffers"},
            "imputed_df",
        ),
        (
            "voice",
            "video",
            {"voice_enhanced_audio", "voice_raw_audio"},
            "video_custom_preview_frame",
        ),
        (
            "video",
            "voice",
            {"video_custom_preview_frame"},
            "voice_enhanced_audio",
        ),
    ],
)
def test_switch_purges_only_inactive_modalities(previous, new, purged, kept):
    state = {
        "active_modality": previous,
        "imputed_df": object(),
        "image_restored_bgr": object(),
        "image_original_bgr": object(),
        "image_batch_buffers": object(),
        "voice_enhanced_audio": object(),
        "voice_raw_audio": object(),
        "video_custom_preview_frame": object(),
        "current_filename": "keep-me.bin",
    }

    switch_active_modality(new, state)

    for key in purged:
        assert key not in state
    assert kept in state
    assert state["current_filename"] == "keep-me.bin"
    assert state["active_modality"] == new


def test_no_transition_is_a_no_op():
    state = {"active_modality": "tabular", "imputed_df": object()}
    result = switch_active_modality("tabular", state)
    assert result["released_keys"] == []
    assert "imputed_df" in state


def test_invalid_modality_rejected():
    with pytest.raises(ValueError):
        switch_active_modality("audio", {"active_modality": "tabular"})
    assert set(VALID_MODALITIES) == {"tabular", "image", "voice", "video"}


def test_release_cuda_workspace_is_safe():
    release_cuda_workspace()  # Must not raise when torch/CUDA is unavailable.


def test_optimize_dataframe_memory_downcasts_floats_and_categories():
    floats = np.linspace(0.25, 9.75, 10, dtype=np.float64)
    source = pd.DataFrame(
        {
            "float_col": floats,
            "low_card": list("ababababac"),
            "high_card": [f"value-{i}" for i in range(10)],
            "with_inf": np.array([1.0, np.inf, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]),
        }
    )

    optimized = optimize_dataframe_memory(source)

    assert optimized["float_col"].dtype == np.float32
    assert isinstance(optimized["low_card"].dtype, pd.CategoricalDtype)
    assert optimized["high_card"].dtype == object
    assert optimized["with_inf"].dtype == np.float64
    np.testing.assert_allclose(
        optimized["float_col"].to_numpy(dtype=np.float64),
        source["float_col"].to_numpy(),
    )
    assert list(optimized["low_card"]) == list(source["low_card"])
    # Non-mutating contract.
    assert source["float_col"].dtype == np.float64
    assert source["low_card"].dtype == object


def test_make_ui_proxy_image_preserves_aspect_and_caps_edge():
    source = np.zeros((2000, 1000, 3), dtype=np.uint8)
    proxy = make_ui_proxy_image(source, max_edge=1024)

    assert max(proxy.shape[:2]) <= 1024
    assert max(proxy.shape[:2]) == 1024
    source_ratio = source.shape[1] / source.shape[0]
    proxy_ratio = proxy.shape[1] / proxy.shape[0]
    assert abs(source_ratio - proxy_ratio) < 0.01

    grayscale = np.zeros((10, 2048), dtype=np.uint8)
    gray_proxy = make_ui_proxy_image(grayscale, max_edge=512)
    assert gray_proxy.ndim == 2
    assert max(gray_proxy.shape) <= 512

    small = np.zeros((100, 50, 3), dtype=np.uint8)
    assert make_ui_proxy_image(small).shape == small.shape
