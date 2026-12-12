"""Transparent mastering-chain regression tests for the MossFormer2 voice architecture."""

from __future__ import annotations

import numpy as np
import pytest

from modules.voice.booster import (
    calculate_true_peak_dbfs,
    estimate_integrated_lufs,
)
from modules.voice.studio_tuner import apply_studio_mastering_chain


def _tone(
    frequency: float,
    sample_rate: int,
    seconds: float,
    amplitude: float,
) -> np.ndarray:
    indices = np.arange(int(sample_rate * seconds), dtype=np.float64)
    signal = amplitude * np.sin(2.0 * np.pi * frequency * indices / sample_rate)
    return signal.astype(np.float32)


def _frequency_amplitude(
    audio: np.ndarray, sample_rate: int, frequency: float
) -> float:
    signal = np.asarray(audio, dtype=np.float64).reshape(-1)
    window = np.hanning(signal.size)
    spectrum = np.fft.rfft(signal * window)
    frequencies = np.fft.rfftfreq(signal.size, 1.0 / sample_rate)
    index = int(np.argmin(np.abs(frequencies - frequency)))
    return float(2.0 * np.abs(spectrum[index]) / max(np.sum(window), 1e-12))


def _rms(audio: np.ndarray) -> float:
    samples = np.asarray(audio, dtype=np.float64)
    return float(np.sqrt(np.mean(np.square(samples))))


def test_chain_reports_the_fixed_mastering_targets():
    source = _tone(440.0, 48_000, 0.5, 0.2)

    mastered, metadata = apply_studio_mastering_chain(source, 48_000)

    assert mastered.shape == source.shape
    assert metadata["status"] == "SUCCESS"
    assert metadata["stages"] == [
        "highpass_filter",
        "loudness_normalization",
        "true_peak_limiter",
    ]
    assert metadata["highpass_hz"] == 80.0
    assert metadata["target_lufs"] == -16.0
    assert metadata["target_peak_dbfs"] == -1.0
    assert metadata["channel_count"] == 1
    assert np.isfinite(metadata["applied_gain_db"])
    assert np.isfinite(metadata["output_levels"]["true_peak_dbfs"])


def test_highpass_removes_rumble_without_erasing_voice_band():
    sample_rate = 48_000
    source = _tone(30.0, sample_rate, 1.0, 0.3) + _tone(
        1_000.0, sample_rate, 1.0, 0.2
    )
    source_rumble = _frequency_amplitude(source, sample_rate, 30.0)
    source_voice = _frequency_amplitude(source, sample_rate, 1_000.0)

    mastered, _ = apply_studio_mastering_chain(source, sample_rate)

    rumble_ratio = (
        _frequency_amplitude(mastered, sample_rate, 30.0) / source_rumble
    )
    voice_ratio = (
        _frequency_amplitude(mastered, sample_rate, 1_000.0) / source_voice
    )
    assert rumble_ratio < 0.25
    assert voice_ratio > 0.5


def test_loudness_normalization_approaches_minus_16_lufs():
    source = _tone(1_000.0, 48_000, 2.0, 0.05)

    mastered, metadata = apply_studio_mastering_chain(source, 48_000)

    measured = estimate_integrated_lufs(mastered, 48_000)
    assert abs(measured - (-16.0)) < 1.0
    assert not metadata["peak_limited"]


def test_chain_preserves_shape_dtype_and_limits_true_peak():
    rng = np.random.default_rng(11)
    source = rng.normal(0.0, 0.25, 48_000).astype(np.float32)

    mastered, metadata = apply_studio_mastering_chain(source, 48_000)

    assert mastered.shape == source.shape
    assert mastered.dtype == np.float32
    assert np.all(np.isfinite(mastered))
    assert calculate_true_peak_dbfs(mastered, 48_000) <= -0.9
    assert metadata["peak_limited"] in (True, False)


def test_hot_peak_is_attenuated_below_the_minus_one_dbtp_ceiling():
    source = _tone(997.0, 48_000, 0.5, 0.02)
    source[source.size // 2] = 1.0

    mastered, metadata = apply_studio_mastering_chain(source, 48_000)

    assert mastered.shape == source.shape
    assert metadata["peak_limited"] is True
    assert metadata["applied_gain_db"] < 0.0
    assert calculate_true_peak_dbfs(mastered, 48_000) <= -0.9


def test_stereo_and_channel_first_layouts_share_one_linked_gain():
    sample_rate = 48_000
    mono = _tone(440.0, sample_rate, 0.5, 0.2)
    stereo = np.column_stack((mono, 0.5 * mono))

    mastered, metadata = apply_studio_mastering_chain(stereo, sample_rate)

    assert mastered.shape == stereo.shape
    assert metadata["channel_count"] == 2
    assert np.allclose(mastered[:, 0], 2.0 * mastered[:, 1], atol=1e-5)

    channel_first = stereo.T
    mastered_first, metadata_first = apply_studio_mastering_chain(
        channel_first, sample_rate, channel_axis=0
    )
    assert mastered_first.shape == channel_first.shape
    assert metadata_first["channel_count"] == 2
    assert np.allclose(mastered_first[0], 2.0 * mastered_first[1], atol=1e-5)


def test_silent_and_non_finite_inputs_remain_finite():
    silence = np.zeros(4_800, dtype=np.float32)
    mastered_silence, metadata = apply_studio_mastering_chain(silence, 48_000)
    assert not np.any(mastered_silence)
    assert metadata["applied_gain_db"] == 0.0

    source = _tone(440.0, 48_000, 0.25, 0.2)
    source[10] = np.nan
    source[20] = np.inf
    mastered, _ = apply_studio_mastering_chain(source, 48_000)
    assert np.all(np.isfinite(mastered))


def test_sample_rates_at_or_below_twice_the_highpass_are_rejected():
    source = _tone(400.0, 400, 0.1, 0.1)

    with pytest.raises(ValueError, match="80 Hz high-pass"):
        apply_studio_mastering_chain(source, 160)
