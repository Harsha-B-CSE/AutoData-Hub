"""Phase 3 broadcast mastering, LUFS metering and voice lineage tests."""

from __future__ import annotations

import json
import time

import numpy as np
import pytest

from modules.voice import pipeline_voice
from modules.voice.audio_metrics import measure_integrated_lufs
from modules.voice.booster import calculate_true_peak_dbfs, estimate_integrated_lufs
from modules.voice.enhancer_sota import MODEL_NAME
from modules.voice.pipeline_voice import build_voice_lineage_manifest, enhance_voice
from modules.voice.studio_tuner import apply_broadcast_mastering


def _tone(sample_rate=48_000, seconds=1.0, amplitude=0.2, frequency=1_000.0):
    indices = np.arange(int(sample_rate * seconds), dtype=np.float64)
    return (amplitude * np.sin(2.0 * np.pi * frequency * indices / sample_rate)).astype(np.float32)


def _rms(audio):
    return float(np.sqrt(np.mean(np.square(np.asarray(audio, dtype=np.float64)))))


def _high_crest_signal(sample_rate=48_000):
    signal = _tone(sample_rate, 2.0, 0.05, 1_000.0)
    signal[sample_rate] = 1.0
    signal[2 * sample_rate - 7_000 :: 7_000] = 0.95
    return signal


def _hiss_and_burst(sample_rate=48_000):
    rng = np.random.default_rng(0)
    signal = rng.normal(0.0, 0.005, sample_rate * 2).astype(np.float32)
    burst = _tone(sample_rate, 0.5, 0.3, 300.0)
    signal[sample_rate // 2 : sample_rate // 2 + burst.size] += burst
    return signal


def test_measure_integrated_lufs_matches_gated_reference_and_silence():
    quiet = _tone(seconds=2.0, amplitude=0.05)
    loud = _tone(seconds=2.0, amplitude=0.2)

    started = time.perf_counter()
    quiet_lufs = measure_integrated_lufs(quiet, 48_000)
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    assert quiet_lufs == pytest.approx(estimate_integrated_lufs(quiet, 48_000), abs=0.05)
    assert measure_integrated_lufs(loud, 48_000) - quiet_lufs == pytest.approx(
        20.0 * np.log10(0.2 / 0.05), abs=0.2
    )
    assert elapsed_ms < 250.0
    assert measure_integrated_lufs(np.zeros(48_000, dtype=np.float32), 48_000) <= -70.0
    assert np.isfinite(measure_integrated_lufs(_tone(seconds=0.1), 48_000))


@pytest.mark.parametrize(
    "signal",
    [
        _tone(seconds=2.0, amplitude=0.05),
        _high_crest_signal(),
        (_tone(seconds=1.0, amplitude=0.8)),
    ],
)
def test_broadcast_mastering_converges_to_minus_16_lufs_under_true_peak(signal):
    mastered, metrics = apply_broadcast_mastering(signal, 48_000)

    assert mastered.dtype == np.float32
    assert mastered.shape == signal.shape
    assert np.all(np.isfinite(mastered))
    assert abs(measure_integrated_lufs(mastered, 48_000) - (-16.0)) <= 0.5
    assert abs(metrics["output_lufs"] - (-16.0)) <= 0.5
    assert metrics["lufs_after"] == metrics["output_lufs"]
    assert metrics["output_true_peak_dbtp"] <= -1.0
    assert calculate_true_peak_dbfs(mastered, 48_000, oversample_factor=16) <= -1.0
    assert metrics["input_lufs"] == pytest.approx(measure_integrated_lufs(signal, 48_000), abs=0.05)
    for key in ("input_lufs", "output_lufs", "output_true_peak_dbtp", "vad_speech_ratio", "snr_gain_db"):
        assert key in metrics
        assert np.isfinite(metrics[key])


def test_broadcast_mastering_bounds_noisy_high_crest_transients():
    rng = np.random.default_rng(3)
    signal = rng.normal(0.0, 0.08, 48_000).astype(np.float32)
    signal[::9_000] = 1.2

    mastered, metrics = apply_broadcast_mastering(signal, 48_000)

    assert abs(measure_integrated_lufs(mastered, 48_000) - (-16.0)) <= 0.5
    assert calculate_true_peak_dbfs(mastered, 48_000, oversample_factor=16) <= -1.0
    assert metrics["peak_limited"] is True


def test_vad_gate_attenuates_hiss_and_preserves_burst_onset():
    sample_rate = 48_000
    signal = _hiss_and_burst(sample_rate)
    burst_start = sample_rate // 2

    mastered, metrics = apply_broadcast_mastering(signal, sample_rate)
    unguarded, _ = apply_broadcast_mastering(signal, sample_rate, enable_vad_gate=False)

    hiss_relative = (_rms(mastered[: sample_rate // 4]) / _rms(signal[: sample_rate // 4])) / (
        _rms(mastered[burst_start + 1_000 : burst_start + 5_000])
        / _rms(signal[burst_start + 1_000 : burst_start + 5_000])
    )
    unguarded_relative = (
        _rms(unguarded[: sample_rate // 4]) / _rms(signal[: sample_rate // 4])
    ) / (
        _rms(unguarded[burst_start + 1_000 : burst_start + 5_000])
        / _rms(signal[burst_start + 1_000 : burst_start + 5_000])
    )
    assert hiss_relative < 0.35
    assert unguarded_relative > 0.7

    onset_rms = _rms(mastered[burst_start : burst_start + int(0.005 * sample_rate)])
    mid_rms = _rms(mastered[burst_start + 1_000 : burst_start + 5_000])
    assert onset_rms / mid_rms > 0.7
    assert 0.1 < metrics["vad_speech_ratio"] < 0.6
    assert metrics["snr_gain_db"] > 3.0


def test_vad_speech_ratio_is_high_for_continuous_tone():
    _, metrics = apply_broadcast_mastering(_tone(seconds=1.0), 48_000)
    assert metrics["vad_speech_ratio"] > 0.9


def _fake_inference(monkeypatch):
    def enhance(audio_48k):
        return np.ascontiguousarray(audio_48k, dtype=np.float32), {
            "model": MODEL_NAME,
            "device": "cpu",
            "backend": "test",
        }

    monkeypatch.setattr(pipeline_voice.enhancer_sota, "enhance_waveform", enhance)


def test_voice_pipeline_and_lineage_manifest_round_trip(monkeypatch):
    _fake_inference(monkeypatch)
    signal = _hiss_and_burst()[: 48_000]

    result = enhance_voice(signal, 48_000)

    metrics = result.module_result.metrics
    assert len(metrics["input_sha256"]) == 64
    assert metrics["lufs_before"] == pytest.approx(metrics["mastering"]["input_lufs"])
    assert abs(metrics["lufs_after"] - (-16.0)) <= 0.5
    assert metrics["true_peak_dbtp"] <= -1.0
    assert 0.0 <= metrics["vad_speech_ratio"] <= 1.0

    manifest = build_voice_lineage_manifest(result)
    payload = json.loads(manifest.to_json())
    assert payload["modality"] == "voice"
    assert payload["input_sha256"] == metrics["input_sha256"]
    assert payload["parameters"]["model"] == "MossFormer2_SE_48K"
    assert payload["parameters"]["target_lufs"] == -16.0
    assert payload["parameters"]["true_peak_dbtp"] == -1.0
    assert payload["parameters"]["enable_vad_gate"] is True
    assert payload["quality_delta"]["lufs_before"] == pytest.approx(metrics["lufs_before"])
    assert payload["quality_delta"]["lufs_after"] == pytest.approx(metrics["lufs_after"])
    assert isinstance(payload["quality_delta"]["snr_delta_db"], float)
    assert type(manifest).from_dict(payload).to_dict() == payload


def test_ui_voice_lineage_helper_and_download(monkeypatch):
    import streamlit as st

    from ui.tabs_voice.tab_telemetry import _mastering_telemetry
    from ui.tabs_voice.tab_voice_export import _render_voice_lineage_download, _voice_lineage_manifest

    _fake_inference(monkeypatch)
    result = enhance_voice(_hiss_and_burst()[: 48_000], 48_000)
    manifest = _voice_lineage_manifest(result, "clip.wav")
    assert manifest.modality == "voice"
    assert manifest.parameters["model"] == "MossFormer2_SE_48K"
    assert manifest.quality_delta["lufs_after"] is not None

    telemetry = _mastering_telemetry(result.module_result.metrics)
    assert telemetry["speech_activity_ratio_pct"] == pytest.approx(
        telemetry["vad_speech_ratio"] * 100.0
    )

    captured = {}

    def fake_download_button(label, data=None, **kwargs):
        captured["label"] = label
        captured["data"] = data
        captured["kwargs"] = kwargs

    monkeypatch.setattr(st, "download_button", fake_download_button)
    monkeypatch.setattr(st, "caption", lambda *args, **kwargs: None)
    _render_voice_lineage_download(result, "clip.wav")
    assert captured["label"] == "Download Voice Lineage (.json)"
    payload = json.loads(captured["data"].decode("utf-8"))
    assert payload["modality"] == "voice"
    assert payload["input_sha256"] == result.module_result.metrics["input_sha256"]
