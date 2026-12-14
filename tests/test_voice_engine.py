"""MossFormer2_SE_48K voice engine, mastering, and streaming regression tests."""

from __future__ import annotations

import io
import wave
from types import SimpleNamespace

import numpy as np
import pytest

from core.schema_inference import ExecutionStatus
from modules.voice import pipeline_voice
from modules.voice.audio_loader import (
    _decode_pyav,
    encode_flac_bytes,
    encode_mp3_bytes,
    encode_ogg_bytes,
    encode_wav_bytes,
    float32_to_pcm_bytes,
    load_audio,
    pcm_bytes_to_float32,
    resample_frames,
)
from modules.voice.audio_metrics import (
    compute_sisdr,
    compute_snr_db,
    evaluate_audio_telemetry,
)
from modules.voice.booster import (
    analyze_audio_levels,
    apply_true_peak_limiter,
    calculate_true_peak_dbfs,
    estimate_integrated_lufs,
)
from modules.voice.enhancer_sota import (
    MODEL_NAME,
    SAMPLE_RATE,
    VoiceEnhancementError,
    resolve_execution_device,
)
from modules.voice.pipeline_voice import enhance_voice
from modules.voice.tuner import analyze_audio_spectrum


def _tone(
    sample_rate: int = 16_000,
    seconds: float = 0.1,
    amplitude: float = 0.2,
    frequency: float = 440.0,
) -> np.ndarray:
    samples = np.arange(int(sample_rate * seconds), dtype=np.float32)
    return (
        amplitude * np.sin(2.0 * np.pi * frequency * samples / sample_rate)
    ).astype(np.float32)


def _fake_inference(monkeypatch):
    def enhance(audio_48k: np.ndarray):
        return np.ascontiguousarray(audio_48k, dtype=np.float32), {
            "model": MODEL_NAME,
            "device": "cpu",
            "backend": "test",
        }

    monkeypatch.setattr(
        pipeline_voice.enhancer_sota, "enhance_waveform", enhance
    )


def test_cpu_device_resolution_reports_cpu(monkeypatch):
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False)
    )
    monkeypatch.setitem(__import__("sys").modules, "torch", fake_torch)

    context = resolve_execution_device()

    assert context == {
        "device": "cpu",
        "device_name": "CPU",
        "vram_total_bytes": 0,
    }


def test_cuda_device_resolution_reports_gpu_memory(monkeypatch):
    properties = SimpleNamespace(name="Test GPU", total_memory=8 * 1024**3)
    fake_cuda = SimpleNamespace(
        is_available=lambda: True,
        current_device=lambda: 0,
        get_device_properties=lambda _index: properties,
    )
    monkeypatch.setitem(
        __import__("sys").modules,
        "torch",
        SimpleNamespace(cuda=fake_cuda),
    )

    context = resolve_execution_device()

    assert context["device"] == "cuda"
    assert context["device_name"] == "Test GPU"
    assert context["vram_total_bytes"] == 8 * 1024**3


def test_voice_engine_constants_match_the_mossformer2_architecture():
    assert MODEL_NAME == "MossFormer2_SE_48K"
    assert SAMPLE_RATE == 48_000


def test_enhance_voice_raises_when_mossformer2_checkpoints_are_missing(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("AUTODATA_VOICE_MODEL_DIR", str(tmp_path))
    monkeypatch.delenv("AUTODATA_VOICE_MODELS_DIR", raising=False)

    with pytest.raises(VoiceEnhancementError) as excinfo:
        enhance_voice(_tone(48_000, 0.05), 48_000)

    message = str(excinfo.value)
    assert MODEL_NAME in message
    assert "spectral" not in message.lower()


def test_enhance_voice_mastering_preserves_rate_and_shape(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTODATA_VOICE_MODEL_DIR", str(tmp_path))
    _fake_inference(monkeypatch)
    source = _tone(48_000, 0.5, 0.2, 440.0)

    result = enhance_voice(source, 48_000)

    assert result.status == ExecutionStatus.SUCCESS
    assert result.sample_rate == 48_000
    assert result.transformed_audio is not None
    assert result.transformed_audio.shape == source.shape
    assert result.transformed_audio.dtype == np.float32
    assert np.all(np.isfinite(result.transformed_audio))
    assert calculate_true_peak_dbfs(result.transformed_audio, 48_000) <= -0.9
    mastering = result.module_result.metrics["mastering"]
    assert mastering["highpass_hz"] == 75.0
    assert mastering["target_lufs"] == -16.0
    assert mastering["target_peak_dbfs"] == -1.0
    assert mastering["target_true_peak_dbtp"] == -1.0
    assert mastering["output_true_peak_dbtp"] <= -1.0
    assert result.module_result.metrics["lufs_after"] == mastering["output_lufs"]
    assert result.module_result.metrics["vad_speech_ratio"] == mastering["vad_speech_ratio"]


def test_enhance_voice_preserve_format_keeps_stereo_layout(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTODATA_VOICE_MODEL_DIR", str(tmp_path))
    _fake_inference(monkeypatch)
    mono = _tone(48_000, 0.25, 0.2, 440.0)
    stereo = np.column_stack((mono, 0.5 * mono))

    result = enhance_voice(
        stereo,
        48_000,
        preserve_format=True,
        channel_axis=1,
    )

    assert result.status == ExecutionStatus.SUCCESS
    assert result.sample_rate == 48_000
    assert result.transformed_audio.shape == stereo.shape
    assert result.module_result.metrics["output_channels"] == 2
    assert calculate_true_peak_dbfs(result.transformed_audio, 48_000) <= -0.9


def test_wav_loader_downmixes_and_resamples_to_16khz():
    left = _tone(8_000)
    right = np.zeros_like(left)
    stereo = np.column_stack((left, right))
    interleaved = np.round(stereo * 32767.0).astype("<i2").tobytes()
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(2)
        wav_file.setsampwidth(2)
        wav_file.setframerate(8_000)
        wav_file.writeframes(interleaved)

    audio, sample_rate = load_audio(
        {"filename": "stereo.wav", "bytes": buffer.getvalue()}, target_sr=16_000
    )

    assert sample_rate == 16_000
    assert audio.dtype == np.float32
    assert audio.shape == (1_600,)
    assert 0.08 < float(np.max(np.abs(audio))) < 0.12


def test_resample_frames_preserves_stereo_layout():
    sample_rate = 44_100
    mono = _tone(sample_rate, 0.2, 0.2, 997.0)
    stereo = np.column_stack((mono, -mono))

    resampled = resample_frames(stereo, sample_rate, 48_000)

    assert resampled.shape[1] == 2
    assert resampled.shape[0] == round(mono.size * 48_000 / sample_rate)
    assert np.allclose(resampled[:, 0], -resampled[:, 1], atol=1e-6)


def test_pyav_decoder_uses_audio_resampler(monkeypatch):
    frame = SimpleNamespace(
        sample_rate=48_000,
        to_ndarray=lambda: np.stack(
            (
                np.full(16, 0.25, dtype=np.float32),
                np.full(16, -0.25, dtype=np.float32),
            )
        ),
    )
    stream = SimpleNamespace(type="audio", rate=48_000)

    class FakeContainer:
        streams = [stream]

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def decode(self, _stream):
            return [frame]

    class FakeResampler:
        def __init__(self, *, format):
            assert format == "fltp"

        def resample(self, input_frame):
            return [] if input_frame is None else [input_frame]

    fake_av = SimpleNamespace(
        AudioResampler=FakeResampler,
        open=lambda *_args, **_kwargs: FakeContainer(),
    )
    monkeypatch.setitem(__import__("sys").modules, "av", fake_av)

    decoded, sample_rate, channels = _decode_pyav(b"fake-container")

    assert decoded.shape == (16, 2)
    assert sample_rate == 48_000
    assert channels == 2


def test_audio_metrics_are_finite_and_identify_surrogate():
    reference = _tone()
    noise = np.full_like(reference, 0.01)

    assert compute_snr_db(reference, noise) > 20.0
    assert compute_sisdr(reference, reference) > 100.0
    metrics = evaluate_audio_telemetry(reference, 16_000)

    assert np.isfinite(metrics["snr_db"])
    assert np.isfinite(metrics["si_sdr_db"])
    assert metrics["pesq_method"] in {"pesq", "pesq_heuristic_surrogate"}
    assert 0.0 <= metrics["stoi_index"] <= 1.0
    assert metrics["clipping_ratio"] == 0.0
    assert np.isfinite(metrics["crest_factor_db"])
    assert np.isfinite(metrics["lufs_est"])


def test_true_peak_limiter_is_transparent_below_the_ceiling():
    source = _tone(16_000, 0.5, 0.1, 7_000.0)

    limited = apply_true_peak_limiter(source, 16_000, target_peak_dbfs=-1.0)

    assert np.allclose(limited, source, atol=1e-7)
    assert calculate_true_peak_dbfs(limited, 16_000) < -1.0


def test_true_peak_limiter_holds_ceiling_for_hot_audio():
    source = (_tone(48_000, 0.5, 1.5, 997.0)).astype(np.float32)

    limited = apply_true_peak_limiter(source, 48_000, target_peak_dbfs=-1.0)

    assert limited.shape == source.shape
    assert calculate_true_peak_dbfs(limited, 48_000) <= -0.9


def test_integrated_loudness_and_level_metering_are_finite():
    tone = _tone(48_000, 1.0, 0.2, 1_000.0)

    lufs = estimate_integrated_lufs(tone, 48_000)
    levels = analyze_audio_levels(tone, 48_000)

    assert np.isfinite(lufs) and -40.0 < lufs < 0.0
    assert levels["lufs"] == pytest.approx(lufs)
    assert np.isfinite(levels["rms_dbfs"])
    assert np.isfinite(levels["true_peak_dbfs"])


def test_spectrum_analysis_flags_mid_heavy_audio():
    sample_rate = 16_000
    mids = _tone(sample_rate, 1.0, 0.2, 500.0)

    analysis = analyze_audio_spectrum(mids, sample_rate)

    assert analysis["band_energies"]["mids"] > 0.9
    assert analysis["crest_factor_db"] > 0.0
    assert np.isfinite(analysis["lufs_est"])


def test_pcm_float_round_trip_preserves_samples():
    source = _tone(16_000, 0.25, 0.2, 440.0)

    pcm = float32_to_pcm_bytes(source, bit_depth=16)
    decoded = pcm_bytes_to_float32(pcm, sample_width=2, channels=1)

    assert decoded.shape == source.shape
    assert np.max(np.abs(decoded - source)) < 1e-4


def test_24bit_wav_export_round_trip():
    source = _tone()
    payload = encode_wav_bytes(source, 16_000, bit_depth=24)
    decoded, sample_rate = load_audio(
        {"filename": "enhanced.wav", "bytes": payload}, target_sr=16_000
    )

    assert sample_rate == 16_000
    assert decoded.shape == source.shape
    assert np.max(np.abs(decoded - source)) < 2e-6


def test_all_export_formats_round_trip_through_static_decoder():
    source = _tone(seconds=0.2)
    encoders = {
        "wav": lambda: encode_wav_bytes(source, 16_000, bit_depth=16),
        "mp3": lambda: encode_mp3_bytes(source, 16_000, bit_rate=320_000),
        "flac": lambda: encode_flac_bytes(source, 16_000),
        "ogg": lambda: encode_ogg_bytes(source, 16_000),
    }

    for extension, encode in encoders.items():
        payload = encode()
        decoded, sample_rate = load_audio(
            {"filename": f"export.{extension}", "bytes": payload},
            target_sr=16_000,
        )
        assert len(payload) > 100
        assert sample_rate == 16_000
        assert abs(decoded.size - source.size) < 2_000
        assert np.all(np.isfinite(decoded))


def test_compute_sisdr_zero_mean_centering_and_epsilon_floor():
    from modules.voice.audio_metrics import _EPSILON

    assert _EPSILON == 1e-10
    ref = _tone(16_000, 0.2).astype(np.float64)
    est = 0.7 * ref + 0.01 * np.roll(ref, 17)

    sisdr_clean = compute_sisdr(ref, est)
    sisdr_dc = compute_sisdr(ref + 50.0, est - 25.0)
    assert np.isclose(sisdr_clean, sisdr_dc, atol=1e-6)

    zero_score = compute_sisdr(
        np.zeros(512, dtype=np.float32), np.zeros(512, dtype=np.float32)
    )
    assert np.isfinite(zero_score)
    assert np.isclose(zero_score, 0.0, atol=1e-9)
