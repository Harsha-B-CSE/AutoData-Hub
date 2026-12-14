"""Transparent speech mastering: rumble removal and one peak-constrained gain."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import minimum_filter1d, uniform_filter1d
from scipy.signal import butter, resample_poly, sosfilt

from modules.voice import booster
from modules.voice.audio_metrics import measure_integrated_lufs


def apply_studio_mastering_chain(
    audio: np.ndarray,
    sr: int = 16_000,
    *,
    channel_axis: int | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Preserve duration, layout and dynamics; the peak ceiling takes priority over LUFS."""
    highpass_hz, target_lufs, ceiling_db = 80.0, -16.0, -1.0
    if not np.isfinite(sr) or sr <= 2 * highpass_hz:
        raise ValueError("An 80 Hz high-pass requires a sample rate above 160 Hz.")
    samples, axis = booster._samples_channels(audio, channel_axis)
    input_levels = booster._measure(samples, sr).levels()
    sos = butter(4, highpass_hz, btype="highpass", fs=sr, output="sos")
    filtered = sosfilt(sos, samples, axis=0) if samples.size else samples

    meter = booster._measure(filtered, sr)
    lufs = booster._gated_lufs(meter.powers)
    # Do not raise digital silence or material below the absolute loudness gate.
    requested_db = target_lufs - lufs if lufs > -70.0 else 0.0
    gain_db = booster._constrained_gain_db(requested_db, meter.peak, ceiling_db)
    gain = 10.0 ** (gain_db / 20.0)
    return booster._with_gain(filtered, gain, axis), {
        "status": "SUCCESS",
        "stages": ["highpass_filter", "loudness_normalization", "true_peak_limiter"],
        "input_levels": input_levels,
        "output_levels": meter.levels(gain),
        "channel_count": int(samples.shape[1]),
        "highpass_hz": highpass_hz,
        "target_lufs": target_lufs,
        "target_peak_dbfs": ceiling_db,
        "applied_gain_db": gain_db,
        "peak_limited": gain_db < requested_db,
    }


_VAD_FLOOR = 10.0 ** (-18.0 / 20.0)


def _vad_frame_features(
    mono: np.ndarray, sample_rate: int
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Per-frame RMS (dBFS) and spectral flatness: 20 ms frames, 10 ms hop."""

    frame_len = max(1, round(0.020 * sample_rate))
    hop = max(1, round(0.010 * sample_rate))
    if mono.size == 0:
        return np.empty(0), np.empty(0), frame_len, hop
    frame_count = 1 if mono.size <= frame_len else 1 + (mono.size - frame_len) // hop
    padded_len = frame_len + (frame_count - 1) * hop
    padded = mono if padded_len <= mono.size else np.pad(mono, (0, padded_len - mono.size))
    windows = np.lib.stride_tricks.sliding_window_view(padded, frame_len)[::hop][:frame_count]
    hann = np.hanning(frame_len).astype(np.float32)
    rms_db = np.empty(frame_count, dtype=np.float64)
    flatness = np.empty(frame_count, dtype=np.float64)
    chunk = 512
    for start in range(0, frame_count, chunk):
        block = np.asarray(windows[start : start + chunk], dtype=np.float32)
        rms = np.sqrt(np.mean(np.square(block, dtype=np.float64), axis=1))
        rms_db[start : start + block.shape[0]] = 20.0 * np.log10(np.maximum(rms, 1e-12))
        power = np.square(np.abs(np.fft.rfft(block * hann, axis=1)), dtype=np.float64)
        floor = np.maximum(power, 1e-12)
        geometric = np.exp(np.mean(np.log(floor), axis=1))
        arithmetic = np.mean(power, axis=1)
        flatness[start : start + block.shape[0]] = np.where(
            arithmetic > 1e-12, geometric / np.maximum(arithmetic, 1e-12), 1.0
        )
    return rms_db, np.clip(flatness, 0.0, 1.0), frame_len, hop


def _vad_decisions(rms_db: np.ndarray, flatness: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Speech = near-peak energy and tonal (low flatness), 2-frame dilated."""

    if rms_db.size == 0:
        return np.zeros(0, dtype=bool), np.zeros(0, dtype=bool)
    peak_db = float(np.max(rms_db))
    if not np.isfinite(peak_db) or peak_db <= -120.0:
        empty = np.zeros(rms_db.shape, dtype=bool)
        return empty, empty.copy()
    near_peak = rms_db >= peak_db - 30.0
    loud = rms_db >= peak_db - 8.0
    speech = near_peak & ((flatness < 0.45) | loud)
    dilated = speech.copy()
    for shift in (1, 2):
        dilated[shift:] |= speech[:-shift]
        dilated[:-shift] |= speech[shift:]
    return speech, dilated


def _vad_gain_envelope(
    speech_dilated: np.ndarray, sample_count: int, sample_rate: int, hop: int
) -> np.ndarray:
    """Per-sample gain with cosine lookahead attack (15 ms) / release (80 ms)."""

    if sample_count == 0 or speech_dilated.size == 0:
        return np.ones(sample_count, dtype=np.float32)
    frame_gain = np.where(speech_dilated, 1.0, _VAD_FLOOR).astype(np.float32)
    gain = np.repeat(frame_gain, hop)
    if gain.size < sample_count:
        gain = np.pad(gain, (0, sample_count - gain.size), constant_values=float(frame_gain[-1]))
    gain = np.ascontiguousarray(gain[:sample_count], dtype=np.float32)
    attack = max(1, round(0.015 * sample_rate))
    release = max(1, round(0.080 * sample_rate))
    for index in range(1, frame_gain.size):
        if frame_gain[index] == frame_gain[index - 1]:
            continue
        position = index * hop
        if frame_gain[index] > frame_gain[index - 1]:
            start, end = max(0, position - attack), min(sample_count, position)
            if end > start:
                progress = np.arange(end - start, dtype=np.float64) / float(end - start)
                ramp = 0.5 - 0.5 * np.cos(np.pi * progress)
                gain[start:end] = (_VAD_FLOOR + (1.0 - _VAD_FLOOR) * ramp).astype(np.float32)
        else:
            start, end = position, min(sample_count, position + release)
            if end > start:
                progress = np.arange(end - start, dtype=np.float64) / float(end - start)
                ramp = 0.5 - 0.5 * np.cos(np.pi * progress)
                gain[start:end] = (1.0 - (1.0 - _VAD_FLOOR) * ramp).astype(np.float32)
    return gain


def _apply_vad_gate(
    samples: np.ndarray, sample_rate: int
) -> tuple[np.ndarray, float, float]:
    """Suppress non-speech pauses by up to 18 dB; return ratio and SNR gain."""

    mono = np.mean(samples, axis=1, dtype=np.float32) if samples.size else np.empty(0, dtype=np.float32)
    rms_db, flatness, _frame_len, hop = _vad_frame_features(mono, sample_rate)
    speech, dilated = _vad_decisions(rms_db, flatness)
    speech_ratio = float(np.mean(speech)) if speech.size else 0.0
    if not samples.size or not np.any(samples):
        return samples.copy(), speech_ratio, 0.0
    envelope = _vad_gain_envelope(dilated, samples.shape[0], sample_rate, hop)
    gated_mono = mono * envelope
    gated = np.ascontiguousarray(samples * envelope[:, None], dtype=np.float32)
    del envelope

    snr_gain_db = 0.0
    if np.any(dilated) and np.any(~dilated):
        sample_speech = np.repeat(dilated, hop)
        sample_speech = np.pad(
            sample_speech, (0, max(0, mono.size - sample_speech.size))
        )[: mono.size] if sample_speech.size < mono.size else sample_speech[: mono.size]
        before_s = float(np.mean(np.square(mono[sample_speech], dtype=np.float64))) if np.any(sample_speech) else 0.0
        before_n = float(np.mean(np.square(mono[~sample_speech], dtype=np.float64))) if np.any(~sample_speech) else 0.0
        after_s = float(np.mean(np.square(gated_mono[sample_speech], dtype=np.float64))) if np.any(sample_speech) else 0.0
        after_n = float(np.mean(np.square(gated_mono[~sample_speech], dtype=np.float64))) if np.any(~sample_speech) else 0.0
        if min(before_s, before_n, after_s, after_n) > 1e-12:
            before = 10.0 * np.log10(before_s / before_n)
            after = 10.0 * np.log10(after_s / after_n)
            snr_gain_db = float(np.clip(after - before, 0.0, 18.0))
    del gated_mono, mono
    return gated, speech_ratio, snr_gain_db


def _high_shelf_sos(sample_rate: int, frequency_hz: float, gain_db: float) -> np.ndarray:
    """RBJ high-shelf biquad (SciPy butter has no highshelf band type)."""

    amplitude = 10.0 ** (gain_db / 40.0)
    omega = 2.0 * np.pi * frequency_hz / float(sample_rate)
    cosine = float(np.cos(omega))
    alpha = float(np.sin(omega)) / (2.0 * 0.7071067811865476)
    root = float(np.sqrt(amplitude)) * alpha
    b = np.array(
        [
            amplitude * ((amplitude + 1.0) + (amplitude - 1.0) * cosine + 2.0 * root),
            -2.0 * amplitude * ((amplitude - 1.0) + (amplitude + 1.0) * cosine),
            amplitude * ((amplitude + 1.0) + (amplitude - 1.0) * cosine - 2.0 * root),
        ],
        dtype=np.float64,
    )
    a = np.array(
        [
            (amplitude + 1.0) - (amplitude - 1.0) * cosine + 2.0 * root,
            2.0 * ((amplitude - 1.0) - (amplitude + 1.0) * cosine),
            (amplitude + 1.0) - (amplitude - 1.0) * cosine - 2.0 * root,
        ],
        dtype=np.float64,
    )
    return np.array([[b[0] / a[0], b[1] / a[0], b[2] / a[0], 1.0, a[1] / a[0], a[2] / a[0]]])


def _limiter_gain(oversampled: np.ndarray, sample_rate: int, ceiling: float) -> tuple[np.ndarray, bool]:
    """Smooth linked gain envelope from the 4x oversampled magnitude.

    Gain reduction is look-ahead (minimum-filtered) then smoothed, so the
    envelope can be decimated to the native rate and applied there without
    the decimation overshoot a memoryless waveshaper would create.
    """

    magnitude = np.max(np.abs(oversampled), axis=1) if oversampled.ndim == 2 else np.abs(oversampled)
    knee = ceiling * 10.0 ** (-3.0 / 20.0)
    engaged = bool(np.any(magnitude > knee))
    if not engaged:
        return np.ones(magnitude.shape, dtype=np.float64), False
    span = ceiling - knee
    mapped = np.where(magnitude > knee, knee + span * np.tanh(np.maximum(magnitude - knee, 0.0) / span), magnitude)
    gain = np.where(magnitude > 1e-12, mapped / np.maximum(magnitude, 1e-12), 1.0)
    gain = np.clip(gain, 0.0, 1.0)
    up_rate = sample_rate * 4
    min_window = max(1, int(round(up_rate * 0.005)))
    if min_window % 2 == 0:
        min_window += 1
    gain = minimum_filter1d(gain, size=min_window, mode="nearest")
    smooth_window = max(1, int(round(up_rate * 0.002)))
    if smooth_window % 2 == 0:
        smooth_window += 1
    if smooth_window > 1:
        gain = uniform_filter1d(gain, size=smooth_window, mode="nearest")
    return np.clip(gain, 0.0, 1.0), engaged


def _true_peak_limit(
    samples: np.ndarray, sample_rate: int, ceiling: float
) -> tuple[np.ndarray, bool]:
    """4x oversampled soft-knee limiting, processed in bounded blocks."""

    if not samples.size:
        return samples, False
    block_len = max(4_096, int(sample_rate))
    context = max(256, round(0.010 * sample_rate))
    out = np.empty_like(samples)
    engaged_any = False
    for start in range(0, samples.shape[0], block_len):
        end = min(start + block_len, samples.shape[0])
        left = max(0, start - context)
        right = min(samples.shape[0], end + context)
        up = np.ascontiguousarray(resample_poly(samples[left:right], 4, 1, axis=0), dtype=np.float32)
        gain_up, engaged = _limiter_gain(up, sample_rate, ceiling)
        engaged_any = engaged_any or engaged
        del up
        if not engaged:
            out[start:end] = samples[start:end]
            continue
        gain_native = np.asarray(resample_poly(gain_up, 1, 4)[: right - left], dtype=np.float32)
        del gain_up
        if gain_native.size < right - left:
            gain_native = np.pad(gain_native, (0, right - left - gain_native.size), mode="edge")
        offset = start - left
        core_gain = np.clip(gain_native[offset : offset + (end - start)], 0.0, 1.0)
        out[start:end] = np.ascontiguousarray(
            samples[start:end] * core_gain[:, None], dtype=np.float32
        )
        del gain_native, core_gain
    return out, engaged_any


def apply_broadcast_mastering(
    audio: np.ndarray,
    sample_rate: int,
    target_lufs: float = -16.0,
    true_peak_dbtp: float = -1.0,
    enable_vad_gate: bool = True,
) -> tuple[np.ndarray, dict]:
    """Broadcast chain: VAD conditioning, warmth, LUFS gain, true-peak limiter.

    The VAD gate (-18 dB floor, cosine attack/release) suppresses residual
    hiss between utterances, a 75 Hz 2nd-order high-pass removes rumble and a
    +1.5 dB shelf above 7.5 kHz restores air, loudness is normalized to
    ``target_lufs`` and a 4x oversampled soft-knee limiter holds the
    ``true_peak_dbtp`` ceiling (linear ``<= 10**(true_peak_dbtp/20)``).
    """

    if not np.isfinite(sample_rate) or float(sample_rate) <= 2 * 75.0:
        raise ValueError("A 75 Hz high-pass requires a sample rate above 150 Hz.")
    if not np.isfinite(target_lufs):
        raise ValueError("target_lufs must be finite.")
    if not np.isfinite(true_peak_dbtp) or float(true_peak_dbtp) > 0.0:
        raise ValueError("true_peak_dbtp must be finite and at most 0 dBTP.")
    sr = int(sample_rate)
    target_lufs = float(target_lufs)
    true_peak_dbtp = float(true_peak_dbtp)
    ceiling = 10.0 ** (true_peak_dbtp / 20.0)
    limiter_ceiling = ceiling * 10.0 ** (-0.1 / 20.0)

    samples, axis = booster._samples_channels(audio, None)
    input_lufs = float(measure_integrated_lufs(audio, sr))
    if not samples.size:
        empty = np.asarray(audio, dtype=np.float32).copy()
        return empty, {
            "status": "SUCCESS",
            "stages": ["vad_gate", "highpass_filter", "air_shelf", "loudness_normalization", "true_peak_limiter"],
            "input_lufs": input_lufs,
            "lufs_before": input_lufs,
            "output_lufs": input_lufs,
            "lufs_after": input_lufs,
            "output_true_peak_dbtp": -120.0,
            "true_peak_dbtp": -120.0,
            "vad_speech_ratio": 0.0,
            "snr_gain_db": 0.0,
            "target_lufs": target_lufs,
            "target_true_peak_dbtp": true_peak_dbtp,
            "true_peak_dbtp_ceiling": true_peak_dbtp,
            "enable_vad_gate": bool(enable_vad_gate),
            "highpass_hz": 75.0,
            "channel_count": int(samples.shape[1]) if samples.ndim == 2 else 1,
        }

    def rms_dbfs(values: np.ndarray) -> float:
        if not values.size:
            return -120.0
        rms = float(np.sqrt(np.mean(np.square(values, dtype=np.float64))))
        return float(20.0 * np.log10(rms)) if rms > 0 else -120.0

    input_peak = booster._true_peak(samples, 4)
    input_levels = {
        "lufs": input_lufs,
        "rms_dbfs": rms_dbfs(samples),
        "true_peak_dbfs": booster._dbfs(input_peak),
    }

    if enable_vad_gate:
        working, vad_speech_ratio, snr_gain_db = _apply_vad_gate(samples, sr)
    else:
        mono = np.mean(samples, axis=1, dtype=np.float32) if samples.size else np.empty(0, dtype=np.float32)
        frame_rms, frame_flatness, _frame_len, _hop = _vad_frame_features(mono, sr)
        speech, _dilated = _vad_decisions(frame_rms, frame_flatness)
        vad_speech_ratio = float(np.mean(speech)) if speech.size else 1.0
        snr_gain_db = 0.0
        working = samples
        del mono

    sos = butter(2, 75.0, btype="highpass", fs=sr, output="sos")
    working = np.ascontiguousarray(sosfilt(sos, working, axis=0), dtype=np.float32)
    if sr > 2 * 7_500:
        working = np.ascontiguousarray(
            sosfilt(_high_shelf_sos(sr, 7_500.0, 1.5), working, axis=0), dtype=np.float32
        )

    conditioned_lufs = float(measure_integrated_lufs(working, sr))
    gain_db = target_lufs - conditioned_lufs if conditioned_lufs > -70.0 else 0.0
    if gain_db:
        working = np.ascontiguousarray(working * np.float32(10.0 ** (gain_db / 20.0)), dtype=np.float32)

    peak_limited = False
    for _iteration in range(6):
        working, engaged = _true_peak_limit(working, sr, limiter_ceiling)
        peak_limited = peak_limited or engaged
        current_lufs = float(measure_integrated_lufs(working, sr))
        if current_lufs <= -70.0:
            break
        residual_db = target_lufs - current_lufs
        if abs(residual_db) <= 0.05:
            break
        working = np.ascontiguousarray(
            working * np.float32(10.0 ** (residual_db / 20.0)), dtype=np.float32
        )
    else:
        working, engaged = _true_peak_limit(working, sr, limiter_ceiling)
        peak_limited = peak_limited or engaged

    output_peak = booster._true_peak(working, 4)
    if output_peak > limiter_ceiling:
        trim = limiter_ceiling / output_peak
        working = np.ascontiguousarray(working * np.float32(trim), dtype=np.float32)
        output_peak *= trim
        peak_limited = True

    output_lufs = float(measure_integrated_lufs(working, sr))
    output_true_peak_dbtp = float(booster._dbfs(output_peak))
    output_levels = {
        "lufs": output_lufs,
        "rms_dbfs": rms_dbfs(working),
        "true_peak_dbfs": output_true_peak_dbtp,
    }
    mastered = booster._with_gain(working, 1.0, axis)
    channel_count = int(samples.shape[1])
    del working, samples
    metrics: dict[str, Any] = {
        "status": "SUCCESS",
        "stages": [
            "vad_gate",
            "highpass_filter",
            "air_shelf",
            "loudness_normalization",
            "true_peak_limiter",
        ],
        "input_lufs": input_lufs,
        "lufs_before": input_lufs,
        "output_lufs": output_lufs,
        "lufs_after": output_lufs,
        "output_true_peak_dbtp": output_true_peak_dbtp,
        "true_peak_dbtp": output_true_peak_dbtp,
        "target_true_peak_dbtp": true_peak_dbtp,
        "vad_speech_ratio": float(vad_speech_ratio),
        "snr_gain_db": float(snr_gain_db),
        "target_lufs": target_lufs,
        "enable_vad_gate": bool(enable_vad_gate),
        "highpass_hz": 75.0,
        "air_shelf_db": 1.5,
        "air_shelf_hz": 7_500.0,
        "applied_gain_db": float(gain_db),
        "normalization_gain_db": float(gain_db),
        "peak_limited": bool(peak_limited),
        "target_peak_dbfs": true_peak_dbtp,
        "channel_count": channel_count,
        "input_levels": input_levels,
        "output_levels": output_levels,
    }
    return np.ascontiguousarray(mastered, dtype=np.float32), metrics
