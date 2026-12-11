"""Channel-aware loudness/true-peak meters and a fixed-gain export limiter."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import firwin, oaconvolve, sosfilt

from modules.voice.audio_loader import MAX_AUDIO_CHANNELS


_SILENCE_DB = -120.0
_PEAK_FACTOR = 16
_FIR_RADIUS = 96  # Native samples of sinc context on either side of each phase.
_PEAK_BLOCK_VALUES = 524_288  # Oversampled values per block, one channel at a time.
# The worst sinusoidal under-read between 16x phases is 0.042 dB at Nyquist.
_PEAK_GUARD_DB = 0.1


def _samples_channels(audio: np.ndarray, channel_axis: int | None) -> tuple[np.ndarray, int | None]:
    samples = np.asarray(audio, dtype=np.float32)
    if not np.isfinite(samples).all():
        samples = np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0)
    if samples.ndim == 1:
        return samples[:, None], None
    if samples.ndim != 2:
        raise ValueError("Audio must be mono or a two-dimensional channel array.")
    if channel_axis is None:
        rows, cols = samples.shape
        channel_axis = 0 if rows and (not cols or rows < cols) else 1
    if channel_axis not in (0, 1, -1, -2):
        raise ValueError("channel_axis must identify one of the two axes.")
    channel_axis %= 2
    if not 1 <= samples.shape[channel_axis] <= MAX_AUDIO_CHANNELS:
        raise ValueError(f"Expected between 1 and {MAX_AUDIO_CHANNELS} audio channels.")
    return (samples.T if channel_axis == 0 else samples), channel_axis


def _with_gain(samples: np.ndarray, gain: float, channel_axis: int | None) -> np.ndarray:
    out = np.empty(samples.shape, dtype=np.float32)
    np.multiply(samples, gain, out=out, dtype=np.float64)
    if channel_axis is None:
        return out[:, 0]
    return np.ascontiguousarray(out.T) if channel_axis == 0 else out


def _dbfs(amplitude: float) -> float:
    return float(20.0 * np.log10(amplitude)) if amplitude > 0.0 else _SILENCE_DB


def _true_peak(samples: np.ndarray, factor: int = _PEAK_FACTOR) -> float:
    if not 1 <= factor <= 256:
        raise ValueError("oversample_factor must be between 1 and 256.")
    if not samples.size:
        return 0.0
    peak = max(float(samples.max()), -float(samples.min()))
    if factor == 1 or peak == 0.0:
        return peak

    radius = _FIR_RADIUS
    taps = factor * firwin(2 * radius * factor + 1, 1.0 / factor,
                           window=("kaiser", 10.0), scale=False)
    # Each row reconstructs one fractional-sample delay at the native rate.
    phases = np.pad(taps, (0, factor - 1)).reshape(-1, factor).T
    block = _PEAK_BLOCK_VALUES // factor
    for channel in samples.T:
        for start in range(0, channel.size, block):
            end = min(start + block, channel.size)
            left = max(0, start - radius)
            context = channel[left : end + radius]
            if not np.any(context):
                continue
            interp = oaconvolve(context[None, :], phases, axes=-1)
            # Discard the FIR delay and both halos. Only file endpoints see zeros.
            offset = radius + start - left
            core = interp[:, offset : offset + end - start]
            peak = max(peak, float(core.max()), -float(core.min()))
    return peak


def calculate_true_peak_dbfs(
    audio_signal: np.ndarray,
    sample_rate: int = 16_000,
    *,
    oversample_factor: int = 4,
) -> float:
    """Measure the highest inter-sample peak of any channel, in dBTP."""
    if not np.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("sample_rate must be positive.")
    samples, _ = _samples_channels(audio_signal, None)
    return _dbfs(_true_peak(samples, int(oversample_factor)))


def _loudness_blocks(samples: np.ndarray, sr: int) -> np.ndarray:
    if not np.isfinite(sr) or sr <= 0:
        raise ValueError("sample_rate must be positive.")
    if not samples.size or not np.any(samples):
        return np.empty(0)

    # BS.1770 K-weighting is applied to the meter only, never to the waveform.
    k = np.tan(np.pi * min(1681.974450955533 / sr, 0.45))
    q = 0.7071752369554196
    vh = 10.0 ** (3.999843853973347 / 20.0)
    vb = vh ** 0.4996667741545416
    a = 1.0 + k / q + k * k
    shelf = [(vh + vb * k / q + k * k) / a, 2 * (k * k - vh) / a,
             (vh - vb * k / q + k * k) / a, 1, 2 * (k * k - 1) / a, (1 - k / q + k * k) / a]
    k = np.tan(np.pi * min(38.13547087602444 / sr, 0.45))
    q = 0.5003270373238773
    a = 1.0 + k / q + k * k
    sos = np.array([shelf, [1, -2, 1, 1, 2 * (k * k - 1) / a, (1 - k / q + k * k) / a]])

    window = min(len(samples), max(1, round(0.4 * sr)))
    hop = max(1, round(0.1 * sr))
    chunks = []
    tail = np.empty(0)
    state = np.zeros((len(sos), 2, samples.shape[1]))
    step = max(1, 131_072 // samples.shape[1])
    for start in range(0, len(samples), step):
        weighted, state = sosfilt(sos, samples[start : start + step], axis=0, zi=state)
        # Sum channel powers (not channel waveforms): polarity cannot cancel loudness.
        power = np.concatenate((tail, np.einsum("ij,ij->i", weighted, weighted)))
        if power.size >= window:
            windows = np.lib.stride_tricks.sliding_window_view(power, window)[::hop]
            chunks.append(windows.mean(axis=1))
            power = power[len(windows) * hop :]
        tail = power
    return np.concatenate(chunks)


def _gated_lufs(powers: np.ndarray) -> float:
    absolute = powers[powers > 10.0 ** ((-70.0 + 0.691) / 10.0)]
    if not absolute.size:
        return _SILENCE_DB
    gated = absolute[absolute > 0.1 * absolute.mean()]
    return float(-0.691 + 10.0 * np.log10(gated.mean()))


def estimate_integrated_lufs(
    audio_signal: np.ndarray,
    sample_rate: int = 16_000,
) -> float:
    """Estimate gated LUFS with unit channel weights (no surround speaker map)."""
    samples, _ = _samples_channels(audio_signal, None)
    return _gated_lufs(_loudness_blocks(samples, sample_rate))


@dataclass
class _Measurement:
    rms: float
    peak: float
    powers: np.ndarray

    def levels(self, gain: float = 1.0) -> dict[str, float]:
        rms = self.rms * gain
        # Re-gate after scaling: the absolute LUFS gate is not gain invariant.
        return {"lufs": _gated_lufs(self.powers * gain**2), "rms": rms,
                "rms_dbfs": _dbfs(rms), "true_peak_dbfs": _dbfs(self.peak * gain)}


def _measure(samples: np.ndarray, sr: int) -> _Measurement:
    power = np.einsum("ij,ij->", samples, samples, dtype=np.float64) if samples.size else 0.0
    rms = float(np.sqrt(power / samples.size)) if samples.size else 0.0
    return _Measurement(rms, _true_peak(samples), _loudness_blocks(samples, sr))


def analyze_audio_levels(
    audio_signal: np.ndarray, sample_rate: int = 16_000, *, channel_axis: int | None = None,
) -> dict[str, float]:
    samples, _ = _samples_channels(audio_signal, channel_axis)
    return _measure(samples, sample_rate).levels()


def _constrained_gain_db(requested_db: float, peak: float, ceiling_db: float) -> float:
    if not np.isfinite(ceiling_db) or ceiling_db > 0:
        raise ValueError("target_peak_dbfs must be finite and at most 0 dBTP.")
    return min(requested_db, ceiling_db - _PEAK_GUARD_DB - _dbfs(peak)) if peak else requested_db


def apply_true_peak_limiter(
    audio_signal: np.ndarray,
    sr: int = 16_000,
    *,
    target_peak_dbfs: float = -1.0,
    channel_axis: int | None = None,
) -> np.ndarray:
    """Leave export audio untouched or attenuate all samples/channels by one gain."""
    if not np.isfinite(sr) or sr <= 0:
        raise ValueError("sr must be positive.")
    samples, axis = _samples_channels(audio_signal, channel_axis)
    gain_db = _constrained_gain_db(0.0, _true_peak(samples), target_peak_dbfs)
    return _with_gain(samples, 10.0 ** (gain_db / 20.0), axis)
