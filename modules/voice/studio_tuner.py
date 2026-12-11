"""Transparent speech mastering: rumble removal and one peak-constrained gain."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.signal import butter, sosfilt

from modules.voice import booster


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
