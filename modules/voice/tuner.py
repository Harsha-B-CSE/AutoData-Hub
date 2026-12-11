"""Read-only voice spectrum diagnostics."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.integrate import trapezoid
from scipy.signal import welch

from modules.voice import booster


def analyze_audio_spectrum(
    audio_signal: np.ndarray, sr: int = 16_000, *, channel_axis: int | None = None,
) -> dict[str, Any]:
    """Report loudness, crest factor and band power without modifying the waveform."""
    samples, _ = booster._samples_channels(audio_signal, channel_axis)
    levels = booster._measure(samples, sr).levels()
    peak = max(float(samples.max()), -float(samples.min())) if samples.size else 0.0
    crest = booster._dbfs(peak / levels["rms"]) if peak else 0.0

    bands = {"sub_bass": (20, 150), "mids": (250, 2_500), "highs": (3_000, 16_000)}
    ratios = dict.fromkeys(bands, 0.0)
    if len(samples) >= 8 and peak:
        frequencies, density = welch(samples, fs=sr, nperseg=min(4_096, len(samples)), axis=0)
        # Average powers, not waveforms, so opposite-polarity channels remain visible.
        density = density.mean(axis=1, dtype=np.float64)
        audible = frequencies >= 20.0
        total = trapezoid(density[audible], frequencies[audible])
        if total > 0.0:
            for name, (low, high) in bands.items():
                mask = (frequencies >= low) & (frequencies < high)
                ratios[name] = float(trapezoid(density[mask], frequencies[mask]) / total)
    return {"lufs_est": round(levels["lufs"], 4), "crest_factor_db": round(crest, 4),
            "band_energies": ratios}
