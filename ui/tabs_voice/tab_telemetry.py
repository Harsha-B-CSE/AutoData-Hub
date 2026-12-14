"""Compare the input with the actual output from the current model run."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import plotly.graph_objects as go
from scipy.signal import spectrogram
import streamlit as st

from modules.voice.audio_loader import LoadedAudio
from ui.utils_ux import render_tab_guidance_header

if TYPE_CHECKING:
    from modules.voice.pipeline_voice import VoiceTransformResult


_MAX_WAVEFORM_POINTS = 4_000
_CHUNK_SECONDS = 5.0


def _telemetry_cache_key(loaded: LoadedAudio, result: VoiceTransformResult | None) -> str:
    """Stable key for one decoded input and its current enhanced output."""
    parts = [
        str(st.session_state.get("voice_source_fingerprint") or ""),
        loaded.filename,
        str(loaded.sample_rate),
    ]
    if result is not None:
        audio = result.transformed_audio
        parts.extend([
            str(result.sample_rate),
            str(0 if audio is None else int(np.asarray(audio).size)),
            f"{float(result.execution_time_ms):.3f}",
        ])
    return "|".join(parts)


def _downsample_waveform(
    audio: np.ndarray,
    rate: int,
    max_points: int = _MAX_WAVEFORM_POINTS,
) -> tuple[np.ndarray, np.ndarray]:
    """Return time/value arrays with at most *max_points* browser samples."""
    if audio.size == 0 or rate <= 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float32)
    stride = max(1, math.ceil(audio.size / max_points))
    values = np.asarray(audio)[::stride]
    if values.size > max_points:
        values = values[:max_points]
    times = np.arange(values.size, dtype=np.float64) * stride / float(rate)
    return times, values


@st.cache_data(max_entries=4, ttl=1800, show_spinner=False)
def _cached_waveform_plot_data(
    audio_file_hash: str,
    sample_rate: int,
    chunk_seconds: float,
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Downsample input/enhanced waveforms once per audio key."""
    del audio_file_hash, chunk_seconds
    loaded = st.session_state.get("voice_loaded_audio")
    if loaded is None:
        return []
    signals = [("Input", loaded.waveform, loaded.sample_rate)]
    result = st.session_state.get("voice_transform_result")
    if result is not None and result.transformed_audio is not None:
        signals.append(("Enhanced", result.transformed_audio, result.sample_rate))
    series = []
    for label, audio, rate in signals:
        times, values = _downsample_waveform(np.asarray(audio), int(rate or sample_rate))
        series.append((label, times, values))
    return series


@st.cache_data(max_entries=4, ttl=1800, show_spinner=False)
def _cached_spectral_diagnostics(
    audio_file_hash: str,
    sample_rate: int,
    chunk_seconds: float,
) -> list[dict]:
    """Cache Welch/SNR diagnostics for the measured interval."""
    del audio_file_hash
    from modules.voice.tuner import analyze_audio_spectrum

    loaded = st.session_state.get("voice_loaded_audio")
    if loaded is None:
        return []
    result = st.session_state.get("voice_transform_result")
    signals = [("Input", loaded.waveform, loaded.sample_rate, None)]
    if result is not None and result.transformed_audio is not None:
        levels = (result.module_result.metrics if result.module_result else {}).get(
            "enhanced"
        )
        signals.append(("Enhanced", result.transformed_audio, result.sample_rate, levels))
    rows = []
    for label, audio, rate, levels in signals:
        frames = max(8, int(float(chunk_seconds) * int(rate or sample_rate)))
        window = np.asarray(audio, dtype=np.float32)[:frames]
        if window.ndim == 2:
            window = window.mean(axis=1, dtype=np.float32)
        spectrum = analyze_audio_spectrum(window, int(rate or sample_rate))
        bands = spectrum.get("band_energies", {})
        rows.append({
            "Signal": label,
            "LUFS (est.)": spectrum["lufs_est"],
            "Crest factor (dB)": spectrum["crest_factor_db"],
            "Sub-bass": round(float(bands.get("sub_bass", 0.0)) * 100, 2),
            "Mids": round(float(bands.get("mids", 0.0)) * 100, 2),
            "Highs": round(float(bands.get("highs", 0.0)) * 100, 2),
            "SNR (dB)": None if not levels else levels.get("snr_db"),
        })
    return rows


def _mastering_telemetry(metrics: dict) -> dict:
    """Normalize broadcast-mastering telemetry for display (legacy-safe)."""

    mastering = metrics.get("mastering") if isinstance(metrics.get("mastering"), dict) else {}
    raw = metrics.get("raw") if isinstance(metrics.get("raw"), dict) else {}
    enhanced = metrics.get("enhanced") if isinstance(metrics.get("enhanced"), dict) else {}
    ratio = mastering.get("vad_speech_ratio", metrics.get("vad_speech_ratio"))
    ratio_pct = None
    if ratio is not None:
        ratio_value = float(ratio)
        ratio_pct = ratio_value * 100.0 if ratio_value <= 1.0 else ratio_value
    return {
        "lufs_before": mastering.get("input_lufs", metrics.get("lufs_before", raw.get("lufs_est"))),
        "lufs_after": mastering.get("output_lufs", metrics.get("lufs_after", enhanced.get("lufs_est"))),
        "true_peak_dbtp": mastering.get(
            "output_true_peak_dbtp", metrics.get("true_peak_dbtp", enhanced.get("true_peak_dbfs"))
        ),
        "vad_speech_ratio": ratio,
        "speech_activity_ratio_pct": ratio_pct,
    }


def render_tab_telemetry(loaded: LoadedAudio, result: VoiceTransformResult | None) -> None:
    render_tab_guidance_header(
        title="Voice Telemetry",
        objective="Inspect timing, frequency content, and the level of the enhanced signal.",
        methodology=(
            "Compare the input and output on a common waveform and spectrogram scale. "
            "After a run, the level table reports measurements on each signal."
        ),
        deliverable="An input preview before processing, then a side-by-side audio comparison and run details.",
    )
    telemetry_key = _telemetry_cache_key(loaded, result)
    signals = [("Input", loaded.waveform, loaded.sample_rate)]
    if result is None:
        st.caption("Showing the decoded input only. Output measurements appear after a successful run.")
    else:
        signals.append(("Enhanced", result.transformed_audio, result.sample_rate))
        metrics = result.module_result.metrics
        rows = []
        for label, levels in (("Input", metrics["raw"]), ("Enhanced", metrics["enhanced"])):
            rows.append({
                "Signal": label,
                "RMS (dBFS)": levels["rms_dbfs"],
                "True peak (dBTP)": levels["true_peak_dbfs"],
                "Loudness (LUFS)": levels["lufs_est"],
                "Estimated SNR (dB)": levels["snr_db"],
                "Estimated SI-SDR (dB)": levels["si_sdr_db"],
            })
        st.dataframe(rows, hide_index=True, width="stretch")
        start = metrics["telemetry_start_frame"] / result.sample_rate
        end = start + metrics["telemetry_frames"] / result.sample_rate
        st.caption(
            f"Measured interval: {start:.2f} to {end:.2f} s. "
            "SNR and SI-SDR use an estimated clean reference, not a separate clean recording. "
            "They are not model quality scores."
        )
        broadcast = _mastering_telemetry(metrics)

        def _fmt(value, suffix=""):
            return "—" if value is None else f"{float(value):.2f}{suffix}"

        st.markdown("**Broadcast mastering**")
        before_col, after_col, peak_col, speech_col = st.columns(4)
        before_col.metric("Loudness Before (LUFS)", _fmt(broadcast["lufs_before"]))
        after_col.metric("Loudness After (LUFS)", _fmt(broadcast["lufs_after"]))
        peak_col.metric("True Peak (dBTP)", _fmt(broadcast["true_peak_dbtp"]))
        speech_value = broadcast["speech_activity_ratio_pct"]
        speech_col.metric(
            "Speech Activity Ratio (%)",
            "—" if speech_value is None else f"{float(speech_value):.1f} %",
        )
        st.caption(
            f"Loudness Before → After: {_fmt(broadcast['lufs_before'], ' LUFS')} → "
            f"{_fmt(broadcast['lufs_after'], ' LUFS')} · "
            f"True Peak: {_fmt(broadcast['true_peak_dbtp'], ' dBTP')} · "
            f"Speech Activity Ratio: {_fmt(speech_value, ' %')}"
        )
        with st.expander("Processing details"):
            st.json({"mastering": metrics["mastering"], "steps": result.step_queue})

        spectral_rows = _cached_spectral_diagnostics(
            telemetry_key,
            loaded.sample_rate,
            _CHUNK_SECONDS,
        )
        if spectral_rows:
            st.markdown(f"**Spectral diagnostics (first {_CHUNK_SECONDS:g} s)**")
            st.dataframe(spectral_rows, hide_index=True, width="stretch")

    st.subheader("Waveform")
    figure = go.Figure()
    plot_series = _cached_waveform_plot_data(
        telemetry_key,
        loaded.sample_rate,
        _CHUNK_SECONDS,
    )
    for (label, times, values), color in zip(plot_series, ("#8B5CF6", "#34D399")):
        figure.add_scattergl(
            name=label, x=times, y=values,
            mode="lines", line={"color": color, "width": 1},
            hovertemplate="%{x:.3f} s<br>%{y:.4f}<extra>%{fullData.name}</extra>",
        )
    figure.update_layout(
        height=280, template="plotly_dark", margin={"l": 20, "r": 20, "t": 10, "b": 20},
        xaxis_title="Time (s)", yaxis_title="Amplitude", yaxis_range=[-1.05, 1.05],
    )
    st.plotly_chart(figure, width="stretch", config={"displaylogo": False})

    st.subheader("Spectrogram")
    st.caption("First five seconds, with the same frequency and magnitude scales for both signals.")
    for column, (label, audio, rate) in zip(st.columns(len(signals)), signals, strict=True):
        preview = audio[: int(_CHUNK_SECONDS * rate)]
        if preview.size < 32:
            column.caption(f"{label}: too few samples for a spectrogram.")
            continue
        window = min(1_024, preview.size)
        frequencies, times, magnitude = spectrogram(
            preview, fs=rate, window="hann", nperseg=window, noverlap=window // 2,
            scaling="spectrum", mode="magnitude",
        )
        figure = go.Figure(go.Heatmap(
            x=times, y=frequencies, z=20 * np.log10(np.maximum(magnitude, 1e-5)),
            zmin=-100, zmax=0, colorscale="Magma", colorbar={"title": "dB"},
            hovertemplate="%{x:.3f} s<br>%{y:.0f} Hz<br>%{z:.1f} dB<extra></extra>",
        ))
        figure.update_layout(
            title=label, height=320, template="plotly_dark", margin={"l": 20, "r": 20, "t": 45, "b": 20},
            xaxis_title="Time (s)", yaxis_title="Frequency (Hz)", yaxis_range=[0, rate / 2],
        )
        column.plotly_chart(figure, width="stretch", config={"displaylogo": False})
