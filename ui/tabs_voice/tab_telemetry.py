"""Compare the input with the actual output from the current model run."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import plotly.graph_objects as go
from scipy.signal import spectrogram
import streamlit as st

from modules.voice.audio_loader import LoadedAudio
from ui.utils_ux import render_tab_guidance_header

if TYPE_CHECKING:
    from modules.voice.pipeline_voice import VoiceTransformResult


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
        with st.expander("Processing details"):
            st.json({"mastering": metrics["mastering"], "steps": result.step_queue})

    st.subheader("Waveform")
    figure = go.Figure()
    for (label, audio, rate), color in zip(signals, ("#8B5CF6", "#34D399")):
        stride = max(1, (audio.size + 7_999) // 8_000)
        figure.add_scattergl(
            name=label, x=np.arange(0, audio.size, stride) / rate, y=audio[::stride],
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
        preview = audio[:5 * rate]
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
