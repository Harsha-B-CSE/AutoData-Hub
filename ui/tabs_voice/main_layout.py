"""Streamlit workspace for uploaded speech and completed microphone recordings."""

from __future__ import annotations

import streamlit as st

from modules.voice.audio_loader import load_audio_with_metadata
from ui.tabs_voice.common import audio_fingerprint
from ui.tabs_voice.tab_neural_enhancer import render_tab_neural_enhancer
from ui.tabs_voice.tab_telemetry import render_tab_telemetry
from ui.tabs_voice.tab_voice_export import render_tab_voice_export
from ui.utils_ux import render_tab_guidance_header


@st.cache_data(max_entries=4, ttl=1800, show_spinner=False)
def _cached_audio_summary(
    audio_file_hash: str,
    sample_rate: int,
    chunk_seconds: float,
) -> dict:
    """Cache the inexpensive source summary used by the header metrics."""
    del audio_file_hash, sample_rate, chunk_seconds
    loaded = st.session_state.get("voice_loaded_audio")
    if loaded is None:
        return {"duration_s": 0.0, "source_rate": 0, "source_channels": 0, "decoder": "—"}
    rate = loaded.sample_rate or 1
    return {
        "duration_s": round(float(loaded.waveform.size) / float(rate), 2),
        "source_rate": int(loaded.source_sample_rate),
        "source_channels": int(loaded.source_channels),
        "decoder": str(loaded.decoder).upper(),
    }


def _clear_voice_source() -> None:
    for key in ("voice_source_fingerprint", "voice_loaded_audio", "voice_transform_result", "voice_enhancement_error"):
        st.session_state.pop(key, None)


def render_voice_app(uploaded_file) -> None:
    recording = st.session_state.get("voice_input_source") == "microphone"
    source = uploaded_file
    if recording:
        render_tab_guidance_header(
            title="Microphone Recording",
            objective="Capture a speech clip for enhancement after recording stops.",
            methodology=(
                "Allow microphone access, record, then stop. The browser sends the completed WAV "
                "to the same 48 kHz file processor used for uploads. No audio is enhanced live."
            ),
            deliverable="A clip to preview, enhance, and download. Recording alone does not run the model.",
        )
        source = st.audio_input("Record a microphone clip", sample_rate=48_000, key="voice_recording")

    if source is None:
        _clear_voice_source()
        if recording:
            st.info("Stop the recording to preview your clip and run enhancement.")
        else:
            st.info("Upload a WAV, MP3, FLAC, OGG, or M4A file, or select Microphone recording in the sidebar.")
        return

    try:
        fingerprint = (recording, audio_fingerprint(source))
        if st.session_state.get("voice_source_fingerprint") != fingerprint:
            _clear_voice_source()
            loaded = load_audio_with_metadata(source, target_sr=48_000)
            if not loaded.waveform.size:
                raise ValueError("The clip contains no audio samples.")
            st.session_state["voice_loaded_audio"] = loaded
            st.session_state["voice_source_fingerprint"] = fingerprint
    except (TypeError, ValueError, OSError, RuntimeError) as exc:
        _clear_voice_source()
        st.error(f"Audio validation failed: {exc}")
        return

    loaded = st.session_state["voice_loaded_audio"]
    source_key = str(
        st.session_state.get("voice_source_fingerprint") or loaded.filename
    )
    summary = _cached_audio_summary(source_key, loaded.sample_rate, 5.0)
    duration, rate, channels, decoder = st.columns(4)
    duration.metric("Duration", f"{summary['duration_s']:.2f} s")
    rate.metric("Source Rate", f"{summary['source_rate'] / 1000:g} kHz")
    channels.metric("Source Channels", summary["source_channels"])
    decoder.metric("Decoder", summary["decoder"])

    enhance, telemetry, export = st.tabs(["🧠 Speech Enhancement", "🔍 Telemetry", "📄 Export Studio"])
    with enhance:
        result = render_tab_neural_enhancer(source, loaded)
    with telemetry:
        render_tab_telemetry(loaded, result)
    with export:
        render_tab_voice_export(result, loaded.filename)
