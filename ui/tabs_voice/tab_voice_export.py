"""Encode the completed master without running enhancement or mastering again."""

from __future__ import annotations

from typing import TYPE_CHECKING

import streamlit as st

from modules.voice.audio_loader import (
    encode_flac_bytes,
    encode_mp3_bytes,
    encode_ogg_bytes,
    encode_wav_bytes,
    resample_audio,
)
from modules.voice.booster import apply_true_peak_limiter
from ui.tabs_voice.common import safe_export_stem
from ui.utils_ux import render_tab_guidance_header

if TYPE_CHECKING:
    from modules.voice.pipeline_voice import VoiceTransformResult


def render_tab_voice_export(result: VoiceTransformResult | None, source_name: str) -> None:
    render_tab_guidance_header(
        title="Voice Export Studio",
        objective="Download the enhanced track in the format your editor or player needs.",
        methodology=(
            "At 48 kHz the encoder receives the master directly. At another rate, the "
            "resampled audio is checked against the -1 dBTP ceiling before encoding. "
            "Lossy codecs can change the decoded peaks."
        ),
        deliverable="A mono WAV (16- or 24-bit PCM), FLAC, MP3, or OGG Vorbis file.",
    )
    if result is None:
        st.info("Run Voice Enhancement to create an export for this clip.")
        return

    format_column, rate_column = st.columns(2)
    output_format = format_column.selectbox(
        "Export format", ["WAV (16-bit PCM)", "WAV (24-bit PCM)", "FLAC", "MP3", "OGG Vorbis"],
        key="voice_export_format",
        help="Choose WAV or FLAC for editing, or MP3 or OGG for a smaller download.",
    )
    target_rate = rate_column.selectbox(
        "Target Sample Rate", [48_000, 44_100, 16_000],
        format_func=lambda rate: f"{rate / 1000:g} kHz",
        key="voice_export_sample_rate",
        help="Keep the native 48 kHz master unless you need a different delivery rate.",
    )
    audio = result.transformed_audio
    try:
        if target_rate != result.sample_rate:
            audio = resample_audio(audio, result.sample_rate, target_rate)
            audio = apply_true_peak_limiter(audio, target_rate, target_peak_dbfs=-1.0)
        if output_format.startswith("WAV"):
            bit_depth = 24 if "24-bit" in output_format else 16
            payload = encode_wav_bytes(audio, target_rate, bit_depth=bit_depth)
            extension, mime = "wav", "audio/wav"
        elif output_format == "FLAC":
            payload = encode_flac_bytes(audio, target_rate)
            extension, mime = "flac", "audio/flac"
        elif output_format == "MP3":
            bitrate = 160_000 if target_rate == 16_000 else 320_000
            payload = encode_mp3_bytes(audio, target_rate, bit_rate=bitrate)
            extension, mime = "mp3", "audio/mpeg"
        else:
            payload = encode_ogg_bytes(audio, target_rate)
            extension, mime = "ogg", "audio/ogg"
    except (OSError, RuntimeError, ValueError) as exc:
        st.error(f"Export failed: {exc}")
        return

    st.caption(f"{target_rate:,} Hz · {output_format} · {len(payload) / 1024:.1f} KiB")
    st.download_button(
        "Download Enhanced Audio", data=payload, mime=mime,
        file_name=f"{safe_export_stem(source_name)}_enhanced.{extension}",
        key="voice_download_audio", width="stretch", on_click="ignore",
    )
