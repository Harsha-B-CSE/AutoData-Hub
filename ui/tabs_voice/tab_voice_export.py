"""Encode the completed master without running enhancement or mastering again."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

import numpy as np
import streamlit as st

from core.lineage import PipelineManifest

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


def _voice_lineage_manifest(result: VoiceTransformResult, source_name: str = "") -> PipelineManifest:
    """PipelineManifest for this voice run: input hash, model, mastering, deltas."""

    metrics = {}
    if getattr(result, "module_result", None) is not None:
        metrics = dict(result.module_result.metrics or {})
    mastering = dict(metrics.get("mastering") or {})
    raw = dict(metrics.get("raw") or {})
    enhanced = dict(metrics.get("enhanced") or {})

    input_sha256 = str(metrics.get("input_sha256") or mastering.get("input_sha256") or "")
    if not input_sha256:
        try:
            fingerprint = st.session_state.get("voice_source_fingerprint")
        except Exception:
            fingerprint = None
        if isinstance(fingerprint, str) and len(fingerprint) == 64:
            input_sha256 = fingerprint
    if not input_sha256 and getattr(result, "transformed_audio", None) is not None:
        input_sha256 = hashlib.sha256(
            np.ascontiguousarray(result.transformed_audio, dtype=np.float32).tobytes()
        ).hexdigest()

    if raw.get("snr_db") is not None and enhanced.get("snr_db") is not None:
        snr_delta_db = float(enhanced["snr_db"]) - float(raw["snr_db"])
    elif mastering.get("snr_gain_db") is not None:
        snr_delta_db = float(mastering["snr_gain_db"])
    else:
        snr_delta_db = 0.0

    target_lufs = mastering.get("target_lufs", -16.0)
    true_peak_dbtp = mastering.get("target_true_peak_dbtp", -1.0)
    enable_vad_gate = bool(mastering.get("enable_vad_gate", True))
    snippet = (
        "from modules.voice.pipeline_voice import enhance_voice\n"
        "result = enhance_voice(audio, sample_rate, "
        f"target_lufs={target_lufs!r}, true_peak_dbtp={true_peak_dbtp!r}, "
        f"enable_vad_gate={enable_vad_gate!r})"
    )
    return PipelineManifest(
        modality="voice",
        input_sha256=input_sha256,
        parameters={
            "model": str(metrics.get("model") or "MossFormer2_SE_48K"),
            "target_lufs": target_lufs,
            "true_peak_dbtp": true_peak_dbtp,
            "enable_vad_gate": enable_vad_gate,
            "sample_rate": int(result.sample_rate) if getattr(result, "sample_rate", None) else None,
            "source_name": str(source_name or ""),
        },
        quality_delta={
            "snr_delta_db": snr_delta_db,
            "lufs_before": mastering.get("input_lufs", metrics.get("lufs_before", raw.get("lufs_est"))),
            "lufs_after": mastering.get("output_lufs", metrics.get("lufs_after", enhanced.get("lufs_est"))),
            "true_peak_dbtp": mastering.get("output_true_peak_dbtp"),
            "vad_speech_ratio": mastering.get("vad_speech_ratio"),
        },
        reproducible_snippet=snippet,
    )


def _render_voice_lineage_download(result: VoiceTransformResult, source_name: str) -> None:
    """One-click PipelineManifest (.json) lineage export for the active voice run."""

    try:
        manifest = _voice_lineage_manifest(result, source_name)
        quality = manifest.quality_delta
        st.caption(
            "Lineage quality delta — "
            f"SNR Δ {float(quality.get('snr_delta_db') or 0.0):+.2f} dB | "
            f"LUFS {quality.get('lufs_before')} → {quality.get('lufs_after')}"
        )
        st.download_button(
            "Download Voice Lineage (.json)",
            data=manifest.to_json().encode("utf-8"),
            file_name="voice_lineage_manifest.json",
            mime="application/json",
            width="stretch",
            key="voice_download_lineage",
        )
    except Exception as exc:
        st.warning(f"Voice lineage manifest unavailable: {exc}")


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
    _render_voice_lineage_download(result, source_name)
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
