"""One explicit model run, followed by input/output listening."""

from __future__ import annotations

from typing import TYPE_CHECKING

import streamlit as st

from core.schema_inference import ExecutionStatus
from modules.voice.audio_loader import LoadedAudio
from ui.tabs_voice.common import player_wav
from ui.utils_ux import render_tab_guidance_header

if TYPE_CHECKING:
    from modules.voice.pipeline_voice import VoiceTransformResult


# Streamlit fragments isolate widget reruns. Fall back to a no-op decorator when
# older runtimes or unit-test mocks do not expose ``st.fragment``.
_safe_fragment = getattr(st, "fragment", lambda fn: fn)


def _rerun_full_app() -> None:
    """Force the export/telemetry tabs to refresh after a model run."""
    try:
        st.rerun(scope="app")
    except TypeError:  # Older Streamlit without scoped reruns.
        st.rerun()


@_safe_fragment
def _render_enhancer_controls(source, loaded: LoadedAudio) -> VoiceTransformResult | None:
    if st.button("Run Voice Enhancement", type="primary", width="stretch", key="voice_run_enhancement"):
        st.session_state.pop("voice_transform_result", None)
        st.session_state.pop("voice_enhancement_error", None)
        try:
            from modules.voice.pipeline_voice import enhance_voice

            with st.spinner("Enhancing the clip with MossFormer2_SE_48K..."):
                result = enhance_voice(source, dataset_version=loaded.filename)
            if result.status != ExecutionStatus.SUCCESS or result.transformed_audio is None or result.module_result is None:
                raise RuntimeError(result.error_message or "No completed enhancement was returned.")
        except Exception as exc:
            st.session_state["voice_enhancement_error"] = str(exc) or type(exc).__name__
        else:
            st.session_state["voice_transform_result"] = result
        # A fragment rerun would leave Export Studio stale; refresh the app once.
        _rerun_full_app()

    result = st.session_state.get("voice_transform_result")
    if error := st.session_state.get("voice_enhancement_error"):
        st.error(f"Voice enhancement failed: {error}")
    elif result is not None:
        metrics = result.module_result.metrics
        st.success(
            f"{metrics['model']} completed in {result.execution_time_ms / 1000:.2f} s "
            f"using {metrics['backend']} on {metrics['device']}."
        )

    before, after = st.columns(2)
    with before:
        st.markdown("#### Input preview")
        st.audio(player_wav(loaded.waveform, loaded.sample_rate), format="audio/wav")
        st.caption(f"Decoded mono at {loaded.sample_rate / 1000:g} kHz")
    with after:
        st.markdown("#### Enhanced output")
        if result is None:
            st.info("No enhanced audio is available for this clip.")
        else:
            st.audio(player_wav(result.transformed_audio, result.sample_rate), format="audio/wav")
            st.caption(f"Mastered mono at {result.sample_rate / 1000:g} kHz")
    return result


def render_tab_neural_enhancer(source, loaded: LoadedAudio) -> VoiceTransformResult | None:
    render_tab_guidance_header(
        title="Speech Enhancement",
        objective="Reduce background noise in a completed speech recording.",
        methodology=(
            "Run MossFormer2_SE_48K on the clip in mono at 48 kHz. After inference, the "
            "processor targets -16 LUFS with a -1 dBTP ceiling; peak protection takes priority."
        ),
        deliverable="Compare the input with the mastered result, then download it in Export Studio.",
    )
    st.caption(
        "MossFormer2_SE_48K runs only when you select Run Voice Enhancement. "
        "Provision its weights once with `python -m utils.setup_voice_models`."
    )
    return _render_enhancer_controls(source, loaded)
