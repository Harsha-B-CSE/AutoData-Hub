"""Collapsible Custom Adjustments expander for the video workspace.

Values collected here are forwarded verbatim to
:func:`modules.video.pipeline_video.process_video_pipeline`, which in turn
passes them to ``TemporalColorStabilizer`` in
``modules.video.color_engine_video`` (and records CRF / scale / FPS in the
run metrics consumed by the streaming encoder).  The only frame ever held
for the live preview is a single downscaled keyframe, so the O(1)
streaming architecture of the full pipeline is untouched.
"""

from __future__ import annotations

from typing import Any

import cv2
import streamlit as st

from modules.video.color_engine_video import TemporalColorStabilizer
from modules.video.keyframe_extractor import stream_video_frames

PREVIEW_MAX_DIMENSION = 480
PREVIEW_FRAME_KEY = "video_custom_preview_frame"
PREVIEW_ERROR_KEY = "video_custom_preview_error"

# Fragment reruns keep slider/preview latency low without touching app.py or the
# sidebar. Fall back to a plain decorator when the runtime lacks fragments.
_safe_fragment = getattr(st, "fragment", lambda fn: fn)

CUSTOM_ADJUSTMENT_DEFAULTS: dict[str, Any] = {
    "video_custom_exposure": 0.0,
    "video_custom_contrast": 1.0,
    "video_custom_saturation": 1.0,
    "video_custom_temperature": 0.0,
    "video_custom_tint": 0.0,
    "video_custom_gamma": 1.0,
    "video_ema_alpha": 0.15,
    "video_scene_thresh": 0.65,
    "video_custom_crf": 18,
    "video_custom_output_scale": 1.0,
    "video_custom_output_fps": 0,
    "video_custom_apply_grading": True,
    "video_custom_lift": 0.0,
    "video_custom_gain": 1.0,
    "video_custom_white_balance_method": "gray_world",
    "video_custom_sharpness_threshold": 100.0,
    "video_custom_motion_threshold": 2.0,
    "video_custom_max_dimension": 1080,
    "video_custom_max_keyframes": 120,
}


def reset_custom_adjustments() -> None:
    """Reset every Custom Adjustments widget (``on_click`` callback-safe)."""
    for key, value in CUSTOM_ADJUSTMENT_DEFAULTS.items():
        st.session_state[key] = value
    st.session_state.pop(PREVIEW_FRAME_KEY, None)
    st.session_state.pop(PREVIEW_ERROR_KEY, None)


def get_custom_adjustments() -> dict[str, Any]:
    """Return current session values using pipeline parameter names."""
    state = st.session_state

    def _value(key: str) -> Any:
        return state.get(key, CUSTOM_ADJUSTMENT_DEFAULTS[key])

    target_fps = _value("video_custom_output_fps")
    return {
        "exposure": float(_value("video_custom_exposure")),
        "contrast": float(_value("video_custom_contrast")),
        "saturation": float(_value("video_custom_saturation")),
        "temperature": float(_value("video_custom_temperature")),
        "tint": float(_value("video_custom_tint")),
        "gamma": float(_value("video_custom_gamma")),
        "ema_alpha": float(_value("video_ema_alpha")),
        "scene_cut_threshold": float(_value("video_scene_thresh")),
        "crf": int(_value("video_custom_crf")),
        "output_scale": float(_value("video_custom_output_scale")),
        "output_fps": None if not target_fps else float(target_fps),
        "apply_grading": bool(_value("video_custom_apply_grading")),
        "lift": float(_value("video_custom_lift")),
        "gain": float(_value("video_custom_gain")),
        "white_balance_method": str(_value("video_custom_white_balance_method")),
        "sharpness_threshold": float(_value("video_custom_sharpness_threshold")),
        "motion_threshold": float(_value("video_custom_motion_threshold")),
        "max_dimension": int(_value("video_custom_max_dimension")),
        "max_keyframes": int(_value("video_custom_max_keyframes")),
    }


def apply_custom_adjustments(frame_bgr, adjustments: dict[str, Any], *, preset: str = "Custom"):
    """Apply tone adjustments to one frame via ``color_engine_video``.

    A fresh stabilizer is used, so the single preview frame matches the
    first frame of a full pipeline run with the same values.
    """
    preset_name = str(preset or "Custom")
    stabilizer = TemporalColorStabilizer(alpha=float(adjustments.get("ema_alpha", 0.15)))
    return stabilizer.step(
        frame_bgr,
        apply_grading=preset_name != "Custom",
        preset=preset_name,
        exposure=float(adjustments.get("exposure", 0.0)),
        contrast=float(adjustments.get("contrast", 1.0)),
        temperature=float(adjustments.get("temperature", 0.0)),
        tint=float(adjustments.get("tint", 0.0)),
        gamma=float(adjustments.get("gamma", 1.0)),
        saturation=float(adjustments.get("saturation", 1.0)),
    )


def fetch_preview_frame(video_source: Any, *, max_dimension: int = PREVIEW_MAX_DIMENSION):
    """Decode exactly one downscaled frame; never loads the whole video."""
    for extracted in stream_video_frames(
        video_source,
        sample_every_n_frames=1,
        max_frames=1,
        max_dimension=max_dimension,
    ):
        return extracted.image_bgr.copy()
    raise ValueError("No frame could be decoded for preview.")


def _bgr_to_rgb(image_bgr):
    if image_bgr.ndim == 2:
        return cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(image_bgr[:, :, :3], cv2.COLOR_BGR2RGB)


@_safe_fragment
def _render_custom_adjustments_body(
    video_source: Any,
    *,
    preset: str = "Custom",
) -> dict[str, Any]:
    """Render the collapsed expander and return the chosen adjustment values."""
    with st.expander("Custom Adjustments", expanded=False):
        st.caption(
            "Optional color/tone and export overrides. Values stream frame-by-frame "
            "through the pipeline; defaults reproduce the standard run."
        )
        color_col, export_col = st.columns(2)
        with color_col:
            st.markdown("**Grading & Tone**")
            st.checkbox(
                "Apply Grading", value=True,
                key="video_custom_apply_grading",
                help="Apply ASC CDL lift/gain grading (lift and gain below) in addition to tone controls (default on).",
            )
            st.slider(
                "Lift", -0.25, 0.25, 0.0, 0.01, format="%.2f",
                key="video_custom_lift",
                help="Per-channel black-point offset applied before grading (-0.25 to 0.25, default 0.0).",
            )
            st.slider(
                "Gamma", 0.5, 2.0, 1.0, 0.05, format="%.2f",
                key="video_custom_gamma",
                help="Gamma correction applied to the tone curve (0.5 to 2.0, default 1.0).",
            )
            st.slider(
                "Gain", 0.5, 1.5, 1.0, 0.05, format="%.2f",
                key="video_custom_gain",
                help="Per-channel gain multiplier applied after lift (0.5 to 1.5, default 1.0).",
            )
            st.slider(
                "Saturation", 0.0, 2.0, 1.0, 0.05, format="%.2f",
                key="video_custom_saturation",
                help="Saturation relative to luma (0 = grayscale, 1 = neutral, 2 = vivid).",
            )
            st.markdown("**Exposure & Color Balance**")
            st.slider(
                "Exposure / Brightness", -1.0, 1.0, 0.0, 0.05, format="%.2f",
                key="video_custom_exposure",
                help="Exposure in stops applied before white-balance gains (-1 to +1, default 0).",
            )
            st.slider(
                "Contrast", 0.5, 1.5, 1.0, 0.05, format="%.2f",
                key="video_custom_contrast",
                help="Contrast around mid-gray (0.5 to 1.5, default 1.0).",
            )
            st.slider(
                "Color Temperature", -1.0, 1.0, 0.0, 0.05, format="%.2f",
                key="video_custom_temperature",
                help="Negative cools (blue), positive warms (red); default 0.",
            )
            st.slider(
                "Tint", -1.0, 1.0, 0.0, 0.05, format="%.2f",
                key="video_custom_tint",
                help="Negative shifts green, positive shifts magenta; default 0.",
            )
        with export_col:
            st.markdown("**Temporal & White Balance**")
            st.selectbox(
                "White Balance Method", ["gray_world", "max_rgb", "none"], index=0,
                key="video_custom_white_balance_method",
                help="Gray-world balances channels to neutral gray; max_rgb scales by the brightest channel; none disables white balancing.",
            )
            st.slider(
                "Temporal White-Balance Smoothing (ema_alpha)", 0.01, 1.0, 0.15, 0.01, format="%.2f",
                key="video_ema_alpha",
                help="EMA alpha for white-balance gains (0.01 to 1.0, default 0.15). Lower is steadier; 1.0 disables smoothing.",
            )
            st.markdown("**Triage & Sampling Limits**")
            st.slider(
                "Sharpness Threshold", 10.0, 1000.0, 100.0, 10.0, format="%.0f",
                key="video_custom_sharpness_threshold",
                help="Laplacian variance below which a frame is treated as blurry (default 100.0).",
            )
            st.slider(
                "Motion Threshold", 0.1, 50.0, 2.0, 0.1, format="%.1f",
                key="video_custom_motion_threshold",
                help="Mean optical-flow magnitude above which blur is classified as motion blur (default 2.0 px).",
            )
            st.slider(
                "Max Dimension", 256, 4096, 1080, 32,
                key="video_custom_max_dimension",
                help="Longest edge the analysis/encode is scaled down to when larger than the source (default 1080).",
            )
            st.number_input(
                "Max Keyframes", 1, 10000, 120, 1,
                key="video_custom_max_keyframes",
                help="Upper bound on sampled keyframes for analysis (default 120).",
            )
            st.markdown("**Export**")
            st.slider(
                "Scene-Cut Reset Sensitivity", 0.30, 0.95, 0.65, 0.05, format="%.2f",
                key="video_scene_thresh",
                help="Histogram-correlation threshold below which EMA gains reset at a scene cut (0.30 to 0.95, default 0.65).",
            )
            st.slider(
                "Output Quality / CRF", 14, 28, 18, 1,
                key="video_custom_crf",
                help="H.264 CRF for the encoded MP4 (14 = near-lossless, 28 = smaller/softer, default 18).",
            )
            st.slider(
                "Output Scale", 0.25, 1.0, 1.0, 0.05, format="%.2f",
                key="video_custom_output_scale",
                help="Fraction of the 1080p encode canvas (0.25 to 1.0, default 1.0), forwarded to the streaming encoder.",
            )
            st.slider(
                "Target FPS (0 = source FPS)", 0, 120, 0, 1,
                key="video_custom_output_fps",
                help="Optional FPS cap for the encoded MP4 (0 preserves source FPS); forwarded as the encoder frame rate.",
            )

        st.button(
            "Reset Custom Adjustments",
            key="video_custom_reset",
            on_click=reset_custom_adjustments,
            help="Restore every slider above to its default value.",
        )

        st.divider()
        if st.button(
            "Preview on Single Keyframe",
            key="video_custom_preview",
            help="Decode one downscaled frame and preview the current adjustments without loading the whole video.",
        ):
            try:
                st.session_state[PREVIEW_FRAME_KEY] = fetch_preview_frame(video_source)
                st.session_state.pop(PREVIEW_ERROR_KEY, None)
            except Exception as exc:
                st.session_state[PREVIEW_ERROR_KEY] = f"Could not decode a preview frame: {exc}"
                st.session_state.pop(PREVIEW_FRAME_KEY, None)

        if st.session_state.get(PREVIEW_ERROR_KEY):
            st.error(st.session_state[PREVIEW_ERROR_KEY])
        preview_frame = st.session_state.get(PREVIEW_FRAME_KEY)
        if preview_frame is not None:
            adjustments = get_custom_adjustments()
            try:
                adjusted = apply_custom_adjustments(preview_frame, adjustments, preset=preset)
            except Exception as exc:
                st.error(f"Could not apply preview adjustments: {exc}")
            else:
                left, right = st.columns(2)
                left.markdown("**Original Keyframe**")
                left.image(_bgr_to_rgb(preview_frame), width="stretch")
                right.markdown("**Adjusted Preview**")
                right.image(_bgr_to_rgb(adjusted), width="stretch")
                st.caption("Single sampled frame (downscaled for preview); the full run streams every frame at encode resolution.")

    return get_custom_adjustments()


def render_custom_adjustments(video_source: Any, *, preset: str = "Custom") -> dict[str, Any]:
    """Render the fragment-isolated Custom Adjustments expander."""
    return _render_custom_adjustments_body(video_source, preset=preset)
