"""Temporal EMA color stabilization and filmic grading tab."""

from __future__ import annotations

import cv2
import streamlit as st

from ui.utils_ux import render_tab_guidance_header


def _bgr_to_rgb(image_bgr):
    if image_bgr.ndim == 2:
        return cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(image_bgr[:, :, :3], cv2.COLOR_BGR2RGB)


def render_tab_video_color(result) -> None:
    """Compare raw keyframes with EMA-stabilized and graded frames."""
    render_tab_guidance_header(
        title="Temporal Color Stabilization",
        objective="Correct white balance across shots without frame-to-frame flicker.",
        methodology=(
            "Exponential Moving Average (default alpha = 0.15) gain smoothing over sampled "
            "chromatic gains, reset on detected scene cuts, plus ASC CDL grading."
        ),
        deliverable="Temporally coherent color-graded frames ready for export.",
    )
    keyframes = result.module_result.artifacts["keyframes"]
    processed_frames = result.transformed_frames
    if not keyframes or not processed_frames:
        st.info("Run the video pipeline to inspect stabilized frames.")
        return

    metrics = result.module_result.metrics

    def _fmt(value) -> str:
        if isinstance(value, (list, tuple)):
            return "[" + ", ".join(f"{float(v):.2f}" for v in value) + "]"
        return f"{float(value):.2f}"

    st.caption(
        "Applied settings — "
        f"grading: {'on' if metrics.get('apply_grading') else 'off'}, "
        f"white balance: {metrics.get('white_balance_method')}, "
        f"EMA α: {metrics.get('ema_alpha'):.2f}, "
        f"preset: {metrics.get('color_preset')}, "
        f"lift: {_fmt(metrics.get('lift'))}, "
        f"gain: {_fmt(metrics.get('gain'))}, "
        f"gamma: {_fmt(metrics.get('gamma'))}, "
        f"saturation: {_fmt(metrics.get('saturation'))}"
    )

    if len(keyframes) > 1:
        frame_idx = st.slider(
            "Inspect Keyframe",
            min_value=0,
            max_value=len(keyframes) - 1,
            value=0,
            key="video_color_inspect_idx",
            help=(
                "**What it does:** Scrubs through sampled keyframes to compare the raw input frame side-by-side against the stabilized/restored output.\n\n"
                "**When to use:** Verify that scene cuts reset color gains cleanly without color bleed or over-saturation."
            ),
        )
    else:
        frame_idx = 0
    left, right = st.columns(2)
    left.markdown("**Raw Keyframe**")
    left.image(_bgr_to_rgb(keyframes[frame_idx].image_bgr), width="stretch")
    right.markdown("**EMA Stabilized & Graded**")
    right.image(_bgr_to_rgb(processed_frames[frame_idx]), width="stretch")
