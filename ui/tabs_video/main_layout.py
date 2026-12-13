"""Master layout for the Streamlit Video Processing workspace."""

from __future__ import annotations

import hashlib
from pathlib import Path

import streamlit as st

from core.model_registry import ExecutionTier, ModelRegistry
from core.schema_inference import ExecutionStatus
from modules.image.color_engine import COLOR_GRADING_PRESETS
from modules.image.neural_restoration import MODEL_REGISTRY
from modules.video.artifacts import publish_video_artifacts, write_keyframe_thumbnails
from modules.video.color_engine_video import TemporalColorStabilizer
from modules.video.keyframe_extractor import (
    StagedVideoUpload, get_video_max_keyframes, open_video_source, stream_video_frames
)
from modules.video.pipeline_video import process_video_pipeline
from ui.tabs_video.custom_adjustments import render_custom_adjustments
from ui.tabs_video.tab_video_color import render_tab_video_color
from ui.tabs_video.tab_video_export import render_tab_video_export
from ui.tabs_video.tab_video_overview import render_tab_video_overview
from ui.tabs_video.tab_video_quality import render_tab_video_quality


def render_video_app(uploaded_file) -> None:
    """Mount video configuration and the 4 video processing tabs."""
    if uploaded_file is None:
        st.info("Upload an MP4, AVI, MOV, MKV, or WEBM video from the sidebar.")
        return

    if isinstance(uploaded_file, dict):
        source = uploaded_file.get("source", uploaded_file.get("bytes", b""))
        source_name = uploaded_file.get("filename") or uploaded_file.get("name") or "video.mp4"
        upload_id = uploaded_file.get("upload_id")
    else:
        source = uploaded_file
        source_name = getattr(source, "name", "video.mp4")
        upload_id = None
    upload_id = upload_id or getattr(source, "file_id", None)
    if upload_id is None:
        # Legacy byte dictionaries have no Streamlit upload ID. Hash the
        # buffer directly, never concatenate it or consume a readable stream.
        if isinstance(source, (bytes, bytearray, memoryview)) and memoryview(source).c_contiguous:
            upload_id = hashlib.sha256(source).hexdigest()
        else:
            upload_id = id(source)
    fingerprint = (source_name, upload_id)
    state = st.session_state
    changed = state.get("video_source_fingerprint") != fingerprint
    state["video_source_fingerprint"] = fingerprint

    c1, c4 = st.columns(2)
    stride = c1.number_input(
        "Frame Stride",
        min_value=1,
        max_value=60,
        value=5,
        step=1,
        key="video_stride",
        help=(
            "**What it does:** Samples every *N*-th video frame for keyframe analysis, blur diagnostics, and neural keyframe export.\n\n"
            "**When to lower (1–3):** Fast-moving action, brief micro-cuts, or short clips (<30s).\n\n"
            "**When to raise (10–30):** Sample a longer interval before reaching the memory or keyframe limit. Skipped frames are not analyzed. Full MP4 export still encodes every frame."
        ),
    )
    preset = c4.selectbox(
        "Color Preset",
        options=list(COLOR_GRADING_PRESETS),
        key="video_color_preset",
        help=(
            "**What it does:** Applies an ASC CDL filmic color grade across the entire MP4 and keyframe archive.\n\n"
            "**When to use Presets:** Stylizing raw footage (`Teal & Orange`, `Vintage Film`, `Cold Cyberpunk`).\n\n"
            "**When to use `Custom` (neutral):** Dataset preprocessing or documentary footage where only temporal white-balance stabilization should run without stylistic tinting."
        ),
    )

    sota_ready = (
        ModelRegistry.resolve_tier("real-esrgan") == ExecutionTier.SOTA_NEURAL
        or ModelRegistry.resolve_tier("nafnet") == ExecutionTier.SOTA_NEURAL
    )
    tier_options = [
        "⚡ Tier-1: Classical Fast (HSV + EMA + Optical Flow)",
        "🚀 Tier-2: SOTA Neural Keyframe Enhancement (ONNX)",
    ]
    t1, t2 = st.columns([1.4, 1.6])
    selected_tier_label = t1.radio(
        "Video Processing Tier",
        options=tier_options,
        index=1 if sota_ready else 0,
        horizontal=True,
        key="video_processing_tier",
        help=(
            "**What it does:** Chooses between fast classical video analysis (**Tier-1**) and neural ONNX keyframe enhancement (**Tier-2**) alongside temporal color stabilization.\n\n"
            "**When to use Tier-2:** Noisy, compressed, or soft footage where you want neural keyframe restoration in **EMA Color Grading** & **Frames (.zip)**.\n\n"
            "**When to use Tier-1:** High-FPS or long clips where speed matters and you only need scene cuts, blur triage, and full 1080p color stabilization."
        ),
    )
    processing_tier = "tier2" if selected_tier_label == tier_options[1] else "tier1"
    video_neural_models = [
        name for name in MODEL_REGISTRY
        if not MODEL_REGISTRY[name].get("fallback_only") and "DarkIR" not in name
    ]
    neural_model = t2.selectbox(
        "Neural Keyframe Model (Tier-2)",
        options=video_neural_models,
        index=(
            video_neural_models.index("Real-ESRGAN (4x Super-Res)")
            if "Real-ESRGAN (4x Super-Res)" in video_neural_models
            else 0
        ),
        disabled=(processing_tier != "tier2"),
        key="video_neural_model",
        help=(
            "**What it does:** Selects which ONNX deep-learning model restores sampled keyframes when **Tier-2** is active.\n\n"
            "- **Real-ESRGAN (Recommended for Video):** Lightweight (~4.8 MB), fastest warm inference (~20 ms/tile), great compression cleanup.\n"
            "- **NAFNet (1×):** Fine sensor denoising & mild blur cleanup without 4× texture synthesis.\n"
            "- **Restormer / SwinIR:** Heavy camera-shake deblurring & detailed textures (slower on CPU — use higher **Frame Stride**)."
        ),
    )

    custom = render_custom_adjustments(uploaded_file, preset=preset)

    st.caption("Run publishes the processed movie and sampled frames to the shared storage/out/ folder, replacing the previous pair.")
    run = st.button(
        "Run Video Analysis & Color Pipeline",
        type="primary",
        width="stretch",
        key="video_run_pipeline",
        help="Runs streamed keyframe extraction, HSV scene cuts, optical-flow blur triage, optional Tier-2 neural restoration, EMA color stabilization, and full 1080p MP4 encoding.",
    )
    if changed or run:
        for key in ("video_transform_result", "video_color_inspect_idx", "video_output_path", "video_zip_path",
                    "video_artifact_signatures", "video_export_error",
                    "video_custom_preview_frame", "video_custom_preview_error",
                    "video_keyframe_thumbnails", "video_keyframe_thumbnail_error"):
            state.pop(key, None)
    if run:
        try:
            with open_video_source(uploaded_file) as (path, name):
                # Stage an upload once for both decoders, preserving its original memory charge.
                analysis_source = path if isinstance(uploaded_file, (str, Path)) else StagedVideoUpload(path, name)
                with st.spinner("Analyzing keyframes and temporal color..."):
                    max_keyframes_extra = {}
                    _mk_value = int(custom["max_keyframes"])
                    if _mk_value != get_video_max_keyframes():
                        max_keyframes_extra = {"max_keyframes": _mk_value}
                    result = process_video_pipeline(
                        analysis_source, sample_every_n_frames=int(stride),
                        scene_cut_threshold=float(custom["scene_cut_threshold"]),
                        sharpness_threshold=float(custom["sharpness_threshold"]),
                        motion_threshold=float(custom["motion_threshold"]),
                        max_dimension=int(custom["max_dimension"]),
                        ema_alpha=float(custom["ema_alpha"]),
                        white_balance_method=custom["white_balance_method"],
                        apply_grading=bool(custom["apply_grading"]),
                        lift=custom["lift"],
                        gain=custom["gain"],
                        preset=preset,
                        exposure=float(custom["exposure"]), contrast=float(custom["contrast"]),
                        saturation=float(custom["saturation"]), temperature=float(custom["temperature"]),
                        tint=float(custom["tint"]), gamma=float(custom["gamma"]),
                        crf=int(custom["crf"]), output_scale=float(custom["output_scale"]),
                        output_fps=custom["output_fps"],
                        processing_tier=processing_tier, neural_model=neural_model,
                        dataset_version=source_name,
                        **max_keyframes_extra,
                    )
                state["video_transform_result"] = result
                if result.transformed_frames:
                    run_id = hashlib.sha256(
                        f"{source_name}|{upload_id}|{result.execution_time_ms}|"
                        f"{len(result.transformed_frames)}".encode("utf-8")
                    ).hexdigest()[:16]
                    try:
                        thumbnails = write_keyframe_thumbnails(result, run_id)
                    except Exception as exc:
                        state["video_keyframe_thumbnail_error"] = str(exc)
                    else:
                        result.metadata["keyframe_thumbnails"] = thumbnails
                        state["video_keyframe_thumbnails"] = thumbnails
                if result.status != ExecutionStatus.FAILED:
                    with st.spinner("Encoding the full 1080p MP4 and publishing the frame archive..."):
                        video, archive = publish_video_artifacts(path, result, source_name)
                    state.update(video_output_path=video, video_zip_path=archive,
                                 video_artifact_signatures=result.metadata["video_artifact_signatures"])
        except Exception as exc:
            state["video_export_error"] = f"No video deliverables were published for this run: {exc}"

    if state.get("video_export_error"):
        st.error(state["video_export_error"])
    result = state.get("video_transform_result")
    if result is None:
        st.info("Configure parameters above and click **Run Video Analysis & Color Pipeline**.")
        return
    if result.status == ExecutionStatus.FAILED:
        st.error(result.error_message or "Video processing failed.")
        return
    st.caption(result.module_result.metrics["coverage_summary"] + " Blur, scene and ZIP results describe these samples only.")
    if result.status == ExecutionStatus.PARTIAL:
        for issue in result.module_result.issues:
            st.warning(issue)
        if result.module_result.metrics["sampling_stop_reason"] in ("max_keyframes", "memory_budget"):
            st.caption("Increase Frame Stride to sample a longer interval with fewer frames.")

    tab_overview, tab_quality, tab_color, tab_export = st.tabs([
        "🎬 Keyframes & Scene Cuts",
        "🔍 Temporal Blur",
        "🎨 EMA Color Grading",
        "📤 Export Studio",
    ], default="📤 Export Studio")
    with tab_overview:
        render_tab_video_overview(result)
    with tab_quality:
        render_tab_video_quality(result)
    with tab_color:
        render_tab_video_color(result)
    with tab_export:
        render_tab_video_export(result, source_name)
