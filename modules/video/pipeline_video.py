"""Master video processing orchestrator returning standardized dataclass contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Dict, List

import numpy as np

from core.model_registry import ExecutionTier, ModelRegistry
from core.schema_inference import (
    ExecutionStatus,
    ModuleResult,
    TransformationAction,
    TransformResult,
)
from modules.image.color_engine import ColorTriplet
from modules.image.gpu_manager import get_cached_hardware_context
from modules.video.color_engine_video import (
    DEFAULT_EMA_ALPHA,
    TemporalColorStabilizer,
)
from modules.video.keyframe_extractor import (
    MAX_MEMORY_BUDGET_BYTES,
    extract_keyframes,
    get_video_memory_budget_bytes,
    get_video_max_keyframes,
    prefer_gpu,
)
from modules.video.scene_detector import (
    DEFAULT_SCENE_CUT_THRESHOLD,
    detect_scenes,
)
from modules.video.temporal_blur import analyze_video_blur


@dataclass
class VideoTransformResult(TransformResult):
    """Video-specialized TransformResult preserving standard core dataclass fields."""

    transformed_frames: List[np.ndarray] = field(default_factory=list)
    fps: float = 30.0
    execution_time_ms: float = 0.0
    module_result: ModuleResult | None = None


def process_video_pipeline(
    video_source: Any,
    *,
    sample_every_n_frames: int = 1,
    max_keyframes: int | None = None,
    max_dimension: int | None = 1080,
    memory_budget_bytes: int | None = None,
    scene_cut_threshold: float = DEFAULT_SCENE_CUT_THRESHOLD,
    sharpness_threshold: float = 100.0,
    motion_threshold: float = 2.0,
    ema_alpha: float = DEFAULT_EMA_ALPHA,
    white_balance_method: str = "gray_world",
    apply_grading: bool = False,
    lift: ColorTriplet = 0.0,
    gamma: ColorTriplet = 1.0,
    gain: ColorTriplet = 1.0,
    saturation: float = 1.0,
    preset: str = "Custom",
    processing_tier: str = "tier1",
    neural_model: str = "Real-ESRGAN (4x Super-Res)",
    dataset_version: str = "video_upload",
) -> VideoTransformResult:
    """Run streamed extraction, scene cuts, blur triage, and EMA color grading."""
    started = time.perf_counter()
    audit_log: List[str] = []
    actions: List[TransformationAction] = []

    if memory_budget_bytes is None:
        memory_budget_bytes = get_video_memory_budget_bytes()
    if max_keyframes is None:
        max_keyframes = get_video_max_keyframes()

    # GPU-primary Tier-2 routing: prefer CUDA when PREFER_GPU=true and a CUDA
    # device is available, bounded by the configured CUDA memory ceiling.
    hardware_ctx = get_cached_hardware_context()
    device_used = "cpu"
    cuda_available = bool(hardware_ctx.get("is_gpu"))
    gpu_primary = prefer_gpu() and cuda_available
    if gpu_primary:
        device_used = "cuda"
    budget_mib = round(memory_budget_bytes / (1024 * 1024), 1)

    try:
        requested_tier = str(processing_tier or "tier1").lower()
        native_scale = 0
        if requested_tier == "tier2":
            from modules.image.neural_restoration import MODEL_REGISTRY, run_neural_restoration

            native_scale = MODEL_REGISTRY[neural_model]["native_scale"]
        extracted = extract_keyframes(
            video_source,
            sample_every_n_frames=sample_every_n_frames,
            max_keyframes=max_keyframes,
            max_dimension=max_dimension,
            memory_budget_bytes=memory_budget_bytes,
            reserve_processing=True,
            neural_native_scale=native_scale,
        )
        decoded_at = time.perf_counter()
        keyframes = extracted["keyframes"]
        fps = float(extracted["fps"])
        audit_log.append(
            f"[VIDEO] Extracted {extracted['keyframe_count']} keyframes from "
            f"{extracted['source_name']} ({extracted['memory_mb']} MiB retained originals)."
        )
        reason = extracted["sampling_stop_reason"]
        coverage = extracted["coverage_ratio"]
        if coverage is None:
            coverage_summary = f"Analyzed {len(keyframes)} frames; total source length and coverage percentage are unknown."
        else:
            basis = "observed at EOF" if extracted["coverage_basis"] == "observed_eof" else "container estimate"
            coverage_summary = (f"Analyzed {len(keyframes)} of {extracted['coverage_total_frames']} source frames "
                                f"({coverage:.1%}; {basis}).")
        coverage_summary += f" Stride {sample_every_n_frames}; last sampled source frame {keyframes[-1].frame_index} (zero-based)."
        audit_log.append(f"[VIDEO] {coverage_summary}")
        issues = []
        if reason != "end_of_stream":
            why = {
                "memory_budget": "the working memory budget was reached",
                "max_keyframes": "the requested keyframe limit was reached",
                "early_end_of_stream": "the stream ended before the reported frame count",
                "decode_error": "the decoder could not retrieve the next sample",
            }[reason]
            issues.append(
                f"Partial sampling: {why}. Diagnostics and the frame archive cover only the "
                f"{len(keyframes)} sampled frames through source frame {keyframes[-1].frame_index}."
            )
            audit_log.extend(issues)
        actions.append(
            TransformationAction(
                step_id=1,
                module="video",
                action_type="streamed_keyframe_extraction",
                target_columns=[],
                parameters={
                    "sample_every_n_frames": int(sample_every_n_frames),
                    "keyframe_count": int(extracted["keyframe_count"]),
                    "max_keyframes": int(max_keyframes),
                    "memory_budget_bytes": extracted["memory_budget_bytes"],
                    "sampling_stop_reason": reason,
                },
            )
        )

        scene_info = detect_scenes(
            keyframes,
            fps=fps,
            correlation_threshold=scene_cut_threshold,
        )
        scenes_at = time.perf_counter()
        audit_log.append(
            f"[VIDEO] Detected {len(scene_info['scene_cuts'])} scene cuts "
            f"(d_corr < {scene_cut_threshold:.2f})."
        )
        actions.append(
            TransformationAction(
                step_id=2,
                module="video",
                action_type="hsv_pearson_scene_detection",
                target_columns=[],
                parameters={
                    "threshold": float(scene_cut_threshold),
                    "scene_cut_indices": list(scene_info["scene_cut_indices"]),
                },
            )
        )

        blur_info = analyze_video_blur(
            keyframes,
            sharpness_threshold=sharpness_threshold,
            motion_threshold=motion_threshold,
        )
        blur_at = time.perf_counter()
        audit_log.append(
            f"[VIDEO] Blur classification: {blur_info['sharp_frames']} sharp, "
            f"{blur_info['motion_blur_frames']} motion blur, "
            f"{blur_info['defocus_blur_frames']} defocus blur."
        )
        actions.append(
            TransformationAction(
                step_id=3,
                module="video",
                action_type="temporal_blur_classification",
                target_columns=[],
                parameters={
                    "sharpness_threshold": float(sharpness_threshold),
                    "motion_threshold": float(motion_threshold),
                    "motion_blur_frames": int(blur_info["motion_blur_frames"]),
                    "defocus_blur_frames": int(blur_info["defocus_blur_frames"]),
                },
            )
        )

        video_tier = ModelRegistry.resolve_tier("real-esrgan")
        neural_applied = False
        neural_runtime = "none"
        neural_fallback_reason = None
        neural_frames_enhanced = 0
        next_step_id = 4
        neural_seconds = 0.0
        restore = requested_tier == "tier2" and extracted["neural_workspace_bytes"] > 0
        if requested_tier == "tier2" and not restore:
            neural_fallback_reason = "neural_workspace_exceeds_budget"
        stabilizer = TemporalColorStabilizer(alpha=ema_alpha, method=white_balance_method)
        cuts = set(scene_info["scene_cut_indices"])
        outputs = []
        for kf in keyframes:
            frame = kf.image_bgr
            if restore:
                neural_start = time.perf_counter()
                neural_device = "cuda" if gpu_primary else "cpu"
                res = run_neural_restoration(
                    kf.image_bgr,
                    model_name=neural_model,
                    scale_factor=1,
                    device=neural_device,
                    execution_context=hardware_ctx if gpu_primary else None,
                )
                neural_seconds += time.perf_counter() - neural_start
                if res.get("neural_applied"):
                    neural_applied = True
                    neural_runtime = str(res.get("runtime", "onnxruntime"))
                    neural_frames_enhanced += 1
                    frame = res["image_bgr"]
                    if frame.shape != kf.image_bgr.shape or frame.dtype != np.uint8:
                        raise ValueError("Restored keyframe differs from its budgeted layout.")
                else:
                    neural_fallback_reason = str(
                        res.get("fallback_reason", "neural_unavailable")
                    )
                del res
            outputs.append(stabilizer.step(
                frame, is_scene_cut=kf.frame_index in cuts, apply_grading=apply_grading,
                lift=lift, gamma=gamma, gain=gain, saturation=saturation, preset=preset,
            ))
            del frame  # Do not retain a third sequence of neural intermediate frames.

        if requested_tier == "tier2":
            if neural_applied:
                audit_log.append(
                    f"[VIDEO] Tier-2 Neural enhancement ({neural_model}, runtime={neural_runtime}) "
                    f"restored {neural_frames_enhanced}/{len(keyframes)} keyframes."
                )
                actions.append(
                    TransformationAction(
                        step_id=next_step_id,
                        module="video",
                        action_type="neural_keyframe_restoration",
                        target_columns=[],
                        parameters={
                            "model_name": str(neural_model),
                            "runtime": neural_runtime,
                            "frames_enhanced": int(neural_frames_enhanced),
                        },
                    )
                )
                next_step_id += 1
            else:
                audit_log.append(
                    f"[VIDEO] Tier-2 Neural skipped ({neural_fallback_reason}); "
                    "continued with Tier-1 classical video pipeline."
                )
        audit_log.append(
            f"[VIDEO] Stabilized color balance via EMA (alpha={ema_alpha:.2f}, "
            f"method={white_balance_method}, preset={preset})."
        )
        actions.append(
            TransformationAction(
                step_id=next_step_id,
                module="video",
                action_type="ema_temporal_color_balance",
                target_columns=[],
                parameters={
                    "alpha": float(ema_alpha),
                    "method": str(white_balance_method),
                    "preset": str(preset),
                },
            )
        )

        engine_used = (
            "SOTA_Neural_Video"
            if neural_applied
            else "Tier1_Video_Classical"
        )
        finished = time.perf_counter()
        elapsed_ms = (finished - started) * 1000.0
        metrics: Dict[str, Any] = {
            "engine_used": engine_used,
            "device_used": device_used,
            "budget_mib": budget_mib,
            "execution_tier": (
                ExecutionTier.SOTA_NEURAL.value
                if neural_applied
                else ExecutionTier.CLASSICAL_FALLBACK.value
            ),
            "registry_tier": video_tier.value,
            "processing_tier": requested_tier,
            "neural_applied": bool(neural_applied),
            "neural_model": str(neural_model) if requested_tier == "tier2" else None,
            "neural_runtime": neural_runtime,
            "neural_frames_enhanced": int(neural_frames_enhanced),
            "neural_fallback_reason": neural_fallback_reason,
            "source_name": extracted["source_name"],
            "fps": fps,
            "width": extracted["width"],
            "height": extracted["height"],
            "analysis_width": extracted["analysis_width"],
            "analysis_height": extracted["analysis_height"],
            "keyframe_count": extracted["keyframe_count"],
            "sampled_frames": extracted["keyframe_count"],
            "sample_every_n_frames": int(sample_every_n_frames),
            "reported_frame_count": extracted["reported_frame_count"],
            "total_frames": extracted["coverage_total_frames"],
            "frames_scanned": extracted["frames_scanned"],
            "last_sampled_frame_index": keyframes[-1].frame_index,
            "sampling_stop_reason": reason,
            "sampling_complete": not issues,
            "coverage_total_frames": extracted["coverage_total_frames"],
            "coverage_basis": extracted["coverage_basis"],
            "coverage_ratio": extracted["coverage_ratio"],
            "coverage_summary": coverage_summary,
            "neural_workspace_bytes": extracted["neural_workspace_bytes"],
            "source_buffer_bytes": extracted["source_buffer_bytes"],
            "retained_original_bytes": extracted["memory_bytes"],
            "retained_output_bytes": sum(frame.nbytes for frame in outputs),
            "estimated_peak_bytes": extracted["estimated_peak_bytes"],
            "memory_mb": round(extracted["estimated_peak_bytes"] / (1024 * 1024), 3),
            "memory_budget_bytes": extracted["memory_budget_bytes"],
            "within_memory_budget": extracted["within_memory_budget"],
            "scene_cut_count": len(scene_info["scene_cuts"]),
            "scene_count": scene_info["scene_count"],
            "scene_cut_threshold": scene_info["threshold"],
            "scene_cut_indices": scene_info["scene_cut_indices"],
            "min_scene_correlation": scene_info["min_correlation"],
            "sharp_frames": blur_info["sharp_frames"],
            "motion_blur_frames": blur_info["motion_blur_frames"],
            "defocus_blur_frames": blur_info["defocus_blur_frames"],
            "mean_laplacian_variance": blur_info["mean_laplacian_variance"],
            "mean_flow_magnitude": blur_info["mean_flow_magnitude"],
            "ema_alpha": float(ema_alpha),
            "white_balance_method": stabilizer.method,
            "color_preset": str(preset),
            "apply_grading": bool(apply_grading),
            "lift": np.asarray(lift).tolist(),
            "gamma": np.asarray(gamma).tolist(),
            "gain": np.asarray(gain).tolist(),
            "saturation": float(saturation),
            "execution_time_ms": elapsed_ms,
            "stage_times_ms": {
                "stage_and_decode": (decoded_at - started) * 1000,
                "scene_detection": (scenes_at - decoded_at) * 1000,
                "blur_analysis": (blur_at - scenes_at) * 1000,
                "neural_restoration": neural_seconds * 1000,
                "color_balance": (finished - blur_at - neural_seconds) * 1000,
            },
        }
        artifacts: Dict[str, Any] = {
            "keyframes": keyframes,
            "scene_detection": scene_info,
            "blur_analysis": blur_info,
            "gain_history": stabilizer.gain_history,
        }
        status = ExecutionStatus.PARTIAL if issues else ExecutionStatus.SUCCESS
        module_result = ModuleResult(
            status=status,
            module_name="video_processing",
            dataset_version=dataset_version,
            metrics=metrics,
            artifacts=artifacts,
            issues=issues,
        )
        return VideoTransformResult(
            status=status,
            transformed_df=None,
            transformed_frames=outputs,
            fps=fps,
            applied_actions=actions,
            audit_log=audit_log,
            error_message=None,
            execution_time_ms=elapsed_ms,
            module_result=module_result,
            metadata={
                "metrics": metrics,
                "sampled_frames": extracted["keyframe_count"],
                "total_frames": extracted["coverage_total_frames"],
                "coverage_ratio": extracted["coverage_ratio"],
                "coverage_basis": extracted["coverage_basis"],
                "coverage_summary": coverage_summary,
                "scene_cuts": scene_info["scene_cuts"],
                "blur_summary": {
                    "sharp": blur_info["sharp_frames"],
                    "motion_blur": blur_info["motion_blur_frames"],
                    "defocus_blur": blur_info["defocus_blur_frames"],
                },
            },
        )
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        error_msg = f"Video processing failed: {exc}"
        module_result = ModuleResult.failure(
            module_name="video_processing",
            dataset_version=dataset_version,
            error_message=error_msg,
            metrics={"execution_time_ms": elapsed_ms},
        )
        return VideoTransformResult(
            status=ExecutionStatus.FAILED,
            transformed_df=None,
            transformed_frames=[],
            applied_actions=actions,
            audit_log=audit_log,
            error_message=error_msg,
            execution_time_ms=elapsed_ms,
            module_result=module_result,
            metadata={},
        )
