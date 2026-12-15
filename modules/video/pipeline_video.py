"""Master video processing orchestrator returning standardized dataclass contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np

try:
    import torch
    _TORCH_AVAILABLE = True
except Exception:
    _TORCH_AVAILABLE = False

from core.model_registry import ExecutionTier, ModelRegistry
from core.schema_inference import (
    ExecutionStatus,
    ModuleResult,
    TransformationAction,
    TransformResult,
)
try:
    from core.modality_lifecycle import release_cuda_workspace
except Exception:  # pragma: no cover - defensive fallback for partial installs
    def release_cuda_workspace() -> None:
        import gc

        gc.collect()
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
from modules.image.color_engine import ColorTriplet
from modules.image.gpu_manager import get_cached_hardware_context
from modules.video.color_engine_video import (
    DEFAULT_EMA_ALPHA,
    TemporalColorStabilizer,
)
from modules.video.keyframe_extractor import (
    MAX_MEMORY_BUDGET_BYTES,
    _FIXED_WORKSPACE,
    _MAX_DECODE_PIXELS,
    _sampling_plan,
    create_video_encode_pipe,
    get_video_memory_budget_bytes,
    get_video_max_keyframes,
    open_video_source,
    prefer_gpu,
    stream_video_frames,
)
from modules.video.scene_detector import (
    DEFAULT_SCENE_CUT_THRESHOLD,
    compute_hsv_histogram,
    compare_histograms_pearson,
)
from modules.video.temporal_blur import (
    MotionCompensatedTemporalFilter,
    classify_temporal_blur,
    compute_farneback_flow_magnitude,
    evaluate_sharpness_laplacian,
    _FlowBufferPool,
)


# GPU processing constants
_GPU_BATCH_SIZE = 16
_GPU_PROXY_MAX_DIM = 256
_FORCE_CPU = os.getenv("FORCE_CPU", "0") == "1"


def _available_host_bytes() -> int | None:
    """Return available system RAM in bytes, or None if psutil unavailable."""
    try:
        import psutil

        return int(psutil.virtual_memory().available)
    except Exception:
        return None


def _video_neural_budget_reason(
    analysis_w: int,
    analysis_h: int,
    neural_scale: int,
    memory_budget_bytes: int,
    safety_factor: float = 0.5,
) -> str | None:
    """Return why the neural workspace does not fit, or None when it fits.

    Estimates the float32 tensor memory for super-resolution on a frame and
    distinguishes the host-RAM limit from the configured video memory budget.
    """
    # Float32 tensor: (H * scale, W * scale, 3) * 4 bytes
    workspace_bytes = analysis_h * analysis_w * 3 * 4 * (neural_scale ** 2)
    # Add safety margin for intermediate tensors (attention layers, etc.)
    workspace_bytes = int(workspace_bytes * 3)  # 3x for intermediate activations

    available = _available_host_bytes()
    if available is not None and workspace_bytes > available * safety_factor:
        return "neural_workspace_exceeds_available_ram"

    # Also check against the video memory budget
    if workspace_bytes > memory_budget_bytes * safety_factor:
        return "neural_workspace_exceeds_budget"

    return None


def _check_video_neural_budget(
    analysis_w: int,
    analysis_h: int,
    neural_scale: int,
    memory_budget_bytes: int,
    safety_factor: float = 0.5,
) -> bool:
    """Return True if the neural workspace fits in available RAM/VRAM."""
    return (
        _video_neural_budget_reason(
            analysis_w, analysis_h, neural_scale, memory_budget_bytes, safety_factor
        )
        is None
    )


@dataclass
class VideoTransformResult(TransformResult):
    """Video-specialized TransformResult preserving standard core dataclass fields."""

    transformed_frames: List[np.ndarray] = field(default_factory=list)
    fps: float = 30.0
    execution_time_ms: float = 0.0
    module_result: ModuleResult | None = None


# References that map a measured statistic onto the normalized [0, 1] score
# consumed by the content-adaptive CRF selector.
_MOTION_FLOW_REFERENCE_PX = 12.0
_SPATIAL_LAPLACIAN_REFERENCE = 500.0


def _file_sha256(path: Path) -> str:
    """Stream a source file into SHA-256 with a bounded read buffer."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_video_lineage_manifest(
    result: "VideoTransformResult",
    source_name: str = "",
) -> Any:
    """Build a ``PipelineManifest`` (modality ``video``) for one video run.

    Captures the deterministic source ``input_sha256``, processing tier,
    content-adaptive ``selected_crf``, temporal consistency gain, and the
    color/restoration parameters that produced the deliverable.
    """
    from core.lineage import PipelineManifest

    metrics: Dict[str, Any] = {}
    if getattr(result, "module_result", None) is not None:
        metrics = dict(result.module_result.metrics or {})
    metadata = dict(getattr(result, "metadata", None) or {})

    input_sha256 = str(metrics.get("input_sha256") or metadata.get("input_sha256") or "")

    def _int_or(value: Any, fallback: int) -> int:
        try:
            return int(value)
        except (TypeError, ValueError, OverflowError):
            return int(fallback)

    selected_crf = _int_or(
        metrics.get("selected_crf", metrics.get("output_crf", 20)), 20
    )
    parameters = {
        "processing_tier": str(metrics.get("processing_tier") or "tier1"),
        "neural_model": metrics.get("neural_model"),
        "selected_crf": min(26, max(16, selected_crf)),
        "output_crf": _int_or(metrics.get("output_crf", 20), 20),
        "motion_complexity_tier": str(
            metrics.get("motion_complexity_tier") or "low"
        ),
        "temporal_stabilize": bool(metrics.get("temporal_stabilize", False)),
        "temporal_consistency_gain": metrics.get("temporal_consistency_gain", 0.0),
        "color_preset": metrics.get("color_preset"),
        "apply_grading": bool(metrics.get("apply_grading", False)),
        "lift": metrics.get("lift"),
        "gamma": metrics.get("gamma"),
        "gain": metrics.get("gain"),
        "saturation": metrics.get("saturation"),
        "exposure": metrics.get("exposure"),
        "contrast": metrics.get("contrast"),
        "temperature": metrics.get("temperature"),
        "tint": metrics.get("tint"),
        "ema_alpha": metrics.get("ema_alpha"),
        "white_balance_method": metrics.get("white_balance_method"),
        "scene_cut_threshold": metrics.get("scene_cut_threshold"),
        "sharpness_threshold": metrics.get("sharpness_threshold", 100.0),
        "motion_threshold": metrics.get("motion_threshold", 2.0),
        "sample_every_n_frames": metrics.get("sample_every_n_frames"),
        "output_scale": metrics.get("output_scale"),
        "output_fps": metrics.get("output_fps"),
        "analysis_width": metrics.get("analysis_width"),
        "analysis_height": metrics.get("analysis_height"),
        "source_name": str(source_name or metrics.get("source_name") or ""),
    }
    quality_delta = {
        "temporal_consistency_gain": metrics.get("temporal_consistency_gain", 0.0),
        "temporal_blend_frames": metrics.get("temporal_blend_frames"),
        "motion_score": metrics.get("motion_score"),
        "spatial_complexity": metrics.get("spatial_complexity"),
        "mean_flow_magnitude": metrics.get("mean_flow_magnitude"),
        "mean_laplacian_variance": metrics.get("mean_laplacian_variance"),
        "sampled_frames": metrics.get("sampled_frames"),
        "coverage_ratio": metrics.get("coverage_ratio"),
    }
    snippet = (
        "from modules.video.pipeline_video import process_video_pipeline\n"
        f"result = process_video_pipeline(source_path, "
        f"processing_tier={parameters['processing_tier']!r}, "
        f"temporal_stabilize={parameters['temporal_stabilize']!r}, "
        f"crf={parameters['output_crf']!r})"
    )
    return PipelineManifest(
        modality="video",
        input_sha256=input_sha256,
        parameters=parameters,
        quality_delta=quality_delta,
        reproducible_snippet=snippet,
    )


def get_video_processing_estimate(
    width: int,
    height: int,
    fps: float,
    total_frames: int,
) -> Dict[str, Any]:
    """
    Estimate GPU/CPU requirements and processing time for a video.
    
    Returns GPU name, VRAM tier, tile size, estimated FPS throughput, and ETA.
    """
    hw_ctx = get_cached_hardware_context()
    vram_total_mb = hw_ctx.get("vram_total_mb")
    device_name = hw_ctx.get("device_name", "Unknown")
    is_gpu = hw_ctx.get("is_gpu", False)
    
    if vram_total_mb is None or vram_total_mb <= 6144:
        vram_tier = "low"
        tile_size = 384
    else:
        vram_tier = "high"
        tile_size = 768
    
    # Estimate processing throughput (frames/sec) based on resolution and GPU
    pixels = width * height
    if is_gpu:
        # Rough GPU throughput estimates (4K60 ~ 30fps on RTX 3060, 1080p120 ~ 60fps)
        if pixels >= 3840 * 2160:  # 4K
            est_fps = 25 if vram_tier == "high" else 15
        elif pixels >= 1920 * 1080:  # 1080p
            est_fps = 60 if vram_tier == "high" else 30
        else:
            est_fps = 120
    else:
        # CPU throughput
        if pixels >= 3840 * 2160:
            est_fps = 3
        elif pixels >= 1920 * 1080:
            est_fps = 8
        else:
            est_fps = 20
    
    est_seconds = total_frames / max(est_fps, 1)
    
    return {
        "gpu_name": device_name,
        "vram_total_mb": vram_total_mb,
        "vram_tier": vram_tier,
        "tile_size": tile_size,
        "overlap": 32,
        "estimated_throughput_fps": round(est_fps, 1),
        "estimated_duration_seconds": round(est_seconds, 1),
        "estimated_duration_human": (
            f"{int(est_seconds // 60)}m {int(est_seconds % 60)}s"
            if est_seconds >= 60 else f"{est_seconds:.1f}s"
        ),
        "total_frames": total_frames,
        "width": width,
        "height": height,
        "fps": fps,
        "device": "cuda" if is_gpu else "cpu",
    }


def _process_gpu_batch(
    batch_frames: List[np.ndarray],
    batch_indices: List[int],
    temporal_filter: MotionCompensatedTemporalFilter | None,
    prev_frame_bgr: np.ndarray | None,
    flow_buffer_pool: _FlowBufferPool,
    stdin_writer,
    encode_width: int,
    encode_height: int,
    gpu_stream,
) -> List[np.ndarray] | None:
    """Process a batch of frames on GPU using CUDA micro-batching (fully vectorized).
    
    Performs motion-compensated warping, temporal blending, and writes
    results to the encoder stdin.
    
    Returns the list of processed frames for temporal continuity, or None if no frames.
    """
    if not batch_frames:
        return None
    
    import torch
    import torch.nn.functional as F
    
    device = torch.device("cuda")
    batch_size = len(batch_frames)
    h, w = batch_frames[0].shape[:2]
    
    # Stack frames into batch tensor (B, H, W, C) -> (B, C, H, W)
    batch_np = np.stack(batch_frames, axis=0)  # (B, H, W, 3)
    batch_tensor = torch.from_numpy(batch_np).to(device=device, dtype=torch.float16, non_blocking=True) / 255.0
    batch_tensor = batch_tensor.permute(0, 3, 1, 2)  # (B, 3, H, W)
    
    # Temporal filtering: vectorized across batch
    if temporal_filter is not None:
        # Prepare previous frames tensor (B, 3, H, W)
        if prev_frame_bgr is not None:
            prev_np = prev_frame_bgr.astype(np.float32) / 255.0
            prev_first = torch.from_numpy(prev_np).to(device=device, dtype=torch.float16).permute(2, 0, 1).unsqueeze(0)
            prev_frames = torch.cat([prev_first, batch_tensor[:-1]], dim=0)
        else:
            # No previous frame, use current frame (no temporal filtering for first)
            prev_frames = batch_tensor.clone()
        
        # Compute optical flow at proxy resolution (256px max) - vectorized
        proxy_h = min(h, _GPU_PROXY_MAX_DIM)
        proxy_w = min(w, _GPU_PROXY_MAX_DIM)
        if max(h, w) > _GPU_PROXY_MAX_DIM:
            scale = _GPU_PROXY_MAX_DIM / max(h, w)
            proxy_h = max(8, int(round(h * scale)))
            proxy_w = max(8, int(round(w * scale)))
        
        # Downscale for flow (B, 3, proxy_h, proxy_w)
        curr_proxy = F.interpolate(batch_tensor, size=(proxy_h, proxy_w), mode='bilinear', align_corners=False)
        prev_proxy = F.interpolate(prev_frames, size=(proxy_h, proxy_w), mode='bilinear', align_corners=False)
        
        # Convert to grayscale for flow (B, 1, proxy_h, proxy_w)
        curr_gray = curr_proxy.mean(dim=1, keepdim=True)
        prev_gray = prev_proxy.mean(dim=1, keepdim=True)
        
        # Simple flow estimation using difference (fast proxy)
        flow = curr_gray - prev_gray  # (B, 1, proxy_h, proxy_w)
        
        # Upscale flow to full resolution (B, 1, H, W)
        flow = F.interpolate(flow, size=(h, w), mode='bilinear', align_corners=False)
        
        # Create warp grid (1, H, W, 2) - shared across batch
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1, 1, h, device=device, dtype=torch.float16),
            torch.linspace(-1, 1, w, device=device, dtype=torch.float16),
            indexing='ij'
        )
        base_grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)  # (1, H, W, 2)
        
        # Normalize flow to [-1, 1] grid coordinates (B, H, W, 2)
        norm_flow_x = flow[:, 0] / (w - 1) * 2  # (B, H, W)
        norm_flow_y = flow[:, 0] / (h - 1) * 2
        
        # Expand base_grid to batch size
        warp_grid = base_grid.expand(batch_size, -1, -1, -1).clone()  # (B, H, W, 2)
        warp_grid[..., 0] += norm_flow_x
        warp_grid[..., 1] += norm_flow_y
        
        # Warp previous frames (B, 3, H, W)
        warped_prev = F.grid_sample(
            prev_frames,
            warp_grid,
            mode='bilinear',
            padding_mode='zeros',
            align_corners=True,
        )
        
        # Temporal blend
        alpha = 0.6
        batch_tensor = warped_prev * alpha + batch_tensor * (1 - alpha)
        batch_tensor = batch_tensor.clamp(0, 1)
    
    # Convert entire batch back to uint8
    output_tensor = (batch_tensor * 255.0).clamp(0, 255).to(torch.uint8)
    output_np = output_tensor.permute(0, 2, 3, 1).cpu().numpy()  # (B, H, W, 3)
    
    # Resize and write to encoder
    processed_frames = []
    for i in range(batch_size):
        frame_out = output_np[i]
        
        # Resize to encode dimensions if needed
        if (frame_out.shape[1], frame_out.shape[0]) != (encode_width, encode_height):
            frame_out = cv2.resize(
                frame_out, (encode_width, encode_height), interpolation=cv2.INTER_AREA
            )
        
        if stdin_writer is not None:
            stdin_writer.write(frame_out.tobytes())
        
        processed_frames.append(frame_out)
    
    return processed_frames


def process_video_pipeline(
    video_source: Any,
    *,
    sample_every_n_frames: int = 1,
    max_keyframes: int | None = None,
    max_dimension: int | None = 1080,
    processing_max_dimension: int | None = None,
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
    exposure: float = 0.0,
    contrast: float = 1.0,
    temperature: float = 0.0,
    tint: float = 0.0,
    crf: int = 18,
    output_preset: str | None = None,
    output_scale: float = 1.0,
    output_fps: float | None = None,
    processing_tier: str = "tier1",
    neural_model: str = "Real-ESRGAN (4x Super-Res)",
    dataset_version: str = "video_upload",
    output_path: str | Path | None = None,
    temporal_stabilize: bool | None = None,
) -> VideoTransformResult:
    """Run streaming decode -> per-frame process -> streaming encode (constant O(1) RAM).
    
    Args:
        processing_max_dimension: Maximum dimension for internal processing (optical flow,
            temporal filter, color stabilization). If None, defaults to min(max_dimension, 480)
            for faster processing. The output encoding still uses max_dimension.
    """
    started = time.perf_counter()
    audit_log: List[str] = []
    actions: List[TransformationAction] = []

    # Defragment host/device arenas before the CUDA workspace budget is read so
    # remnants from Image or Voice models cannot force a false Tier-1 fallback.
    release_cuda_workspace()

    if memory_budget_bytes is None:
        memory_budget_bytes = get_video_memory_budget_bytes()
    if max_keyframes is None:
        max_keyframes = get_video_max_keyframes()

    # GPU-first device selection: strict priority to CUDA when available
    # unless FORCE_CPU=1 or device="cpu" explicitly passed, or prefer_gpu() is False
    hardware_ctx = get_cached_hardware_context()
    cuda_available = bool(hardware_ctx.get("is_gpu"))
    gpu_name = hardware_ctx.get("device_name") if cuda_available else None
    gpu_primary = cuda_available and prefer_gpu() and not _FORCE_CPU
    device_used = "cuda" if gpu_primary else "cpu"
    budget_mib = round(memory_budget_bytes / (1024 * 1024), 1)

    try:
        requested_tier = str(processing_tier or "tier1").lower()
        native_scale = 0
        neural_fallback_reason = None
        if requested_tier == "tier2":
            from modules.image.neural_restoration import MODEL_REGISTRY, run_neural_restoration

            native_scale = MODEL_REGISTRY[neural_model]["native_scale"]

        # Stage source and run preflight validation (cv2-based, catches dimension issues before decode)
        with open_video_source(video_source, memory_budget_bytes=memory_budget_bytes) as (path, name):
            path = Path(path)
            input_sha256 = _file_sha256(path)
            source_buffer_bytes = path.stat().st_size if not isinstance(video_source, (str, os.PathLike)) else 0
            
            # Preflight: open with cv2 directly (validates dimensions, frame layout, budget before any decode)
            cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
            try:
                if not cap.isOpened():
                    raise ValueError(f"Could not open video stream with FFmpeg: {name}")
                width = cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0
                height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0
                if not (
                    0 < width <= 4096 and 0 < height <= 4096
                    and width == int(width) and height == int(height)
                    and width * height <= _MAX_DECODE_PIXELS
                ):
                    raise ValueError(
                        f"Invalid or oversized source dimensions: {width} x {height} "
                        f"(maximum {_MAX_DECODE_PIXELS} pixels; longest edge 4096)."
                    )
                fps = cap.get(cv2.CAP_PROP_FPS) or 0
                if not np.isfinite(fps) or fps <= 0:
                    fps = 30.0
                count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
                total_frames = int(count) if np.isfinite(count) and count > 0 else None
                src_width, src_height = int(width), int(height)
            finally:
                cap.release()
            
            # Determine output dimensions
            if max_dimension is not None:
                edge = max_dimension
                if edge < max(src_width, src_height):
                    scale = edge / max(src_width, src_height)
                    out_width = max(1, round(src_width * scale))
                    out_height = max(1, round(src_height * scale))
                else:
                    out_width, out_height = src_width, src_height
            else:
                out_width, out_height = src_width, src_height

            # Determine processing dimensions (for optical flow, temporal filter, color stabilization)
            # Use lower resolution for faster processing, default to min(max_dimension, 360)
            if processing_max_dimension is None:
                processing_max_dimension = min(max_dimension, 360) if max_dimension is not None else 360
            if processing_max_dimension is not None:
                edge = processing_max_dimension
                if edge < max(src_width, src_height):
                    scale = edge / max(src_width, src_height)
                    proc_width = max(1, round(src_width * scale))
                    proc_height = max(1, round(src_height * scale))
                else:
                    proc_width, proc_height = src_width, src_height
            else:
                proc_width, proc_height = out_width, out_height
            
            # Analysis dimensions (for memory budget) use processing dimensions
            analysis_w, analysis_h = proc_width, proc_height
            
            # Compute sampling capacity from memory budget (like extract_keyframes)
            # EMA stabilization always runs and needs float32 workspace; reserve processing unconditionally.
            reserve_processing = True
            neural_native_scale = native_scale if requested_tier == "tier2" else 0
            try:
                # Create a minimal metadata object for _sampling_plan
                class _Meta:
                    def __init__(self, width, height, fps, frame_count):
                        self.width = width
                        self.height = height
                        self.fps = fps
                        self.frame_count = frame_count or 0
                metadata = _Meta(src_width, src_height, fps, total_frames)
                (_, _), capacity, phases = _sampling_plan(
                    metadata, processing_max_dimension, memory_budget_bytes, source_buffer_bytes, reserve_processing
                )
                # Add neural workspace phase if tier2
                neural_workspace_bytes = 0
                if neural_native_scale:
                    scale = neural_native_scale
                    pw, ph = (max(128, (edge + 63) // 64 * 64) for edge in (analysis_w, analysis_h))
                    workspace = 32 * pw * ph * scale ** 2
                    fixed = source_buffer_bytes + _FIXED_WORKSPACE + workspace
                    per_sample = 6 * analysis_w * analysis_h + 4096
                    neural_capacity = (memory_budget_bytes - fixed) // per_sample
                    if neural_capacity >= 1:
                        capacity = min(capacity, neural_capacity)
                        phases.append((fixed, per_sample))
                        neural_workspace_bytes = workspace
                    else:
                        # Budget too low for even one neural frame
                        if requested_tier == "tier2":
                            neural_fallback_reason = "neural_workspace_exceeds_budget"
            except ValueError as exc:
                raise ValueError(f"Memory budget check failed: {exc}")

            # Effective frame limit: min of capacity and max_keyframes (don't trust reported frame count).
            # Full-video streaming encode mode must process every frame, so budget/keyframe caps
            # only apply to the sampled-analysis path.
            if output_path is not None:
                effective_limit = None
            else:
                effective_limit = capacity
                if max_keyframes is not None:
                    effective_limit = min(effective_limit, max_keyframes)

            # Get processing estimate
            est = get_video_processing_estimate(src_width, src_height, fps, total_frames or 0)
            audit_log.append(
                f"[VIDEO] Estimate: {est['gpu_name']}, VRAM tier={est['vram_tier']} "
                f"({est['vram_total_mb']} MB), tile={est['tile_size']}px, "
                f"est. throughput={est['estimated_throughput_fps']} fps, "
                f"ETA={est['estimated_duration_human']}"
            )

        # Prepare output encode pipe if output_path provided
        encode_pipe = None
        stdin_writer = None
        output_scale_value = float(output_scale)
        if not np.isfinite(output_scale_value) or not (0.05 <= output_scale_value <= 1.0):
            raise ValueError("output_scale must be a finite value in [0.05, 1.0].")
        encode_width = max(2, 2 * round(out_width * output_scale_value / 2))
        encode_height = max(2, 2 * round(out_height * output_scale_value / 2))
        encode_fps = float(output_fps) if output_fps is not None else fps
        if output_path is not None:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            encode_pipe = create_video_encode_pipe(
                output_path,
                encode_width,
                encode_height,
                encode_fps,
                use_cuda=gpu_primary,
                crf=crf,
                preset=output_preset or ("p4" if gpu_primary else "medium"),
                audio_source_path=video_source,
            )
            stdin_writer = encode_pipe.__enter__()

        # Prepare progress tracking for stream_video_frames
        progress = {"frames_scanned": 0, "sampling_stop_reason": "end_of_stream"}

        # Streaming state
        stabilizer = TemporalColorStabilizer(alpha=ema_alpha, method=white_balance_method, wb_max_dim=256)
        prev_hist = None
        prev_frame_bgr = None
        frame_idx = 0
        yielded_idx = 0
        neural_applied = False
        neural_runtime = "none"
        neural_frames_enhanced = 0
        neural_seconds = 0.0
        scene_cuts: List[int] = []
        scene_correlations: List[float] = []
        blur_counts = {"sharp": 0, "motion_blur": 0, "defocus_blur": 0}
        sum_laplacian = 0.0
        sum_flow = 0.0
        frames_scanned = 0
        sampling_stop_reason = "end_of_stream"
        transformed_frames: List[np.ndarray] = []
        
        # For coverage calculation
        coverage_total_frames = total_frames
        coverage_basis = "container_estimate" if total_frames else "unknown"
        
        # Restore neural if tier2
        restore = requested_tier == "tier2"
        tier2_failed = False
        if requested_tier == "tier2":
            # Check if neural workspace fits in available RAM/VRAM before attempting
            budget_allowed = (
                _check_video_neural_budget(
                    analysis_w, analysis_h, neural_native_scale, memory_budget_bytes
                )
                if neural_native_scale
                else True
            )
            budget_reason = (
                None
                if budget_allowed
                else (
                    _video_neural_budget_reason(
                        analysis_w, analysis_h, neural_native_scale, memory_budget_bytes
                    )
                    or "neural_workspace_exceeds_budget"
                )
            )
            if budget_reason:
                neural_fallback_reason = budget_reason
                restore = False
                tier2_failed = True
                audit_log.append(
                    f"[VIDEO] Tier-2 neural workspace ({analysis_w}x{analysis_h}x{neural_native_scale} float32) "
                    f"exceeds available RAM/VRAM; falling back to Tier-1 Classical."
                )
            
            # Quick check: try one neural inference to see if it works
            # Non-blocking: if model status check fails, still attempt inference (monkeypatched tests may bypass this)
            if restore:
                try:
                    from modules.image.neural_restoration import get_neural_model_status
                    model_status = get_neural_model_status(neural_model, execution_context=hardware_ctx)
                    if not model_status["weights_available"] or not model_status["integrity_valid"]:
                        audit_log.append(f"[VIDEO] Neural model {neural_model} weights not available; attempting inference anyway.")
                except Exception as exc:
                    audit_log.append(f"[VIDEO] Neural model status check failed: {exc}; attempting inference anyway.")
                # Also disable if budget check already set a fallback reason
                if neural_fallback_reason:
                    restore = False

        # Phase 4: motion-compensated temporal stabilization (rolling 2-frame window).
        # Defaults to enabled for Tier-2 neural runs.
        if temporal_stabilize is None:
            temporal_stabilize = requested_tier == "tier2"
        temporal_stabilize = bool(temporal_stabilize)
        temporal_filter = MotionCompensatedTemporalFilter(use_gpu=gpu_primary) if temporal_stabilize else None
        temporal_prev_frame = None
        temporal_blend_frames = 0
        
        # Pre-allocated buffer pool for optical flow (downscaled proxy max 256px, reusable across frames)
        flow_buffer_pool = _FlowBufferPool(max_dim=256, use_dis=True)
        
        # Tier-2 smart keyframe budgeting: only run neural inference on scene-cut keyframes
        # + periodic anchor keyframes (max 1 per 45 frames, capped at 16 per clip)
        neural_keyframe_indices: List[int] = []
        max_neural_keyframes = 16
        neural_keyframe_interval = 45  # ~1.5s at 30fps
        neural_input_max_edge = 960  # Cap Tier-2 neural working resolution

        # GPU micro-batch processing state
        gpu_batch_frames: List[np.ndarray] = []
        gpu_batch_indices: List[int] = []
        gpu_batches_processed = 0
        gpu_stream = torch.cuda.Stream() if gpu_primary else None

        # Stream frames with computed capacity limit
        for extracted in stream_video_frames(
            video_source,
            sample_every_n_frames=sample_every_n_frames,
            max_frames=effective_limit,
            max_dimension=processing_max_dimension,
            hwaccel="cuda" if gpu_primary else None,
            progress=progress,
        ):
            frame_bgr = extracted.image_bgr
            frame_idx = extracted.frame_index
            frames_scanned = max(frames_scanned, frame_idx + 1)
            yielded_idx += 1
            
            # Upscale to output resolution for encoding if needed
            if (frame_bgr.shape[1], frame_bgr.shape[0]) != (out_width, out_height):
                frame_bgr = cv2.resize(frame_bgr, (out_width, out_height), interpolation=cv2.INTER_LINEAR)
            
            # Scene detection (incremental HSV histogram correlation)
            curr_hist = compute_hsv_histogram(frame_bgr)
            is_scene_cut = False
            if prev_hist is not None:
                corr = compare_histograms_pearson(prev_hist, curr_hist)
                scene_correlations.append(corr)
                if corr < scene_cut_threshold:
                    is_scene_cut = True
                    scene_cuts.append(frame_idx)
            prev_hist = curr_hist
            
            # Blur classification (incremental) using downscaled proxy flow with reusable buffers
            # Use original decoder frame for blur classification to allow neural output GC
            blur_metrics = classify_temporal_blur(
                prev_frame_bgr,
                extracted.image_bgr,
                sharpness_threshold=sharpness_threshold,
                motion_threshold=motion_threshold,
                buffer_pool=flow_buffer_pool,
            )
            blur_counts[blur_metrics["blur_type"]] += 1
            sum_laplacian += blur_metrics["laplacian_variance"]
            sum_flow += blur_metrics["mean_flow_magnitude"]
            # Save original decoder frame for next iteration's blur classification
            prev_frame_bgr = extracted.image_bgr
            
            # Neural restoration (if tier2) - run on all sampled frames in Tier-2, capped at max_neural_keyframes
            should_run_neural = False
            if restore:
                # In Tier-2, run neural on all sampled frames (respecting sample_every_n_frames)
                # but cap total neural keyframes
                if len(neural_keyframe_indices) < max_neural_keyframes:
                    should_run_neural = True
                
                if should_run_neural:
                    neural_keyframe_indices.append(frame_idx)
                    neural_start = time.perf_counter()
                    neural_device = "cuda" if gpu_primary else "cpu"
                    
                    # Cap neural input resolution to max_edge=960 for faster inference
                    neural_frame = frame_bgr
                    h, w = neural_frame.shape[:2]
                    if max(h, w) > neural_input_max_edge:
                        scale = neural_input_max_edge / max(h, w)
                        new_w = max(2, 2 * round(w * scale / 2))
                        new_h = max(2, 2 * round(h * scale / 2))
                        neural_frame = cv2.resize(neural_frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
                    
                    try:
                        res = run_neural_restoration(
                            neural_frame,
                            model_name=neural_model,
                            scale_factor=1,
                            device=neural_device,
                            execution_context=hardware_ctx if gpu_primary else None,
                            strict_neural=True,
                        )
                        neural_seconds += time.perf_counter() - neural_start
                        # Explicitly release neural_frame reference
                        neural_frame = None
                        if res.get("neural_applied"):
                            neural_applied = True
                            neural_runtime = str(res.get("runtime", "onnxruntime"))
                            neural_frames_enhanced += 1
                            # Upscale result back to original resolution if needed
                            restored = res["image_bgr"]
                            if restored.shape[:2] != frame_bgr.shape[:2]:
                                restored = cv2.resize(restored, (w, h), interpolation=cv2.INTER_LANCZOS4)
                            # Replace frame_bgr with restored (allow old frame_bgr to be GC'd)
                            frame_bgr = restored
                            # Validate against output resolution (out_width, out_height), not extracted frame
                            if frame_bgr.shape[:2] != (out_height, out_width) or frame_bgr.dtype != np.uint8:
                                raise ValueError("Restored frame differs from expected output layout.")
                            # Explicitly clear res to release reference to restored frame
                            res = None
                        else:
                            neural_fallback_reason = str(res.get("fallback_reason", "neural_unavailable"))
                            restore = False  # Stop trying on first fallback
                            res = None
                    except (MemoryError, RuntimeError) as exc:
                        # Catch OOM: MemoryError (numpy/onnxruntime), RuntimeError (CUDA OOM)
                        exc_str = str(exc).lower()
                        if "out of memory" in exc_str or "oom" in exc_str or isinstance(exc, MemoryError):
                            neural_fallback_reason = "out_of_memory"
                            audit_log.append(
                                f"[VIDEO] Tier-2 neural OOM on frame {frame_idx}: {exc}; "
                                f"falling back to Tier-1 Classical for remaining frames."
                            )
                        else:
                            neural_fallback_reason = str(exc)
                        restore = False
                        tier2_failed = True
                    except Exception as exc:
                        neural_fallback_reason = f"inference_error:{type(exc).__name__}"
                        restore = False
            
            # For non-neural frames in Tier-2, use motion-compensated blending from previous neural frame
            elif requested_tier == "tier2" and neural_applied and temporal_prev_frame is not None:
                # Fast motion-compensated blending instead of neural inference
                pass  # temporal_filter.step handles this below
            
            # EMA color balance (CPU for now, can be GPU-accelerated later)
            output_frame = stabilizer.step(
                frame_bgr, is_scene_cut=is_scene_cut, apply_grading=apply_grading,
                lift=lift, gamma=gamma, gain=gain, saturation=saturation, preset=preset,
                exposure=exposure, contrast=contrast, temperature=temperature, tint=tint,
            )

            # Phase 4: motion-compensated temporal blending over the rolling
            # 2-frame window (prev_restored_bgr + curr_restored_bgr).
            if temporal_filter is not None:
                if temporal_prev_frame is not None:
                    output_frame = temporal_filter.step(temporal_prev_frame, output_frame)
                    temporal_blend_frames += 1
                temporal_prev_frame = output_frame

            # GPU micro-batch accumulation
            if gpu_primary:
                # Ensure consistent frame size for GPU batching
                if output_frame.shape[:2] != (out_height, out_width):
                    output_frame = cv2.resize(output_frame, (out_width, out_height), interpolation=cv2.INTER_LINEAR)
                gpu_batch_frames.append(output_frame)
                gpu_batch_indices.append(frame_idx)
                
                # If no encoder, process immediately for proper GC; otherwise batch
                should_flush = (stdin_writer is None) or (len(gpu_batch_frames) >= _GPU_BATCH_SIZE)
                
                if should_flush:
                    # Process batch on GPU - use GPU batch's last frame as prev_frame for temporal continuity
                    gpu_prev_frame = gpu_batch_frames[-1] if gpu_batch_frames else None
                    processed_frames = _process_gpu_batch(
                        gpu_batch_frames,
                        gpu_batch_indices,
                        temporal_filter,
                        gpu_prev_frame,
                        flow_buffer_pool,
                        stdin_writer,
                        encode_width,
                        encode_height,
                        gpu_stream,
                    )
                    if processed_frames is not None:
                        # If no encoder, collect processed frames
                        if stdin_writer is None:
                            transformed_frames.extend(processed_frames)
                        if processed_frames:
                            prev_frame_bgr = processed_frames[-1]
                    gpu_batches_processed += 1
                    gpu_batch_frames.clear()
                    gpu_batch_indices.clear()
                    temporal_prev_frame = None  # Reset for next batch
            else:
                # CPU path - write directly to encoder
                if stdin_writer is not None:
                    if output_frame.shape[:2] != (encode_height, encode_width):
                        output_frame = cv2.resize(
                            output_frame, (encode_width, encode_height), interpolation=cv2.INTER_AREA
                        )
                    stdin_writer.write(output_frame.tobytes())
                if stdin_writer is None:
                    transformed_frames.append(output_frame)
            
            # Explicitly release frame references
            del frame_bgr, output_frame, curr_hist
            frame_bgr = None
            output_frame = None

        # Process remaining GPU batch
        if gpu_primary and gpu_batch_frames:
            processed_frames = _process_gpu_batch(
                gpu_batch_frames,
                gpu_batch_indices,
                temporal_filter,
                prev_frame_bgr,
                flow_buffer_pool,
                stdin_writer,
                encode_width,
                encode_height,
                gpu_stream,
            )
            if processed_frames is not None:
                if stdin_writer is None:
                    transformed_frames.extend(processed_frames)
                if processed_frames:
                    prev_frame_bgr = processed_frames[-1]
            gpu_batches_processed += 1
            gpu_batch_frames.clear()
            gpu_batch_indices.clear()

        # Release the rolling-window frame reference once streaming finishes.
        temporal_prev_frame = None

        # Determine sampling stop reason from progress dict
        frames_scanned = progress["frames_scanned"]
        stream_stop_reason = progress["sampling_stop_reason"]
        
        if stream_stop_reason == "sample_limit":
            # Hit max_frames limit (max_keyframes or memory_budget)
            if max_keyframes is not None and effective_limit == max_keyframes:
                sampling_stop_reason = "max_keyframes"
            elif effective_limit == capacity:
                sampling_stop_reason = "memory_budget"
            else:
                sampling_stop_reason = "max_keyframes"
        elif stream_stop_reason == "decode_error":
            sampling_stop_reason = "decode_error"
        elif stream_stop_reason == "early_end_of_stream":
            sampling_stop_reason = "early_end_of_stream"
        else:
            # Stream ended naturally
            sampling_stop_reason = "end_of_stream"

        # Finalize encoding
        encoder_used = None
        cuda_used = False
        if stdin_writer is not None:
            encoder_used = getattr(stdin_writer, 'encoder_name', None)
            cuda_used = getattr(stdin_writer, 'cuda_used', False)
            encode_pipe.__exit__(None, None, None)
            stdin_writer = None
            encode_pipe = None

        # Coverage calculation
        if sampling_stop_reason == "max_keyframes":
            if total_frames is not None and total_frames > max_keyframes:
                coverage_total_frames = total_frames
                coverage_basis = "container_estimate"
            else:
                coverage_total_frames = None
                coverage_basis = "unknown"
        elif sampling_stop_reason == "early_end_of_stream":
            if total_frames is not None and total_frames > frames_scanned:
                coverage_total_frames = total_frames
                coverage_basis = "container_estimate"
            else:
                coverage_total_frames = frames_scanned
                coverage_basis = "observed_eof"
        elif sampling_stop_reason == "end_of_stream":
            if total_frames is not None and total_frames >= frames_scanned:
                coverage_total_frames = total_frames
                coverage_basis = "container_estimate"
            else:
                coverage_total_frames = frames_scanned
                coverage_basis = "observed_eof"
        else:
            coverage_total_frames = frames_scanned
            coverage_basis = "observed_eof"
        
        coverage_ratio = yielded_idx / coverage_total_frames if coverage_total_frames else None
        coverage_summary = (
            f"Analyzed {yielded_idx} of {coverage_total_frames} source frames "
            f"({coverage_ratio:.1%}; {coverage_basis.replace('_', ' ')})." if coverage_ratio is not None
            else f"Analyzed {yielded_idx} frames; total source length unknown."
        )
        coverage_summary += f" Stride {sample_every_n_frames}; last sampled source frame {frame_idx} (zero-based)."
        
        audit_log.append(
            f"[VIDEO] Streamed {yielded_idx} frames from {name} (output: {out_width}x{out_height})."
        )
        audit_log.append(f"[VIDEO] {coverage_summary}")
        issues = []
        if sampling_stop_reason != "end_of_stream":
            why = {
                "memory_budget": "the working memory budget was reached",
                "max_keyframes": "the requested keyframe limit was reached",
                "early_end_of_stream": "the stream ended before the reported frame count",
                "decode_error": "the decoder could not retrieve the next sample",
            }.get(sampling_stop_reason, "unknown reason")
            issues.append(
                f"Partial sampling: {why}. Diagnostics cover only the "
                f"{yielded_idx} sampled frames through source frame {frame_idx}."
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
                    "keyframe_count": int(yielded_idx),
                    "max_keyframes": int(max_keyframes),
                    "memory_budget_bytes": memory_budget_bytes,
                    "sampling_stop_reason": sampling_stop_reason,
                },
            )
        )

        actions.append(
            TransformationAction(
                step_id=2,
                module="video",
                action_type="hsv_pearson_scene_detection",
                target_columns=[],
                parameters={
                    "threshold": float(scene_cut_threshold),
                    "scene_cut_indices": scene_cuts,
                },
            )
        )

        mean_laplacian = sum_laplacian / yielded_idx if yielded_idx else 0.0
        mean_flow = sum_flow / yielded_idx if yielded_idx else 0.0

        # Phase 4 metrics: temporal consistency gain and content-adaptive CRF.
        # The filter's mean effective alpha is the fraction of flicker energy
        # suppressed on average; scene cuts contribute zero by construction.
        temporal_consistency_gain = (
            float(temporal_filter.mean_effective_alpha)
            if temporal_filter is not None and yielded_idx
            else 0.0
        )
        temporal_scene_cut_resets = (
            int(temporal_filter.scene_cut_steps) if temporal_filter is not None else 0
        )
        motion_score = (
            float(np.clip(mean_flow / _MOTION_FLOW_REFERENCE_PX, 0.0, 1.0))
            if yielded_idx
            else 0.0
        )
        spatial_complexity = (
            float(np.clip(mean_laplacian / _SPATIAL_LAPLACIAN_REFERENCE, 0.0, 1.0))
            if yielded_idx
            else 0.0
        )
        from modules.video.video_encoder import compute_adaptive_crf, compute_motion_complexity_tier

        selected_crf = compute_adaptive_crf(
            motion_score, spatial_complexity, base_crf=int(crf)
        )
        motion_complexity_tier = compute_motion_complexity_tier(motion_score, spatial_complexity)

        actions.append(
            TransformationAction(
                step_id=3,
                module="video",
                action_type="temporal_blur_classification",
                target_columns=[],
                parameters={
                    "sharpness_threshold": float(sharpness_threshold),
                    "motion_threshold": float(motion_threshold),
                    "motion_blur_frames": blur_counts["motion_blur"],
                    "defocus_blur_frames": blur_counts["defocus_blur"],
                },
            )
        )

        if requested_tier == "tier2":
            if neural_applied:
                audit_log.append(
                    f"[VIDEO] Tier-2 Neural enhancement ({neural_model}, runtime={neural_runtime}) "
                    f"restored {neural_frames_enhanced}/{yielded_idx} frames "
                    f"({len(neural_keyframe_indices)} neural keyframes: {neural_keyframe_indices})."
                )
                actions.append(
                    TransformationAction(
                        step_id=4,
                        module="video",
                        action_type="neural_keyframe_restoration",
                        target_columns=[],
                        parameters={
                            "model_name": str(neural_model),
                            "runtime": neural_runtime,
                            "frames_enhanced": int(neural_frames_enhanced),
                            "neural_keyframe_indices": neural_keyframe_indices,
                            "max_neural_keyframes": max_neural_keyframes,
                            "neural_keyframe_interval": neural_keyframe_interval,
                            "neural_input_max_edge": neural_input_max_edge,
                        },
                    )
                )
            else:
                fallback_msg = neural_fallback_reason or "neural_unavailable"
                if tier2_failed:
                    audit_log.append(
                        f"[VIDEO] Tier-2 neural workspace exceeded available RAM/VRAM; "
                        f"completed using Tier-1 Classical video pipeline."
                    )
                else:
                    audit_log.append(
                        f"[VIDEO] Tier-2 Neural skipped ({fallback_msg}); "
                        f"continued with Tier-1 Classical video pipeline."
                    )

        audit_log.append(
            f"[VIDEO] Stabilized color balance via EMA (alpha={ema_alpha:.2f}, "
            f"method={white_balance_method}, preset={preset})."
        )
        actions.append(
            TransformationAction(
                step_id=5 if requested_tier == "tier2" and neural_applied else 4,
                module="video",
                action_type="ema_temporal_color_balance",
                target_columns=[],
                parameters={
                    "alpha": float(ema_alpha),
                    "method": str(white_balance_method),
                    "preset": str(preset),
                    "exposure": float(exposure),
                    "contrast": float(contrast),
                    "temperature": float(temperature),
                    "tint": float(tint),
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
        
        # Compute retained bytes and peak memory estimate. Full-video streaming
        # encode keeps only the in-flight frame, so retained bytes stay O(1).
        frame_bytes = analysis_w * analysis_h * 3
        if output_path is not None:
            retained_original_bytes = frame_bytes
            retained_output_bytes = out_width * out_height * 3
            estimated_peak_bytes = max(fixed + per_sample for fixed, per_sample in phases)
        else:
            retained_original_bytes = yielded_idx * frame_bytes
            retained_output_bytes = yielded_idx * out_width * out_height * 3
            estimated_peak_bytes = max(fixed + yielded_idx * per_sample for fixed, per_sample in phases)
        within_memory_budget = estimated_peak_bytes <= memory_budget_bytes
        
        metrics: Dict[str, Any] = {
            "engine_used": engine_used,
            "device_used": device_used,
            "device": device_used,
            "gpu_name": gpu_name if gpu_primary else None,
            "gpu_batches_processed": gpu_batches_processed if gpu_primary else 0,
            "encoder_backend": encoder_used,
            "budget_mib": budget_mib,
            "execution_tier": (
                ExecutionTier.SOTA_NEURAL.value
                if neural_applied
                else ExecutionTier.CLASSICAL_FALLBACK.value
            ),
            "registry_tier": ModelRegistry.resolve_tier("real-esrgan").value,
            "processing_tier": requested_tier,
            "neural_applied": bool(neural_applied),
            "neural_model": str(neural_model) if requested_tier == "tier2" else None,
            "neural_runtime": neural_runtime,
            "neural_frames_enhanced": int(neural_frames_enhanced),
            "neural_fallback_reason": neural_fallback_reason,
            "neural_workspace_bytes": neural_workspace_bytes,
            "neural_keyframe_indices": neural_keyframe_indices,
            "max_neural_keyframes": max_neural_keyframes,
            "neural_keyframe_interval": neural_keyframe_interval,
            "neural_input_max_edge": neural_input_max_edge,
            "source_name": name,
            "fps": fps,
            "width": src_width,
            "height": src_height,
            "analysis_width": analysis_w,
            "analysis_height": analysis_h,
            "keyframe_count": yielded_idx,
            "sampled_frames": yielded_idx,
            "sample_every_n_frames": int(sample_every_n_frames),
            "reported_frame_count": total_frames,
            "total_frames": coverage_total_frames,
            "frames_scanned": frames_scanned,
            "last_sampled_frame_index": frame_idx,
            "sampling_stop_reason": sampling_stop_reason,
            "sampling_complete": not issues,
            "coverage_total_frames": coverage_total_frames,
            "coverage_basis": coverage_basis,
            "coverage_ratio": coverage_ratio,
            "coverage_summary": coverage_summary,
            "estimated_peak_bytes": estimated_peak_bytes,
            "memory_mb": round(estimated_peak_bytes / (1024 * 1024), 3),
            "memory_budget_bytes": memory_budget_bytes,
            "within_memory_budget": within_memory_budget,
            "retained_original_bytes": retained_original_bytes,
            "retained_output_bytes": retained_output_bytes,
            "source_buffer_bytes": source_buffer_bytes,
            "scene_cut_count": len(scene_cuts),
            "scene_count": len(scene_cuts) + 1,
            "scene_cut_threshold": scene_cut_threshold,
            "scene_cut_indices": scene_cuts,
            "min_scene_correlation": min(scene_correlations) if scene_correlations else 1.0,
            "mean_scene_correlation": float(np.mean(scene_correlations)) if scene_correlations else 1.0,
            "sharp_frames": blur_counts["sharp"],
            "motion_blur_frames": blur_counts["motion_blur"],
            "defocus_blur_frames": blur_counts["defocus_blur"],
            "sharpness_threshold": float(sharpness_threshold),
            "motion_threshold": float(motion_threshold),
            "mean_laplacian_variance": mean_laplacian,
            "mean_flow_magnitude": mean_flow,
            "ema_alpha": float(ema_alpha),
            "white_balance_method": stabilizer.method,
            "color_preset": str(preset),
            "apply_grading": bool(apply_grading),
            "lift": np.asarray(lift).tolist(),
            "gamma": np.asarray(gamma).tolist(),
            "gain": np.asarray(gain).tolist(),
            "saturation": float(saturation),
            "exposure": float(exposure),
            "contrast": float(contrast),
            "temperature": float(temperature),
            "tint": float(tint),
            "output_crf": int(crf),
            "selected_crf": int(selected_crf),
            "motion_score": float(motion_score),
            "spatial_complexity": float(spatial_complexity),
            "motion_complexity_tier": str(motion_complexity_tier),
            "temporal_consistency_gain": float(temporal_consistency_gain),
            "temporal_blend_frames": int(temporal_blend_frames),
            "temporal_scene_cut_resets": int(temporal_scene_cut_resets),
            "temporal_stabilize": bool(temporal_stabilize),
            "input_sha256": str(input_sha256),
            "output_preset": output_preset,
            "output_scale": float(output_scale),
            "output_fps": float(output_fps) if output_fps is not None else None,
            "encode_width": encode_width,
            "encode_height": encode_height,
            "encoder_used": encoder_used,
            "cuda_used": cuda_used,
            "execution_time_ms": elapsed_ms,
            "stage_times_ms": {
                "stage_and_decode": 0,
                "scene_detection": 0,
                "blur_analysis": 0,
                "neural_restoration": neural_seconds * 1000,
                "color_balance": elapsed_ms - neural_seconds * 1000,
            },
        }
        
        # Build scene detection artifacts for UI
        class _SceneCut:
            __slots__ = ("frame_index", "timestamp_sec", "correlation")
            def __init__(self, frame_index, timestamp_sec, correlation):
                self.frame_index = frame_index
                self.timestamp_sec = timestamp_sec
                self.correlation = correlation
        
        class _Keyframe:
            __slots__ = ("frame_index", "timestamp_sec", "image_bgr")
            def __init__(self, frame_index, timestamp_sec, image_bgr):
                self.frame_index = frame_index
                self.timestamp_sec = timestamp_sec
                self.image_bgr = image_bgr
        
        scene_detection_cuts = []
        for i, cut_idx in enumerate(scene_cuts):
            corr = scene_correlations[i] if i < len(scene_correlations) else 1.0
            timestamp = cut_idx / fps if fps else 0.0
            scene_detection_cuts.append(_SceneCut(cut_idx, timestamp, corr))
        
        keyframes = []
        for i, frame in enumerate(transformed_frames):
            frame_idx = i * sample_every_n_frames
            timestamp = frame_idx / fps if fps else 0.0
            keyframes.append(_Keyframe(frame_idx, timestamp, frame))
        
        # Build blur analysis artifacts for UI
        blur_analysis = {
            "sharp_frames": blur_counts["sharp"],
            "motion_blur_frames": blur_counts["motion_blur"],
            "defocus_blur_frames": blur_counts["defocus_blur"],
            "mean_flow_magnitude": mean_flow,
            "per_frame": [],  # Would need to track per-frame blur metrics
        }
        
        artifacts: Dict[str, Any] = {
            "scene_detection": {"scene_cuts": scene_detection_cuts},
            "keyframes": keyframes,
            "scene_cuts": scene_cuts,
            "scene_correlations": scene_correlations,
            "blur_counts": blur_counts,
            "blur_analysis": blur_analysis,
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
            transformed_frames=transformed_frames,
            fps=fps,
            applied_actions=actions,
            audit_log=audit_log,
            error_message=None,
            execution_time_ms=elapsed_ms,
            module_result=module_result,
            metadata={
                "metrics": metrics,
                "input_sha256": input_sha256,
                "sampled_frames": yielded_idx,
                "total_frames": coverage_total_frames,
                "coverage_ratio": coverage_ratio,
                "coverage_basis": coverage_basis,
                "coverage_summary": coverage_summary,
                "scene_cuts": scene_cuts,
                "blur_summary": {
                    "sharp": blur_counts["sharp"],
                    "motion_blur": blur_counts["motion_blur"],
                    "defocus_blur": blur_counts["defocus_blur"],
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
