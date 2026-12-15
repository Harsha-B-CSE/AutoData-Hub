"""Optional ONNX image restoration with an audited OpenCV fallback."""

from __future__ import annotations

from collections.abc import Mapping
import logging
import inspect
import os
import hashlib
from functools import lru_cache
from pathlib import Path
import time
from typing import Any, Dict

import cv2
import numpy as np

try:
    import onnxruntime as ort
except Exception:
    ort = None

try:
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
except Exception:
    pass

from modules.image.adaptive import apply_conservative_unsharp_mask
from modules.image.clahe_contrast import apply_clahe_contrast
from modules.image.denoiser import apply_bilateral_denoise
from modules.image.gpu_manager import (
    get_cached_hardware_context,
    get_vision_execution_context,
    get_vision_inference_session,
    move_torch_tensor_to_vision_device,
)

logger = logging.getLogger(__name__)


def _get_vram_adaptive_onnx_config() -> Dict[str, Any]:
    """Return VRAM-adaptive ONNX arena limits and spatial tile sizing.

    Queries live free/total GPU memory via ``torch.cuda.mem_get_info()``,
    falling back safely (free = 0) when torch or CUDA is unavailable.
    """
    free_bytes = 0
    total_bytes = 0
    try:
        if "torch" in globals():
            torch_module = globals()["torch"]
        else:
            import torch as torch_module  # type: ignore

        if torch_module.cuda.is_available():
            free, total = torch_module.cuda.mem_get_info()
            free_bytes = int(free)
            total_bytes = int(total)
    except Exception:
        free_bytes = 0
        total_bytes = 0

    arena_limit_bytes = int(max(1.5 * 1024**3, min(free_bytes * 0.70, 10.0 * 1024**3)))
    free_gb = free_bytes / (1024**3)
    if free_gb >= 7.0:
        tile_size, overlap = 512, 32
    elif free_gb >= 4.0:
        tile_size, overlap = 384, 24
    else:
        tile_size, overlap = 256, 16

    cuda_provider_options = {
        "gpu_mem_limit": arena_limit_bytes,
        "arena_extend_strategy": "kSameAsRequested",
        "cudnn_conv_use_max_workspace": "0",
    }
    return {
        "tile_size": tile_size,
        "overlap": overlap,
        "arena_limit_bytes": arena_limit_bytes,
        "gpu_mem_limit": arena_limit_bytes,
        "arena_extend_strategy": "kSameAsRequested",
        "cudnn_conv_use_max_workspace": "0",
        "cuda_provider_options": cuda_provider_options,
        "provider_options": {"CUDAExecutionProvider": cuda_provider_options},
        "providers": [("CUDAExecutionProvider", cuda_provider_options), "CPUExecutionProvider"],
        "fallback_providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
        "free_bytes": free_bytes,
        "total_bytes": total_bytes,
        "free_gb": free_gb,
        "vram_budget_mb": int(arena_limit_bytes / (1024**2)),
    }


def get_optimal_tile_size(vram_total_mb: int | None = None) -> tuple[int, int]:
    """
    Return (tile_size, overlap) for tiled neural inference based on VRAM.
    
    Args:
        vram_total_mb: Total VRAM in MB. If None, queries from hardware context.
    
    Returns:
        (tile_size, overlap) where tile_size is 384 (<=6GB) or 768 (>6GB),
        and overlap is always 32px for feathering.
    """
    if vram_total_mb is None:
        hw_ctx = get_cached_hardware_context()
        vram_total_mb = hw_ctx.get("vram_total_mb")
    
    if vram_total_mb is None or vram_total_mb <= 6144:  # <= 6 GB (e.g., RTX 2050)
        return 384, 32
    return 768, 32  # > 6 GB (e.g., RTX 3060+)


def hann_blend_mask(tile_height: int, tile_width: int, *, floor: float = 1e-4) -> np.ndarray:
    """2D raised-cosine (Hann) feathering mask for one output tile.

    ``np.outer(np.hanning(tile_h), np.hanning(tile_w))`` in ``float32`` with
    a safe ``floor`` on the outer border edges (Hann endpoints are zero, so
    an unfloored mask would discard tile-edge pixels entirely). The mask is
    smoothly maximal at the tile center and decays toward every edge, which
    suppresses convolution border artifacts exactly where tiles overlap.
    """
    if tile_height <= 0 or tile_width <= 0:
        raise ValueError("Hann blend mask dimensions must be positive.")
    mask = np.outer(
        np.hanning(tile_height), np.hanning(tile_width)
    ).astype(np.float32)
    np.maximum(mask, np.float32(floor), out=mask)
    return mask


def _accumulate_hann_tile(
    accumulator: np.ndarray,
    weights: np.ndarray,
    tile_output: np.ndarray,
    out_x: int,
    out_y: int,
    blend_mask: np.ndarray,
) -> None:
    """Accumulate one float tile into blended output/weight planes in place.

    The caller deletes its tile buffer right after this returns, so peak
    memory stays at one tile plus the two full-frame ``float32`` accumulators
    (zero extra peak VRAM).
    """
    tile_height, tile_width = tile_output.shape[:2]
    weighted = tile_output.astype(np.float32, copy=False) * blend_mask[..., None]
    accumulator[out_y:out_y + tile_height, out_x:out_x + tile_width] += weighted
    del weighted
    weights[out_y:out_y + tile_height, out_x:out_x + tile_width] += blend_mask[..., None]


MODEL_REGISTRY = {
    "NAFNet (Fast Denoise/Deblur)": {
        "filename": "nafnet.onnx",
        "task": "denoise_deblur",
        "native_scale": 1,
        "sha256": "06b6558d8890db9010c1fc524e26552d01d43fd3ba0c935507e5e9fc33876d76",
        "spatial_multiple": 16,
        "minimum_size": 64,
        "source": "https://github.com/rock1110/nafnet-onnx/releases/tag/v1.0.0",
        "license": "unspecified-third-party-export",
        "recommendation_label": "Fast 1x denoise",
        "recommended_for": "Fast 1× denoising and mild blur cleanup",
        "use_cases": ["sensor noise", "soft photos", "pre-upscale cleanup"],
        "avoid_for": "Resolution enlargement or commercial redistribution without license review",
    },
    "Restormer (High-Res Deblur)": {
        "filename": "restormer.onnx",
        "task": "deblur",
        "native_scale": 1,
        "sha256": "63759916b606b0dace088baf983b6379bacc441e79411cb1af915131eb763653",
        "spatial_multiple": 8,
        "minimum_size": 32,
        "source": "https://github.com/TechFlipsi/FlipsiColor-Models/releases/tag/v0.2",
        "license": "unspecified-third-party-export",
        "recommendation_label": "High-quality 1x deblur",
        "recommended_for": "High-quality 1× deblurring and restoration",
        "use_cases": ["camera shake", "motion blur", "high-resolution photos"],
        "avoid_for": "Fast batch upscaling or commercial redistribution without license review",
    },
    "Real-ESRGAN (4x Super-Res)": {
        "filename": "real_esrgan_x4.onnx",
        "task": "super_resolution",
        "native_scale": 4,
        "sha256": "2d1810f8b75c6a899487decf933697241eafbe6327d7b723674ba6df73a08fda",
        "external_data": "model.data",
        "external_data_sha256": "512d0ec9940c2e9d85d27f2952f12a0b77b7841dc22df4ce9f3ea458bc98f37f",
        "source": "https://huggingface.co/TheGuy444/Real-ESRGAN-ONNX",
        "license": "BSD-3-Clause",
        "recommendation_label": "General-purpose 4x",
        "recommended_for": "General-purpose 4× super-resolution",
        "use_cases": ["mixed photos", "illustrations", "small web images"],
        "avoid_for": "Forensic workflows where generated texture is unacceptable",
    },
    "SwinIR (Transformer)": {
        "filename": "swinir.onnx",
        "task": "restoration",
        "native_scale": 4,
        "sha256": "50a7b6fcaad6c4f342c5e1d059916a3e5d48e89d1d311270a476a7ce6a2ea09f",
        "spatial_multiple": 64,
        "minimum_size": 64,
        "source": "https://huggingface.co/rocca/swin-ir-onnx",
        "license": "Apache-2.0",
        "recommendation_label": "Detailed transformer 4x",
        "recommended_for": "Detailed transformer-based 4× restoration",
        "use_cases": ["natural detail", "architecture", "structured textures"],
        "avoid_for": "Low-latency CPU batch processing",
    },
    "4x UltraSharp V2 (Experimental, Non-Commercial)": {
        "filename": "ultrasharp_v2_x4.onnx",
        "task": "super_resolution",
        "native_scale": 4,
        "sha256": "6c0201e3403745f39a9aa5273c50ed084cf6c4af5a71a4654c30252cf19bf0a5",
        "spatial_multiple": 8,
        "minimum_size": 64,
        "source": "https://huggingface.co/Kim2091/UltraSharpV2",
        "license": "CC-BY-NC-SA-4.0",
        "commercial_use": False,
        "experimental": True,
        "recommendation_label": "Aggressive sharp 4x (NC)",
        "recommended_for": "Aggressive, crisp 4× enhancement for non-commercial work",
        "use_cases": ["game assets", "digital art", "already-clean images"],
        "avoid_for": "Commercial use, subtle portraits, or slow CPU workflows",
    },
    "DAT Nomos8k (Community x4)": {
        "filename": "dat_nomos8k_x4.onnx",
        "task": "super_resolution",
        "native_scale": 4,
        "sha256": "e5c10de92a14544764ca4e4dc0269f7de3cd2e4975b1d149ad687fd195eb9de1",
        "spatial_multiple": 32,
        "minimum_size": 64,
        "source": "https://huggingface.co/huggingworld/onnx-image-models",
        "license": "MIT hub card; community checkpoint provenance",
        "experimental": True,
        "recommendation_label": "Compressed web/JPEG 4x",
        "recommended_for": "Experimental 4× restoration of compressed web imagery",
        "use_cases": ["JPEG artifacts", "social media images", "compressed screenshots"],
        "avoid_for": "Production use without output review or latency-sensitive CPU jobs",
    },
    "RealPLKSR (4x, MIT)": {
        "filename": "realplksr_x4.onnx",
        "task": "super_resolution",
        "native_scale": 4,
        "sha256": "8ce692652494e2e5c31e1f7c7ab61eb084e9a450cde727a374f5d6746cfe054b",
        "tile_overlap": 16,
        "source": "https://huggingface.co/darktable-org/upscale-realplksr-onnx",
        "license": "MIT",
        "recommendation_label": "Photos & portraits 4x",
        "recommended_for": "Natural-looking 4× photographic enhancement",
        "use_cases": ["portraits", "photographs", "skin and natural textures"],
        "avoid_for": "Real-time CPU processing or highly stylized artwork",
    },
    "DarkIR (Low-Light Deblur)": {
        "filename": "darkir.onnx",
        "pytorch_filename": "DarkIR_384.pt",
        "task": "low_light_restoration",
        "native_scale": 1,
        "sha256": None,
        "spatial_multiple": 8,
        "minimum_size": 32,
        "source": "https://github.com/cidautai/DarkIR",
        "license": "CC-BY-4.0 (official checkpoint)",
        "availability_note": "The DarkIR downloader supplies DarkIR_384.pt; ONNX inference needs a separately exported darkir.onnx.",
        "recommendation_label": "Low-light 1x restore",
        "recommended_for": "Low-light enhancement and night blur recovery",
        "use_cases": ["low-light photos", "night scenes", "shadow denoising"],
        "avoid_for": "Daylight super-resolution upscaling",
    },
}


def _model_root() -> Path:
    configured = os.getenv("AUTODATA_IMAGE_MODEL_DIR")
    if configured:
        return Path(configured).expanduser().resolve()
    return Path(__file__).resolve().parents[2] / "models" / "image_restoration"


def get_neural_model_status(
    model_name: str,
    *,
    execution_context: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    """Return weight and ONNX provider readiness without constructing a session."""
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unsupported neural model: {model_name}")
    config = MODEL_REGISTRY[model_name]
    model_path = _model_root() / config["filename"]
    external_path = (
        model_path.parent / config["external_data"]
        if config.get("external_data")
        else None
    )
    weights_available = model_path.is_file() and (
        external_path is None or external_path.is_file()
    )
    integrity_valid = weights_available
    if integrity_valid and config.get("sha256"):
        integrity_valid = _sha256(model_path) == config["sha256"]
    if (
        integrity_valid
        and external_path is not None
        and config.get("external_data_sha256")
    ):
        integrity_valid = (
            _sha256(external_path) == config["external_data_sha256"]
        )
    if execution_context is None:
        execution_context = get_vision_execution_context()
    elif "providers" not in execution_context:
        execution_context = {**get_vision_execution_context(), **execution_context}
    providers = [
        provider for provider in execution_context["providers"]
        if provider != "CUDAExecutionProvider" or execution_context.get("onnx_cuda_available", True)
    ]
    if str(execution_context.get("device", "")).lower() == "cpu":
        providers = [
            provider for provider in providers
            if provider != "CUDAExecutionProvider"
        ]
    runtime_available = bool(providers)
    onnx_cuda = "CUDAExecutionProvider" in providers
    return {
        "model_name": model_name,
        "model_path": str(model_path),
        "weights_available": weights_available,
        "integrity_valid": integrity_valid,
        "runtime_available": runtime_available,
        "available_providers": list(execution_context.get("available_providers", providers)),
        "cuda_available": onnx_cuda,
        "device": "cuda" if onnx_cuda else "cpu",
        "device_name": (
            execution_context.get("device_name", "ONNX Runtime CUDA GPU")
            if onnx_cuda else "CPU Host"
        ),
        "providers": providers,
        "execution_provider": providers[0] if providers else "unavailable",
        "task": config.get("task"),
        "native_scale": int(config.get("native_scale", 1)),
        "license": config.get("license", "unspecified"),
        "commercial_use": bool(config.get("commercial_use", True)),
        "experimental": bool(config.get("experimental", False)),
        "source": config.get("source"),
        "recommendation_label": config.get("recommendation_label", "Restoration"),
        "recommended_for": config.get("recommended_for", "Image restoration"),
        "use_cases": list(config.get("use_cases", [])),
        "avoid_for": config.get("avoid_for"),
        "fallback_only": bool(config.get("fallback_only", False)),
        "availability_note": config.get("availability_note"),
        "ready": weights_available and integrity_valid and runtime_available,
    }


def prepare_pytorch_vision_tensor(
    tensor: Any,
    execution_context: Mapping[str, Any] | None = None,
) -> Any:
    """Transfer future PyTorch vision inputs using the resolved CUDA policy."""

    return move_torch_tensor_to_vision_device(tensor, execution_context)


@lru_cache(maxsize=32)
def _sha256_cached(path_string: str, modified_ns: int, size: int) -> str:
    digest = hashlib.sha256()
    with Path(path_string).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256(path: Path) -> str:
    stat = path.stat()
    return _sha256_cached(str(path), stat.st_mtime_ns, stat.st_size)


def _validate_image(image_bgr: np.ndarray) -> np.ndarray:
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("A non-empty image is required.")
    if image_bgr.ndim == 2:
        image_bgr = cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR)
    if image_bgr.ndim != 3 or image_bgr.shape[2] not in (3, 4):
        raise ValueError("Neural restoration expects BGR or BGRA image data.")
    if image_bgr.dtype != np.uint8:
        image_bgr = cv2.normalize(
            image_bgr, None, 0, 255, cv2.NORM_MINMAX
        ).astype(np.uint8)
    return image_bgr


def _opencv_fallback(
    image_bgr: np.ndarray,
    model_name: str,
    scale_factor: int,
) -> np.ndarray:
    # bilateralFilter allocates a new plane; an extra input copy only adds pressure.
    restored = apply_bilateral_denoise(
        image_bgr,
        d=7,
        sigma_color=45.0,
        sigma_space=45.0,
    )
    restored = apply_clahe_contrast(
        restored,
        clip_limit=1.8,
        tile_grid_size=(8, 8),
    )
    restored = apply_conservative_unsharp_mask(
        restored,
        amount=0.35,
        radius=1.0,
        threshold=2.0,
    )
    if scale_factor > 1:
        # Cap fallback output dimensions to ~24 MB (out_h * out_w * 3 <= 24_000_000)
        # to prevent cv2.resize OOM on high-res inputs.
        max_pixels = 24_000_000 // 3  # ~8 million pixels max
        h, w = restored.shape[:2]
        target_h, target_w = h * scale_factor, w * scale_factor
        if target_h * target_w > max_pixels:
            # Downscale the effective scale factor to stay within budget
            effective_scale = max(1, int(np.sqrt(max_pixels / (h * w))))
            target_h, target_w = h * effective_scale, w * effective_scale
        else:
            effective_scale = scale_factor
        try:
            restored = cv2.resize(
                restored,
                (target_w, target_h),
                interpolation=cv2.INTER_LANCZOS4,
            )
        except (cv2.error, MemoryError):
            # If resize still fails, return 1x denoised/sharpened copy
            restored = image_bgr.copy()
            restored = apply_bilateral_denoise(restored, d=5, sigma_color=30.0, sigma_space=30.0)
            restored = apply_conservative_unsharp_mask(restored, amount=0.25, radius=1.0, threshold=3.0)
    return restored


def _fallback_result(
    image_bgr: np.ndarray,
    model_name: str,
    scale_factor: int,
    device: str,
    reason: str,
    started: float,
    error_detail: str | None = None,
) -> Dict[str, Any]:
    fallback = _opencv_fallback(image_bgr, model_name, scale_factor)
    message = (
        f"{model_name} neural inference was unavailable ({reason}). "
        "Applied CLAHE, bilateral denoising, conservative detail enhancement, "
        "and Lanczos scaling instead."
    )
    if error_detail:
        message += f" Error: {error_detail}"
    result: Dict[str, Any] = {
        "image_bgr": fallback,
        "status": "fallback",
        "neural_applied": False,
        "fallback_applied": True,
        "fallback_reason": reason,
        "neural_fallback_reason": reason,
        "message": message,
        "model_name": model_name,
        "scale_factor": scale_factor,
        "requested_device": device,
        "device": "cpu",
        "runtime": "opencv_fallback",
        "engine_used": "Tier1_Image_Classical",
        "provider_used": "OpenCV CPU",
        "providers": [],
        "tile_size_used": None,
        "vram_budget_mb": None,
        "model_path": str(_model_root() / MODEL_REGISTRY[model_name]["filename"]),
        "latency_ms": (time.perf_counter() - started) * 1000.0,
    }
    if error_detail:
        result["error_message"] = error_detail
        result["inference_error"] = error_detail
    return result


class ImageMemoryError(MemoryError):
    """The requested raster cannot fit in the memory available to this process."""


def _available_host_bytes() -> int | None:
    try:
        import psutil

        return int(psutil.virtual_memory().available)
    except Exception:
        return None


def _check_raster_budget(*planes: tuple[int, int, int]) -> None:
    """Refuse a raster whose concurrent float buffers exceed half the free RAM.

    Estimating before allocating keeps numpy from reaching an exhausted heap,
    where it cannot even construct the ``_ArrayMemoryError`` it raises.
    """
    required = sum(height * width * channels * 4 for height, width, channels in planes)
    available = _available_host_bytes()
    if available is not None and required > available / 2:
        raise ImageMemoryError(
            f"Restoration needs roughly {required / 2**30:.1f} GiB of working memory, "
            f"but only {available / 2**30:.1f} GiB is available. Lower the scale "
            "factor, use a smaller image, or free memory and try again."
        )


def _restore_with_session(
    session: Any,
    image_bgr: np.ndarray,
    scale_factor: int,
    model_name: str,
    adaptive_config: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, Dict[str, Any]]:
    """Run the graph and return BGR pixels plus geometry metadata.

    Every large temporary lives in this frame. If inference raises, the frame
    unwinds before a caller can attempt a memory-light fallback, so the two
    allocation peaks never overlap.
    """
    model_input = session.get_inputs()[0]
    if len(model_input.shape) != 4:
        raise ValueError("model_input_rank")
    output_name = session.get_outputs()[0].name
    input_dtype = np.float16 if "float16" in str(model_input.type) else np.float32

    alpha = image_bgr[:, :, 3] if image_bgr.shape[2] == 4 else None
    bgr = image_bgr[:, :, :3]
    original_height, original_width = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    if adaptive_config is None:
        adaptive_config = _get_vram_adaptive_onnx_config()
    adaptive_tile_size = int(adaptive_config.get("tile_size", 384))
    adaptive_overlap = int(adaptive_config.get("overlap", 32))
    vram_budget_mb = int(
        adaptive_config.get(
            "vram_budget_mb",
            int(adaptive_config.get("arena_limit_bytes", 0)) / (1024**2),
        )
    )

    def run_tile(tile_rgb: np.ndarray) -> np.ndarray:
        tile = tile_rgb.astype(input_dtype)
        tile *= input_dtype(1.0 / 255.0)
        tensor = np.ascontiguousarray(tile.transpose(2, 0, 1)[None])
        del tile
        raw_output = np.asarray(
            session.run([output_name], {model_input.name: tensor})[0]
        )
        del tensor
        if (
            raw_output.ndim != 4
            or raw_output.shape[0] != 1
            or raw_output.shape[1] != 3
        ):
            raise ValueError("model_output_shape")
        if not np.isfinite(raw_output).all():
            raise ValueError("model_output_nonfinite")
        tile_output = raw_output[0].transpose(1, 2, 0).astype(np.float32)
        del raw_output
        if float(np.max(tile_output, initial=0.0)) > 2.0:
            tile_output /= 255.0
        np.clip(tile_output, 0.0, 1.0, out=tile_output)
        return tile_output

    input_height = model_input.shape[2]
    input_width = model_input.shape[3]
    # Dynamic shapes use -1 or 0 as placeholders; only treat as tiled if fixed positive dims
    model_tiled = (
        isinstance(input_height, int) and isinstance(input_width, int)
        and input_height > 0 and input_width > 0
    )

    # VRAM-adaptive tiling: split whenever either dimension exceeds the
    # adaptive tile budget so large frames never allocate full-frame
    # attention intermediates on constrained GPUs.
    tile_size = adaptive_tile_size
    force_tiling = original_height > tile_size or original_width > tile_size
    overlap = adaptive_overlap
    tile_size_used = adaptive_tile_size

    if model_tiled or force_tiling:
        if model_tiled:
            tile_h = input_height
            tile_w = input_width
            overlap = int(MODEL_REGISTRY[model_name].get("tile_overlap", 0))
            if overlap < 0 or overlap * 2 >= min(tile_h, tile_w):
                raise ValueError("invalid_tile_overlap")
        else:
            # Forced tiling: adaptive tile size with Hann blending
            tile_h = tile_size
            tile_w = tile_size
            overlap = adaptive_overlap
        tile_size_used = tile_h

        spatial_multiple = int(MODEL_REGISTRY[model_name].get("spatial_multiple", 1)) or 1
        tile_run_h = ((tile_h + spatial_multiple - 1) // spatial_multiple) * spatial_multiple
        tile_run_w = ((tile_w + spatial_multiple - 1) // spatial_multiple) * spatial_multiple

        def _pad_tile_to_multiple(tile: np.ndarray) -> np.ndarray:
            pad_h = tile_run_h - tile.shape[0]
            pad_w = tile_run_w - tile.shape[1]
            if pad_h <= 0 and pad_w <= 0:
                return tile
            tile_border_mode = (
                cv2.BORDER_REFLECT_101
                if tile.shape[0] > 1 and tile.shape[1] > 1
                else cv2.BORDER_REPLICATE
            )
            return cv2.copyMakeBorder(tile, 0, max(pad_h, 0), 0, max(pad_w, 0), tile_border_mode)

        padded_height = max(original_height, tile_h)
        padded_width = max(original_width, tile_w)
        pad_height = padded_height - original_height
        pad_width = padded_width - original_width
        border_mode = (
            cv2.BORDER_REFLECT_101
            if original_height > 1 and original_width > 1
            else cv2.BORDER_REPLICATE
        )
        padded_rgb = cv2.copyMakeBorder(
            rgb, 0, pad_height, 0, pad_width, border_mode
        )
        del rgb
        stride_height = tile_h - (2 * overlap)
        stride_width = tile_w - (2 * overlap)

        def tile_positions(length: int, tile_size: int, stride: int) -> list[int]:
            if length <= tile_size:
                return [0]
            positions = list(range(0, length - tile_size + 1, stride))
            final_position = length - tile_size
            if positions[-1] != final_position:
                positions.append(final_position)
            return positions

        y_positions = tile_positions(padded_rgb.shape[0], tile_h, stride_height)
        x_positions = tile_positions(padded_rgb.shape[1], tile_w, stride_width)
        if len(y_positions) * len(x_positions) > 1_024:
            raise ValueError("model_tile_limit")

        # Run first tile to determine graph scale
        first_raw_output = run_tile(_pad_tile_to_multiple(padded_rgb[:tile_h, :tile_w]))
        graph_scale_y = first_raw_output.shape[0] / tile_run_h
        graph_scale_x = first_raw_output.shape[1] / tile_run_w

        if (
            not graph_scale_x.is_integer()
            or not graph_scale_y.is_integer()
            or int(graph_scale_x) != int(graph_scale_y)
        ):
            raise ValueError("model_output_scale")
        graph_scale = int(graph_scale_x)
        first_output = first_raw_output[
            :tile_h * graph_scale, :tile_w * graph_scale
        ]
        del first_raw_output
        output_height = padded_rgb.shape[0] * graph_scale
        output_width = padded_rgb.shape[1] * graph_scale
        _check_raster_budget(
            (output_height, output_width, 3),
            (output_height, output_width, 1),
        )
        output_accumulator = np.zeros(
            (output_height, output_width, 3), dtype=np.float32
        )
        output_weights = np.zeros(
            (output_height, output_width, 1), dtype=np.float32
        )
        blend_masks: Dict[tuple[int, int], np.ndarray] = {}
        for row_index, y1 in enumerate(y_positions):
            for column_index, x1 in enumerate(x_positions):
                tile = padded_rgb[
                    y1:y1 + tile_h,
                    x1:x1 + tile_w,
                ]
                if row_index == 0 and column_index == 0:
                    tile_output = first_output
                else:
                    raw_tile_output = run_tile(_pad_tile_to_multiple(tile))
                    tile_output = raw_tile_output[
                        :tile_h * graph_scale, :tile_w * graph_scale
                    ]
                    del raw_tile_output
                oy1 = y1 * graph_scale
                ox1 = x1 * graph_scale
                mask_key = tile_output.shape[:2]
                blend_mask = blend_masks.get(mask_key)
                if blend_mask is None:
                    blend_mask = hann_blend_mask(mask_key[0], mask_key[1])
                    blend_masks[mask_key] = blend_mask
                _accumulate_hann_tile(
                    output_accumulator, output_weights, tile_output, ox1, oy1, blend_mask
                )
                if tile_output is not first_output:
                    del tile_output
        del blend_masks
        del first_output, padded_rgb
        # Normalize by the accumulated Hann weight sum (floored, never 1.0:
        # single-coverage border pixels legitimately carry weights < 1).
        np.maximum(output_weights, 1e-4, out=output_weights)
        output_accumulator /= output_weights
        del output_weights
        output_crop = output_accumulator[
            :original_height * graph_scale,
            :original_width * graph_scale,
        ]
        del output_accumulator
    else:
        spatial_multiple = int(MODEL_REGISTRY[model_name].get("spatial_multiple", 1))
        minimum_size = int(
            MODEL_REGISTRY[model_name].get("minimum_size", spatial_multiple)
        )
        padded_height = max(
            minimum_size,
            ((original_height + spatial_multiple - 1) // spatial_multiple)
            * spatial_multiple,
        )
        padded_width = max(
            minimum_size,
            ((original_width + spatial_multiple - 1) // spatial_multiple)
            * spatial_multiple,
        )
        pad_height = padded_height - original_height
        pad_width = padded_width - original_width
        if pad_height or pad_width:
            border_mode = (
                cv2.BORDER_REFLECT_101
                if original_height > 1 and original_width > 1
                else cv2.BORDER_REPLICATE
            )
            inference_rgb = cv2.copyMakeBorder(
                rgb, 0, pad_height, 0, pad_width, border_mode
            )
        else:
            inference_rgb = rgb
        output_float = run_tile(inference_rgb)
        del inference_rgb
        padded_scale_y = output_float.shape[0] / (original_height + pad_height)
        padded_scale_x = output_float.shape[1] / (original_width + pad_width)
        if abs(padded_scale_x - padded_scale_y) > 1e-6:
            raise ValueError("model_output_scale")
        graph_scale = max(1, int(round(padded_scale_x)))
        output_crop = output_float[
            :original_height * graph_scale,
            :original_width * graph_scale,
        ]
        del output_float

    expected_native_scale = int(
        MODEL_REGISTRY[model_name].get("native_scale", graph_scale)
    )
    if graph_scale != expected_native_scale:
        raise ValueError("native_scale_mismatch")

    # In-place quantization replaces the former three extra full-frame copies
    # (round, multiply, astype) with a single uint8 allocation.
    output_crop *= 255.0
    np.rint(output_crop, out=output_crop)
    np.clip(output_crop, 0.0, 255.0, out=output_crop)
    output = output_crop.astype(np.uint8)
    del output_crop
    restored_bgr = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)
    del output

    target_size = (original_width * scale_factor, original_height * scale_factor)
    if restored_bgr.shape[1::-1] != target_size:
        resized = cv2.resize(
            restored_bgr, target_size, interpolation=cv2.INTER_LANCZOS4
        )
        del restored_bgr
        restored_bgr = resized
    if alpha is not None:
        resized_alpha = cv2.resize(
            alpha, target_size, interpolation=cv2.INTER_LINEAR
        )
        combined = np.dstack([restored_bgr, resized_alpha])
        del restored_bgr, resized_alpha
        restored_bgr = combined

    return restored_bgr, {
        "graph_scale": graph_scale,
        "native_scale": expected_native_scale,
        "post_resized": scale_factor != expected_native_scale,
        "tiled": model_tiled or force_tiling,
        "tile_overlap": overlap,
        "tile_blending": "hann_2d",
        "tile_size_used": tile_size_used,
        "tile_size": tile_size_used,
        "vram_budget_mb": vram_budget_mb,
        "arena_limit_bytes": int(adaptive_config.get("arena_limit_bytes", 0)),
    }


def _run_pytorch_darkir(
    image_bgr: np.ndarray,
    scale_factor: int,
    model_name: str,
    execution_context: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, Dict[str, Any]]:
    """Run DarkIR PyTorch model with FP16 CUDA inference and tiled processing."""
    import torch  # type: ignore
    
    config = MODEL_REGISTRY[model_name]
    model_root = _model_root()
    pt_path = model_root / config.get("pytorch_filename", "DarkIR_384.pt")
    
    if not pt_path.is_file():
        raise FileNotFoundError(f"DarkIR PyTorch model not found: {pt_path}")
    
    # Load model
    model = torch.jit.load(str(pt_path), map_location="cpu")
    model.eval()
    
    # Move to CUDA if available
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model.to(device)
    
    # Get optimal tile size based on VRAM
    hw_ctx = get_cached_hardware_context()
    vram_total_mb = hw_ctx.get("vram_total_mb")
    tile_size, overlap = get_optimal_tile_size(vram_total_mb)
    
    alpha = image_bgr[:, :, 3] if image_bgr.shape[2] == 4 else None
    bgr = image_bgr[:, :, :3]
    original_height, original_width = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    
    # Pad to tile multiple
    pad_h = (tile_size - original_height % tile_size) % tile_size
    pad_w = (tile_size - original_width % tile_size) % tile_size
    if pad_h or pad_w:
        rgb = cv2.copyMakeBorder(rgb, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
    padded_h, padded_w = rgb.shape[:2]
    
    # Process tiles with overlap, blended by the shared 2D Hann mask.
    stride = tile_size - 2 * overlap
    output = np.zeros((padded_h, padded_w, 3), dtype=np.float32)
    weights = np.zeros((padded_h, padded_w, 1), dtype=np.float32)
    blend_mask = hann_blend_mask(tile_size, tile_size)

    def _tile_positions(length: int) -> list[int]:
        if length <= tile_size:
            return [0]
        positions = list(range(0, length - tile_size + 1, stride))
        final_position = length - tile_size
        if positions[-1] != final_position:
            positions.append(final_position)
        return positions

    with torch.no_grad():
        autocast = torch.autocast(device_type="cuda", dtype=torch.float16) if device.type == "cuda" else torch.no_grad()
        with autocast:
            for y in _tile_positions(padded_h):
                for x in _tile_positions(padded_w):
                    tile = rgb[y:y+tile_size, x:x+tile_size]
                    tile_tensor = torch.from_numpy(tile.transpose(2, 0, 1)).unsqueeze(0).float() / 255.0
                    tile_tensor = tile_tensor.to(device, non_blocking=True)

                    out_tile = model(tile_tensor)
                    out_tile = out_tile[0].cpu().float().numpy().transpose(1, 2, 0)
                    del tile_tensor
                    out_tile = np.clip(out_tile, 0.0, 1.0).astype(np.float32, copy=False)

                    _accumulate_hann_tile(output, weights, out_tile, x, y, blend_mask)
                    del out_tile

    # Normalize by the accumulated Hann weight sum and crop.
    np.maximum(weights, 1e-4, out=weights)
    output /= weights
    del weights, blend_mask
    output = output[:original_height, :original_width]
    
    # Convert to uint8 BGR
    output = (output * 255.0).round().clip(0, 255).astype(np.uint8)
    restored_bgr = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)
    
    # Handle scale factor
    target_size = (original_width * scale_factor, original_height * scale_factor)
    if restored_bgr.shape[1::-1] != target_size:
        restored_bgr = cv2.resize(restored_bgr, target_size, interpolation=cv2.INTER_LANCZOS4)
    if alpha is not None:
        resized_alpha = cv2.resize(alpha, target_size, interpolation=cv2.INTER_LINEAR)
        restored_bgr = np.dstack([restored_bgr, resized_alpha])
    
    return restored_bgr, {
        "graph_scale": 1,
        "native_scale": 1,
        "post_resized": scale_factor != 1,
        "tiled": True,
        "tile_overlap": overlap,
        "tile_blending": "hann_2d",
    }


def run_neural_restoration(
    image_bgr: np.ndarray,
    model_name: str,
    scale_factor: int = 2,
    device: str | None = None,
    execution_context: Mapping[str, Any] | None = None,
    strict_neural: bool = False,
) -> Dict[str, Any]:
    """Run a trusted ONNX/PyTorch restoration model or raise explicit error on failure."""
    started = time.perf_counter()
    image_bgr = _validate_image(image_bgr)
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unsupported neural model: {model_name}")
    if scale_factor not in (1, 2, 4):
        raise ValueError("scale_factor must be 1, 2, or 4.")
    if device is not None:
        device = str(device).lower()
        if device not in {"cpu", "cuda"}:
            raise ValueError("device must be 'cpu' or 'cuda'.")
    model_status = get_neural_model_status(model_name, execution_context=execution_context)
    model_path = Path(model_status["model_path"])
    if device is None:
        device = model_status["device"]
    if model_status["fallback_only"]:
        return _fallback_result(
            image_bgr,
            model_name,
            scale_factor,
            device,
            "onnx_not_published",
            started,
        )
    if not model_status["weights_available"]:
        # Check for DarkIR PyTorch fallback
        config = MODEL_REGISTRY[model_name]
        if config.get("pytorch_filename"):
            model_root = _model_root()
            pt_path = model_root / config["pytorch_filename"]
            if pt_path.is_file() and device == "cuda":
                try:
                    restored_bgr, geometry = _run_pytorch_darkir(
                        image_bgr, scale_factor, model_name, execution_context
                    )
                    return {
                        "image_bgr": restored_bgr,
                        "status": "success",
                        "neural_applied": True,
                        "fallback_applied": False,
                        "fallback_reason": None,
                        "neural_fallback_reason": None,
                        "message": f"Applied {model_name} using PyTorch ({config['pytorch_filename']}, FP16 CUDA).",
                        "model_name": model_name,
                        "scale_factor": scale_factor,
                        "requested_device": device,
                        "device": "cuda",
                        "runtime": "pytorch",
                        "engine_used": "SOTA_Neural_Image",
                        "provider_used": "PyTorch CUDA",
                        "providers": [],
                        "provider_fallback": False,
                        "device_name": model_status["device_name"],
                        "execution_provider": "PyTorch CUDA",
                        **geometry,
                        "model_path": str(pt_path),
                        "latency_ms": (time.perf_counter() - started) * 1000.0,
                    }
                except Exception as exc:
                    logger.warning(
                        "%s PyTorch inference failed, falling back to OpenCV: %s: %s",
                        model_name,
                        type(exc).__name__,
                        exc,
                    )
                    if "out of memory" in str(exc).lower() or isinstance(exc, MemoryError):
                        if strict_neural:
                            raise RuntimeError(f"{model_name} PyTorch inference OOM: {exc}") from exc
                        return _fallback_result(
                            image_bgr,
                            model_name,
                            scale_factor,
                            device,
                            "out_of_memory",
                            started,
                            error_detail=str(exc),
                        )
                    neural_fallback_reason = (
                        f"pytorch_checkpoint_unsupported:{type(exc).__name__}"
                    )
                    return _fallback_result(
                        image_bgr,
                        model_name,
                        scale_factor,
                        device,
                        neural_fallback_reason,
                        started,
                        error_detail=str(exc),
                    )
        return _fallback_result(
            image_bgr,
            model_name,
            scale_factor,
            device,
            "weights_missing",
            started,
        )
    if not model_status["integrity_valid"]:
        return _fallback_result(
            image_bgr,
            model_name,
            scale_factor,
            device,
            "weights_checksum_mismatch",
            started,
        )

    providers = [
        provider for provider in model_status["providers"]
        if provider == "CPUExecutionProvider" or device == "cuda"
    ]
    if not providers:
        if strict_neural:
            raise RuntimeError(f"No ONNX Runtime providers available for {model_name}")
        return _fallback_result(
            image_bgr,
            model_name,
            scale_factor,
            device,
            "onnxruntime_unavailable",
            started,
        )

    session = None
    active_providers = list(providers)
    adaptive_config = _get_vram_adaptive_onnx_config()

    def _supports_adaptive_provider_options() -> bool:
        try:
            return "provider_options" in inspect.signature(
                get_vision_inference_session
            ).parameters
        except (TypeError, ValueError):
            return False

    try:
        session_kwargs: Dict[str, Any] = {}
        if "CUDAExecutionProvider" in providers and _supports_adaptive_provider_options():
            session_kwargs["provider_options"] = {
                "CUDAExecutionProvider": adaptive_config["cuda_provider_options"]
            }
        session = get_vision_inference_session(
            model_path,
            providers,
            external_data=MODEL_REGISTRY[model_name].get("external_data"),
            **session_kwargs,
        )
        restored_bgr, geometry = _restore_with_session(
            session, image_bgr, scale_factor, model_name, adaptive_config=adaptive_config
        )
    except ImageMemoryError:
        raise
    except MemoryError as exc:
        logger.warning(
            "%s ONNX inference failed: %s: %s",
            model_name,
            type(exc).__name__,
            exc,
        )
        if strict_neural:
            raise RuntimeError(f"{model_name} ONNX inference OOM: {exc}") from exc
        return _fallback_result(
            image_bgr,
            model_name,
            scale_factor,
            device,
            "out_of_memory",
            started,
            error_detail=str(exc),
        )
    except Exception as exc:
        logger.warning(
            "%s ONNX inference failed: %s: %s",
            model_name,
            type(exc).__name__,
            exc,
        )
        session_providers: list[str] = []
        if session is not None:
            try:
                session_providers = [str(p) for p in session.get_providers()]
            except Exception:
                session_providers = []
        cuda_active = "CUDAExecutionProvider" in session_providers or (
            not session_providers
            and ("CUDAExecutionProvider" in providers or device == "cuda")
        )
        if not cuda_active:
            if strict_neural:
                raise RuntimeError(f"{model_name} inference failed: {type(exc).__name__}: {exc}") from exc
            return _fallback_result(
                image_bgr,
                model_name,
                scale_factor,
                device,
                f"inference_error:{type(exc).__name__}",
                started,
                error_detail=str(exc),
            )
        try:
            try:
                session = get_vision_inference_session(
                    model_path,
                    ["CPUExecutionProvider"],
                    external_data=MODEL_REGISTRY[model_name].get("external_data"),
                )
            except Exception as create_exc:
                logger.warning(
                    "%s CPU ONNX session creation failed, retrying with ort.InferenceSession: %s: %s",
                    model_name,
                    type(create_exc).__name__,
                    create_exc,
                )
                import onnxruntime as ort

                session = ort.InferenceSession(
                    str(model_path), providers=["CPUExecutionProvider"]
                )
            active_providers = ["CPUExecutionProvider"]
            restored_bgr, geometry = _restore_with_session(
                session, image_bgr, scale_factor, model_name, adaptive_config=adaptive_config
            )
        except ImageMemoryError:
            raise
        except MemoryError as cpu_exc:
            logger.warning(
                "%s ONNX CPU retry failed: %s: %s",
                model_name,
                type(cpu_exc).__name__,
                cpu_exc,
            )
            if strict_neural:
                raise RuntimeError(f"{model_name} ONNX inference OOM: {cpu_exc}") from cpu_exc
            return _fallback_result(
                image_bgr,
                model_name,
                scale_factor,
                device,
                "out_of_memory",
                started,
                error_detail=str(cpu_exc),
            )
        except Exception as cpu_exc:
            logger.warning(
                "%s ONNX CPU retry failed: %s: %s",
                model_name,
                type(cpu_exc).__name__,
                cpu_exc,
            )
            if strict_neural:
                raise RuntimeError(f"{model_name} inference failed: {type(cpu_exc).__name__}: {cpu_exc}") from cpu_exc
            return _fallback_result(
                image_bgr,
                model_name,
                scale_factor,
                device,
                f"inference_error:{type(cpu_exc).__name__}",
                started,
                error_detail=str(cpu_exc),
            )

    try:
        actual_providers = [str(p) for p in session.get_providers()]
    except Exception:
        actual_providers = []
    if not actual_providers:
        actual_providers = list(active_providers)
    primary_provider = actual_providers[0] if actual_providers else "unavailable"
    actual_device = "cuda" if primary_provider == "CUDAExecutionProvider" else "cpu"
    provider_fallback = device == "cuda" and actual_device == "cpu"
    message = f"Applied {model_name} using ONNX Runtime ({primary_provider})."
    if provider_fallback:
        message += " CUDA was requested; ONNX used CPU instead."
    return {
        "image_bgr": restored_bgr,
        "status": "success",
        "neural_applied": True,
        "fallback_applied": False,
        "fallback_reason": None,
        "neural_fallback_reason": None,
        "message": message,
        "model_name": model_name,
        "scale_factor": scale_factor,
        "requested_device": device,
        "device": actual_device,
        "runtime": "onnxruntime",
        "engine_used": "SOTA_Neural_Image",
        "provider_used": primary_provider,
        "providers": actual_providers,
        "provider_fallback": provider_fallback,
        "device_name": model_status["device_name"] if actual_device == "cuda" else "CPU Host",
        "execution_provider": primary_provider,
        **geometry,
        "tile_size_used": geometry.get("tile_size_used", adaptive_config["tile_size"]),
        "vram_budget_mb": geometry.get("vram_budget_mb", adaptive_config["vram_budget_mb"]),
        "arena_limit_bytes": geometry.get("arena_limit_bytes", adaptive_config["arena_limit_bytes"]),
        "model_path": str(model_path),
        "latency_ms": (time.perf_counter() - started) * 1000.0,
    }
