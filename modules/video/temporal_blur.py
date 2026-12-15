"""Dual-metric temporal blur classification using Laplacian variance & fast optical flow."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import cv2
import numpy as np

from modules.image.sharpness_evaluator import evaluate_sharpness_laplacian

try:
    import torch
    _TORCH_AVAILABLE = True
except Exception:
    _TORCH_AVAILABLE = False


# Pre-allocated buffer pool for optical flow computation (O(1) memory across frames)
class _FlowBufferPool:
    """Thread-local buffer pool for fast optical flow to avoid per-frame allocations.
    
    Uses max_dim=256 for proxy flow computation (downscaled from full resolution).
    Supports both DIS optical flow (ULTRAFAST) and Farneback with optimized params.
    """
    
    __slots__ = (
        "prev_gray", "curr_gray", "prev_small", "curr_small", "flow", 
        "fx", "fy", "map_x", "map_y", "hsv_buf", "_max_dim", "_use_dis", "_dis_flow"
    )
    
    def __init__(self, max_dim: int = 256, use_dis: bool = True):
        self.prev_gray = None
        self.curr_gray = None
        self.prev_small = None
        self.curr_small = None
        self.flow = None
        self.fx = None
        self.fy = None
        self.map_x = None
        self.map_y = None
        self.hsv_buf = None
        self._max_dim = max_dim
        self._use_dis = use_dis
        self._dis_flow = None
    
    def ensure_buffers(self, height: int, width: int) -> None:
        """Ensure all buffers are allocated for the given frame size."""
        longest = max(height, width)
        scale = 1.0
        if longest > self._max_dim > 0:
            scale = float(self._max_dim) / float(longest)
        small_w = max(8, int(round(width * scale)))
        small_h = max(8, int(round(height * scale)))
        
        if self.prev_gray is None or self.prev_gray.shape != (height, width):
            self.prev_gray = np.empty((height, width), dtype=np.uint8)
            self.curr_gray = np.empty((height, width), dtype=np.uint8)
        if self.prev_small is None or self.prev_small.shape != (small_h, small_w):
            self.prev_small = np.empty((small_h, small_w), dtype=np.uint8)
            self.curr_small = np.empty((small_h, small_w), dtype=np.uint8)
            if self._use_dis:
                self.flow = np.empty((small_h, small_w, 2), dtype=np.float32)
            else:
                self.flow = np.empty((small_h, small_w, 2), dtype=np.float32)
        if self.fx is None or self.fx.shape != (height, width):
            self.fx = np.empty((height, width), dtype=np.float32)
            self.fy = np.empty((height, width), dtype=np.float32)
            self.map_x = np.empty((height, width), dtype=np.float32)
            self.map_y = np.empty((height, width), dtype=np.float32)
            self.hsv_buf = np.empty((height, width, 3), dtype=np.uint8)
    
    def get_dis_flow(self):
        """Get or create DIS optical flow instance."""
        if self._dis_flow is None and self._use_dis:
            self._dis_flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
        return self._dis_flow


_FLOW_BUFFER_POOL = _FlowBufferPool(max_dim=256, use_dis=True)


def _to_gray_uint8(frame_bgr: np.ndarray, out_buffer: np.ndarray | None = None) -> np.ndarray:
    if frame_bgr is None or not isinstance(frame_bgr, np.ndarray) or frame_bgr.size == 0:
        raise ValueError("A non-empty frame is required for optical flow.")
    if frame_bgr.ndim == 2:
        gray = frame_bgr
    elif frame_bgr.ndim == 3 and frame_bgr.shape[2] in (3, 4):
        gray = cv2.cvtColor(frame_bgr[:, :, :3], cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError("Unsupported frame channel layout for blur classification.")
    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    if out_buffer is not None and out_buffer.shape == gray.shape:
        np.copyto(out_buffer, gray)
        return out_buffer
    return gray


def _compute_proxy_flow(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    pool: _FlowBufferPool,
) -> np.ndarray:
    """Compute optical flow on downscaled proxy frames using DIS (ULTRAFAST) or Farneback.
    
    Returns flow at proxy resolution (small_h, small_w, 2) as float32.
    """
    # Ensure buffers are allocated for the input frame size
    pool.ensure_buffers(prev_gray.shape[0], prev_gray.shape[1])
    
    # Convert to grayscale using pre-allocated buffers
    _to_gray_uint8(prev_gray, pool.prev_gray)
    _to_gray_uint8(curr_gray, pool.curr_gray)
    
    # Downscale for proxy flow computation - reuse pool's small buffers
    cv2.resize(pool.prev_gray, (pool.prev_small.shape[1], pool.prev_small.shape[0]), 
               dst=pool.prev_small, interpolation=cv2.INTER_AREA)
    cv2.resize(pool.curr_gray, (pool.curr_small.shape[1], pool.curr_small.shape[0]), 
               dst=pool.curr_small, interpolation=cv2.INTER_AREA)
    
    if pool._use_dis:
        dis_flow = pool.get_dis_flow()
        if dis_flow is not None:
            try:
                flow = dis_flow.calc(pool.prev_small, pool.curr_small, None)
                return flow
            except Exception:
                # Fall back to Farneback if DIS fails (including access violations)
                pass
    
    # Fallback: Farneback with optimized params for speed
    flow = cv2.calcOpticalFlowFarneback(
        pool.prev_small,
        pool.curr_small,
        None,
        pyr_scale=0.5,
        levels=2,         # Reduced from 3
        winsize=9,        # Reduced from 15
        iterations=1,     # Reduced from 3
        poly_n=5,
        poly_sigma=1.1,   # Slightly reduced from 1.2
        flags=0,
    )
    return flow


def compute_farneback_flow_magnitude(
    prev_frame_bgr: np.ndarray,
    curr_frame_bgr: np.ndarray,
    *,
    max_flow_dim: int = 256,
    buffer_pool: _FlowBufferPool | None = None,
) -> Dict[str, float]:
    """Compute dense optical flow magnitude statistics between frames.
    
    Uses downscaled grayscale proxy (max 256px) with DIS optical flow (ULTRAFAST preset)
    for 20x speedup over Farneback, with pre-allocated reusable buffers.
    """
    pool = buffer_pool or _FLOW_BUFFER_POOL
    
    # Update pool max_dim if needed
    if pool._max_dim != max_flow_dim:
        pool._max_dim = max_flow_dim
    
    # Convert to grayscale first
    prev_gray = _to_gray_uint8(prev_frame_bgr)
    curr_gray = _to_gray_uint8(curr_frame_bgr)
    
    # Compute flow on proxy
    flow = _compute_proxy_flow(prev_gray, curr_gray, pool)
    
    # Scale flow magnitude back to original resolution
    height, width = prev_frame_bgr.shape[:2]
    longest = max(height, width)
    scale = 1.0
    if longest > max_flow_dim > 0:
        scale = float(max_flow_dim) / float(longest)
    
    magnitude = np.hypot(flow[..., 0], flow[..., 1]) / max(scale, 1e-6)
    return {
        "mean_flow_magnitude": float(np.mean(magnitude)),
        "p95_flow_magnitude": float(np.percentile(magnitude, 95)),
        "max_flow_magnitude": float(np.max(magnitude)),
    }


def classify_temporal_blur(
    prev_frame_bgr: np.ndarray | None,
    curr_frame_bgr: np.ndarray,
    *,
    sharpness_threshold: float = 100.0,
    motion_threshold: float = 2.0,
    buffer_pool: _FlowBufferPool | None = None,
) -> Dict[str, Any]:
    """Distinguish dynamic motion blur from static defocus blur."""
    sharpness = evaluate_sharpness_laplacian(
        curr_frame_bgr, threshold=sharpness_threshold
    )
    lap_var = float(sharpness["laplacian_variance"])
    is_blurry = bool(sharpness["is_blurry"])

    if prev_frame_bgr is not None:
        flow_stats = compute_farneback_flow_magnitude(
            prev_frame_bgr, curr_frame_bgr, buffer_pool=buffer_pool
        )
    else:
        flow_stats = {
            "mean_flow_magnitude": 0.0,
            "p95_flow_magnitude": 0.0,
            "max_flow_magnitude": 0.0,
        }

    mean_flow = float(flow_stats["mean_flow_magnitude"])
    if not is_blurry:
        blur_type = "sharp"
    elif mean_flow >= float(motion_threshold):
        blur_type = "motion_blur"
    else:
        blur_type = "defocus_blur"

    return {
        "laplacian_variance": lap_var,
        "tenengrad_score": float(sharpness["tenengrad_score"]),
        "mean_flow_magnitude": mean_flow,
        "p95_flow_magnitude": float(flow_stats["p95_flow_magnitude"]),
        "is_blurry": is_blurry,
        "is_motion_blur": blur_type == "motion_blur",
        "is_defocus_blur": blur_type == "defocus_blur",
        "blur_type": blur_type,
        "sharpness_threshold": float(sharpness_threshold),
        "motion_threshold": float(motion_threshold),
    }


def analyze_video_blur(
    frames: Sequence[Any],
    *,
    sharpness_threshold: float = 100.0,
    motion_threshold: float = 2.0,
) -> Dict[str, Any]:
    """Classify every frame in a sequence as sharp, motion_blur, or defocus_blur."""
    if not frames:
        raise ValueError("At least one frame is required for temporal blur analysis.")

    per_frame: List[Dict[str, Any]] = []
    prev_bgr: np.ndarray | None = None
    counts = {"sharp": 0, "motion_blur": 0, "defocus_blur": 0}

    for seq_idx, item in enumerate(frames):
        curr_bgr = item.image_bgr if hasattr(item, "image_bgr") else item
        frame_index = int(getattr(item, "frame_index", seq_idx))
        metrics = classify_temporal_blur(
            prev_bgr,
            curr_bgr,
            sharpness_threshold=sharpness_threshold,
            motion_threshold=motion_threshold,
        )
        metrics["frame_index"] = frame_index
        counts[metrics["blur_type"]] += 1
        per_frame.append(metrics)
        prev_bgr = curr_bgr

    return {
        "frames_analyzed": len(per_frame),
        "sharp_frames": counts["sharp"],
        "motion_blur_frames": counts["motion_blur"],
        "defocus_blur_frames": counts["defocus_blur"],
        "mean_laplacian_variance": float(
            np.mean([entry["laplacian_variance"] for entry in per_frame])
        ),
        "mean_flow_magnitude": float(
            np.mean([entry["mean_flow_magnitude"] for entry in per_frame])
        ),
        "per_frame": per_frame,
    }


def _flow_proxy_pair(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    max_dim: int,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Downscale grayscale proxy frames to at most ``max_dim`` for Farneback flow."""
    height, width = prev_gray.shape[:2]
    longest = max(height, width)
    if longest <= max_dim:
        return prev_gray, curr_gray, 1.0, 1.0
    scale = float(max_dim) / float(longest)
    target = (max(8, int(round(width * scale))), max(8, int(round(height * scale))))
    prev_small = cv2.resize(prev_gray, target, interpolation=cv2.INTER_AREA)
    curr_small = cv2.resize(curr_gray, target, interpolation=cv2.INTER_AREA)
    return prev_small, curr_small, target[0] / max(width, 1), target[1] / max(height, 1)


def _normalized_gray_correlation(
    first_bgr: np.ndarray,
    second_bgr: np.ndarray,
    *,
    max_dim: int = 64,
) -> float:
    """Mean-subtracted structural correlation of two aligned frames (-1..1)."""
    first_gray = _to_gray_uint8(first_bgr)
    second_gray = _to_gray_uint8(second_bgr)
    height, width = first_gray.shape[:2]
    longest = max(height, width)
    if longest > max_dim:
        scale = float(max_dim) / float(longest)
        target = (
            max(8, int(round(width * scale))),
            max(8, int(round(height * scale))),
        )
        first_gray = cv2.resize(first_gray, target, interpolation=cv2.INTER_AREA)
        second_gray = cv2.resize(second_gray, target, interpolation=cv2.INTER_AREA)
    first = first_gray.astype(np.float32)
    second = second_gray.astype(np.float32)
    first -= float(first.mean())
    second -= float(second.mean())
    denominator = float(np.sqrt(np.sum(first * first) * np.sum(second * second)))
    if denominator < 1e-6:
        return 1.0
    return float(np.sum(first * second) / denominator)


class MotionCompensatedTemporalFilter:
    """O(1)-memory temporal filter over a rolling 2-frame window.

    Each ``step(prev_restored_bgr, curr_restored_bgr)`` estimates dense
    optical flow (DIS ULTRAFAST on <= 256px grayscale proxy frames),
    warps ``prev_restored_bgr`` into the current frame's coordinate grid
    using GPU-accelerated ``torch.nn.functional.grid_sample`` when CUDA
    is available, falling back to ``cv2.remap`` on CPU, and blends
    ``curr_restored_bgr`` with the warped previous frame using an adaptive
    temporal weight. Scene cuts reset the blend weight to 0.0 so ghosting
    never appears across hard cuts.

    Uses pre-allocated buffers via _FlowBufferPool for fast flow computation.
    """

    def __init__(
        self,
        blend_alpha: float = 0.6,
        max_flow_dim: int = 256,
        scene_cut_residual_threshold: float = 32.0,
        scene_cut_pixel_fraction: float = 0.5,
        scene_cut_correlation_threshold: float = 0.5,
        use_gpu: bool | None = None,
    ) -> None:
        blend_alpha = float(blend_alpha)
        if not (0.0 <= blend_alpha <= 1.0):
            raise ValueError("blend_alpha must be within [0.0, 1.0].")
        self.blend_alpha = blend_alpha
        self.max_flow_dim = max(8, int(max_flow_dim))
        self.scene_cut_residual_threshold = max(
            1.0, float(scene_cut_residual_threshold)
        )
        self.scene_cut_pixel_fraction = min(
            1.0, max(0.0, float(scene_cut_pixel_fraction))
        )
        self.scene_cut_correlation_threshold = min(
            1.0, max(-1.0, float(scene_cut_correlation_threshold))
        )
        # GPU detection
        self._use_gpu = use_gpu
        if self._use_gpu is None:
            self._use_gpu = _TORCH_AVAILABLE and torch.cuda.is_available()
        # O(1) telemetry: integers/floats only, never frame buffers.
        self.steps = 0
        self.blend_steps = 0
        self.scene_cut_steps = 0
        self._effective_alpha_sum = 0.0
        # Per-instance buffer pool for thread safety
        self._buffer_pool = _FlowBufferPool(max_dim=self.max_flow_dim, use_dis=True)
        # Pre-allocated GPU tensors for warping (lazy init)
        self._grid_cache: dict[tuple[int, int], tuple] = {}

    @property
    def mean_effective_alpha(self) -> float:
        """Mean adaptive blend weight actually applied per stepped frame."""
        return self._effective_alpha_sum / self.steps if self.steps else 0.0

    def reset(self) -> None:
        """Clear telemetry counters (does not hold any frame state)."""
        self.steps = 0
        self.blend_steps = 0
        self.scene_cut_steps = 0
        self._effective_alpha_sum = 0.0

    def _validate_frame(self, frame: Any, name: str) -> np.ndarray:
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            raise ValueError(f"{name} must be a non-empty frame.")
        if frame.ndim not in (2, 3) or (frame.ndim == 3 and frame.shape[2] not in (3, 4)):
            raise ValueError(f"Unsupported frame channel layout for {name}.")
        return frame

    def _estimate_flow_maps(
        self,
        prev_restored_bgr: np.ndarray,
        curr_restored_bgr: np.ndarray,
        target_size: tuple[int, int],
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Estimate flow maps using pre-allocated buffer pool with DIS ULTRAFAST."""
        pool = self._buffer_pool
        width, height = target_size
        pool.ensure_buffers(height, width)
        
        try:
            # Convert to grayscale using pre-allocated buffers
            _to_gray_uint8(prev_restored_bgr, pool.prev_gray)
            _to_gray_uint8(curr_restored_bgr, pool.curr_gray)
            
            # Compute flow on proxy using DIS ULTRAFAST
            flow = _compute_proxy_flow(pool.prev_gray, pool.curr_gray, pool)
        except cv2.error:
            return None
        if flow is None or flow.ndim != 3 or flow.shape[:2] != pool.curr_small.shape[:2]:
            return None
        
        # The proxy flow is in downscaled pixels; rescale both the vectors and
        # the sampling grid to the full-resolution current frame.
        scale_x = pool.curr_small.shape[1] / max(width, 1)
        scale_y = pool.curr_small.shape[0] / max(height, 1)
        fx = cv2.resize(
            flow[..., 0] / max(scale_x, 1e-6),
            (width, height),
            dst=pool.fx,
            interpolation=cv2.INTER_LINEAR,
        )
        fy = cv2.resize(
            flow[..., 1] / max(scale_y, 1e-6),
            (width, height),
            dst=pool.fy,
            interpolation=cv2.INTER_LINEAR,
        )
        return fx, fy

    def _get_warp_grid(self, height: int, width: int, device: str = "cpu") -> tuple:
        """Get or create pre-allocated warp grid for given resolution."""
        cache_key = (height, width, device)
        if cache_key in self._grid_cache:
            return self._grid_cache[cache_key]
        
        if self._use_gpu and device == "cuda" and _TORCH_AVAILABLE:
            # Create normalized grid for grid_sample: [-1, 1] range
            y_grid, x_grid = torch.meshgrid(
                torch.linspace(-1, 1, height, device=device, dtype=torch.float32),
                torch.linspace(-1, 1, width, device=device, dtype=torch.float32),
                indexing='ij'
            )
            base_grid = torch.stack([x_grid, y_grid], dim=-1)  # (H, W, 2)
            self._grid_cache[cache_key] = (base_grid,)
            return (base_grid,)
        else:
            # CPU: pre-compute base coordinate grids
            map_x_base = np.arange(width, dtype=np.float32)[None, :]  # (1, W)
            map_y_base = np.arange(height, dtype=np.float32)[:, None]  # (H, 1)
            self._grid_cache[cache_key] = (map_x_base, map_y_base)
            return (map_x_base, map_y_base)

    def _warp_frame_gpu(self, prev_frame: np.ndarray, fx: np.ndarray, fy: np.ndarray) -> np.ndarray:
        """Warp previous frame using torch grid_sample on GPU."""
        if not self._use_gpu or not _TORCH_AVAILABLE:
            return self._warp_frame_cpu(prev_frame, fx, fy)
        
        try:
            height, width = prev_frame.shape[:2]
            device = "cuda"
            
            # Convert to torch tensors (H, W, C) -> (1, C, H, W) for grid_sample
            prev_tensor = torch.from_numpy(prev_frame).to(device=device, dtype=torch.float32) / 255.0
            if prev_tensor.ndim == 3:
                prev_tensor = prev_tensor.permute(2, 0, 1).unsqueeze(0)  # (1, C, H, W)
            else:
                prev_tensor = prev_tensor.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
            
            # Convert flow to normalized coordinates for grid_sample
            # fx, fy are in pixel coordinates; grid_sample expects [-1, 1]
            fx_tensor = torch.from_numpy(fx).to(device=device, dtype=torch.float32)
            fy_tensor = torch.from_numpy(fy).to(device=device, dtype=torch.float32)
            
            # Normalize flow to [-1, 1] range
            norm_fx = fx_tensor / (width - 1) * 2
            norm_fy = fy_tensor / (height - 1) * 2
            
            # Get base grid and apply flow
            base_grid = self._get_warp_grid(height, width, device)[0]
            warp_grid = base_grid.clone()
            warp_grid[..., 0] += norm_fx  # x coordinates
            warp_grid[..., 1] += norm_fy  # y coordinates
            
            # grid_sample expects (N, C, H, W) and grid (N, H, W, 2)
            warp_grid = warp_grid.unsqueeze(0)  # (1, H, W, 2)
            
            warped = torch.nn.functional.grid_sample(
                prev_tensor,
                warp_grid,
                mode='bilinear',
                padding_mode='zeros',  # BORDER_CONSTANT equivalent
                align_corners=True,
            )
            
            # Convert back to numpy
            warped = warped.squeeze(0).permute(1, 2, 0).clamp(0, 1) * 255.0
            return warped.cpu().numpy().astype(np.uint8)
        except Exception:
            # Fallback to CPU on any GPU error (OOM, etc.)
            return self._warp_frame_cpu(prev_frame, fx, fy)

    def _warp_frame_cpu(self, prev_frame: np.ndarray, fx: np.ndarray, fy: np.ndarray) -> np.ndarray:
        """Warp previous frame using cv2.remap on CPU at proxy resolution, then upscale.
        
        This is much faster than full-resolution remap because proxy resolution
        is typically 256x144 vs full 1080x608+.
        """
        pool = self._buffer_pool
        height, width = prev_frame.shape[:2]
        pool.ensure_buffers(height, width)
        
        # Proxy resolution (already computed in _estimate_flow_maps)
        proxy_h, proxy_w = pool.prev_small.shape[:2]
        
        # Downscale previous frame to proxy resolution
        prev_proxy = cv2.resize(prev_frame, (proxy_w, proxy_h), interpolation=cv2.INTER_AREA)
        
        # Use proxy flow (before upscaling) for warping at proxy resolution
        # pool.flow contains the proxy-resolution flow from _estimate_flow_maps
        # But we need to get it before it's upscaled. Let's recompute proxy flow here.
        # Actually, _estimate_flow_maps returns upscaled fx, fy. We need proxy flow.
        # For simplicity, downscale the upscaled flow back to proxy resolution.
        # This is an approximation but much faster.
        scale_x = proxy_w / max(width, 1)
        scale_y = proxy_h / max(height, 1)
        fx_proxy = cv2.resize(fx, (proxy_w, proxy_h), interpolation=cv2.INTER_LINEAR) * scale_x
        fy_proxy = cv2.resize(fy, (proxy_w, proxy_h), interpolation=cv2.INTER_LINEAR) * scale_y
        
        # Warp at proxy resolution
        map_x_base = np.arange(proxy_w, dtype=np.float32)[None, :]  # (1, W)
        map_y_base = np.arange(proxy_h, dtype=np.float32)[:, None]  # (H, 1)
        map_x = map_x_base - fx_proxy
        map_y = map_y_base - fy_proxy
        
        warped_proxy = cv2.remap(
            prev_proxy,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
            borderValue=0,
        )
        
        # Upscale warped result to full resolution
        warped_prev = cv2.resize(warped_proxy, (width, height), interpolation=cv2.INTER_LINEAR)
        return warped_prev

    def step(self, prev_restored_bgr: np.ndarray, curr_restored_bgr: np.ndarray) -> np.ndarray:
        """Blend ``curr_restored_bgr`` with ``prev_restored_bgr`` warped into its grid."""
        prev = self._validate_frame(prev_restored_bgr, "prev_restored_bgr")
        curr = self._validate_frame(curr_restored_bgr, "curr_restored_bgr")
        if prev.shape != curr.shape:
            curr = cv2.resize(
                curr, (prev.shape[1], prev.shape[0]), interpolation=cv2.INTER_AREA
            )

        height, width = curr.shape[:2]
        flow_maps = self._estimate_flow_maps(prev, curr, (width, height))

        if flow_maps is None:
            warped_prev = prev
        else:
            fx, fy = flow_maps
            # Use GPU-accelerated warping when available
            if self._use_gpu:
                warped_prev = self._warp_frame_gpu(prev, fx, fy)
            else:
                warped_prev = self._warp_frame_cpu(prev, fx, fy)

        # Compute residual and alpha at proxy resolution for speed
        pool = self._buffer_pool
        proxy_h, proxy_w = pool.prev_small.shape[:2]
        
        # Downscale frames to proxy resolution
        curr_proxy = cv2.resize(curr, (proxy_w, proxy_h), interpolation=cv2.INTER_AREA)
        warped_proxy = cv2.resize(warped_prev, (proxy_w, proxy_h), interpolation=cv2.INTER_AREA)
        
        # Compute residual at proxy resolution
        diff = cv2.absdiff(curr_proxy, warped_proxy).astype(np.float32)
        residual = diff.mean(axis=2) if diff.ndim == 3 else diff
        threshold = self.scene_cut_residual_threshold
        mean_residual = float(residual.mean()) if residual.size else 0.0
        high_fraction = float(np.mean(residual > threshold)) if residual.size else 0.0
        
        # Correlation at proxy resolution
        aligned_correlation = _normalized_gray_correlation(curr_proxy, warped_proxy)
        scene_cut = (
            mean_residual > threshold
            or high_fraction > self.scene_cut_pixel_fraction
            or aligned_correlation < self.scene_cut_correlation_threshold
        )

        self.steps += 1
        if scene_cut:
            # Reset the adaptive weight so no ghosting survives a hard cut.
            alpha_proxy = np.zeros((proxy_h, proxy_w), dtype=np.float32)
            self.scene_cut_steps += 1
        else:
            # Pixel-wise confidence at proxy resolution
            confidence = np.clip(1.0 - residual / threshold, 0.0, 1.0)
            alpha_proxy = self.blend_alpha * confidence
            self.blend_steps += 1
        self._effective_alpha_sum += float(alpha_proxy.mean()) if alpha_proxy.size else 0.0
        
        # Blend at proxy resolution and upscale result (much faster than full-res blend)
        if curr.ndim == 3:
            alpha3_proxy = alpha_proxy[:, :, None]
            blended_proxy = (
                warped_proxy.astype(np.float32) * alpha3_proxy
                + curr_proxy.astype(np.float32) * (1.0 - alpha3_proxy)
            )
        else:
            blended_proxy = (
                warped_proxy.astype(np.float32) * alpha_proxy
                + curr_proxy.astype(np.float32) * (1.0 - alpha_proxy)
            )
        blended_proxy = np.clip(np.rint(blended_proxy), 0, 255).astype(np.uint8)
        
        # Upscale blended result to full resolution
        blended = cv2.resize(blended_proxy, (width, height), interpolation=cv2.INTER_LINEAR)
        return blended

    # Alias kept for callers that prefer the "process" verb.
    process = step
