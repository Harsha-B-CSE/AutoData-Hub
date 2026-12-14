"""Dual-metric temporal blur classification using Laplacian variance & Farneback optical flow."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import cv2
import numpy as np

from modules.image.sharpness_evaluator import evaluate_sharpness_laplacian


def _to_gray_uint8(frame_bgr: np.ndarray) -> np.ndarray:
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
    return gray


def compute_farneback_flow_magnitude(
    prev_frame_bgr: np.ndarray,
    curr_frame_bgr: np.ndarray,
    *,
    max_flow_dim: int = 320,
) -> Dict[str, float]:
    """Compute dense Farneback optical flow magnitude statistics between frames."""
    prev_gray = _to_gray_uint8(prev_frame_bgr)
    curr_gray = _to_gray_uint8(curr_frame_bgr)
    if prev_gray.shape != curr_gray.shape:
        curr_gray = cv2.resize(
            curr_gray,
            (prev_gray.shape[1], prev_gray.shape[0]),
            interpolation=cv2.INTER_AREA,
        )

    height, width = prev_gray.shape[:2]
    longest = max(height, width)
    scale = 1.0
    if longest > max_flow_dim > 0:
        scale = float(max_flow_dim) / float(longest)
        target_size = (
            max(8, int(round(width * scale))),
            max(8, int(round(height * scale))),
        )
        prev_small = cv2.resize(prev_gray, target_size, interpolation=cv2.INTER_AREA)
        curr_small = cv2.resize(curr_gray, target_size, interpolation=cv2.INTER_AREA)
    else:
        prev_small = prev_gray
        curr_small = curr_gray

    flow = cv2.calcOpticalFlowFarneback(
        prev_small,
        curr_small,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0,
    )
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
) -> Dict[str, Any]:
    """Distinguish dynamic motion blur from static defocus blur."""
    sharpness = evaluate_sharpness_laplacian(
        curr_frame_bgr, threshold=sharpness_threshold
    )
    lap_var = float(sharpness["laplacian_variance"])
    is_blurry = bool(sharpness["is_blurry"])

    if prev_frame_bgr is not None:
        flow_stats = compute_farneback_flow_magnitude(prev_frame_bgr, curr_frame_bgr)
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
    optical flow (Farneback on ``<= max_flow_dim`` grayscale proxy frames),
    warps ``prev_restored_bgr`` into the current frame's coordinate grid
    with ``cv2.remap``, and blends ``curr_restored_bgr`` with the warped
    previous frame using an adaptive temporal weight. Scene cuts reset the
    blend weight to 0.0 so ghosting never appears across hard cuts.
    """

    def __init__(
        self,
        blend_alpha: float = 0.6,
        max_flow_dim: int = 320,
        scene_cut_residual_threshold: float = 32.0,
        scene_cut_pixel_fraction: float = 0.5,
        scene_cut_correlation_threshold: float = 0.5,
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
        # O(1) telemetry: integers/floats only, never frame buffers.
        self.steps = 0
        self.blend_steps = 0
        self.scene_cut_steps = 0
        self._effective_alpha_sum = 0.0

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
        prev_gray: np.ndarray,
        curr_gray: np.ndarray,
        target_size: tuple[int, int],
    ) -> tuple[np.ndarray, np.ndarray] | None:
        try:
            prev_small, curr_small, scale_x, scale_y = _flow_proxy_pair(
                prev_gray, curr_gray, self.max_flow_dim
            )
            flow = cv2.calcOpticalFlowFarneback(
                prev_small,
                curr_small,
                None,
                pyr_scale=0.5,
                levels=3,
                winsize=15,
                iterations=3,
                poly_n=5,
                poly_sigma=1.2,
                flags=0,
            )
        except cv2.error:
            return None
        if flow is None or flow.ndim != 3 or flow.shape[:2] != curr_small.shape[:2]:
            return None
        # The proxy flow is in downscaled pixels; rescale both the vectors and
        # the sampling grid to the full-resolution current frame.
        width, height = target_size
        fx = cv2.resize(
            flow[..., 0] / max(scale_x, 1e-6),
            (width, height),
            interpolation=cv2.INTER_LINEAR,
        )
        fy = cv2.resize(
            flow[..., 1] / max(scale_y, 1e-6),
            (width, height),
            interpolation=cv2.INTER_LINEAR,
        )
        return fx, fy

    def step(self, prev_restored_bgr: np.ndarray, curr_restored_bgr: np.ndarray) -> np.ndarray:
        """Blend ``curr_restored_bgr`` with ``prev_restored_bgr`` warped into its grid."""
        prev = self._validate_frame(prev_restored_bgr, "prev_restored_bgr")
        curr = self._validate_frame(curr_restored_bgr, "curr_restored_bgr")
        if prev.shape != curr.shape:
            curr = cv2.resize(
                curr, (prev.shape[1], prev.shape[0]), interpolation=cv2.INTER_AREA
            )

        height, width = curr.shape[:2]
        prev_gray = _to_gray_uint8(prev)
        curr_gray = _to_gray_uint8(curr)
        flow_maps = self._estimate_flow_maps(prev_gray, curr_gray, (width, height))

        if flow_maps is None:
            warped_prev = prev
        else:
            fx, fy = flow_maps
            map_x = np.arange(width, dtype=np.float32)[None, :] - fx
            map_y = np.arange(height, dtype=np.float32)[:, None] - fy
            warped_prev = cv2.remap(
                prev,
                map_x,
                map_y,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )

        diff = cv2.absdiff(curr, warped_prev).astype(np.float32)
        residual = diff.mean(axis=2) if diff.ndim == 3 else diff
        threshold = self.scene_cut_residual_threshold
        mean_residual = float(residual.mean()) if residual.size else 0.0
        high_fraction = (
            float(np.mean(residual > threshold)) if residual.size else 0.0
        )
        # Photometric residual catches brightness/exposure cuts; structural
        # correlation catches low-contrast hard cuts between unrelated scenes.
        aligned_correlation = _normalized_gray_correlation(curr, warped_prev)
        scene_cut = (
            mean_residual > threshold
            or high_fraction > self.scene_cut_pixel_fraction
            or aligned_correlation < self.scene_cut_correlation_threshold
        )

        self.steps += 1
        if scene_cut:
            # Reset the adaptive weight so no ghosting survives a hard cut.
            alpha = np.zeros((height, width), dtype=np.float32)
            self.scene_cut_steps += 1
        else:
            # Pixel-wise confidence: occluded/disoccluded detail fades toward
            # the current frame while photometrically consistent texture keeps
            # the motion-compensated temporal blend.
            confidence = np.clip(1.0 - residual / threshold, 0.0, 1.0)
            alpha = self.blend_alpha * confidence
            self.blend_steps += 1
        self._effective_alpha_sum += float(alpha.mean()) if alpha.size else 0.0

        if curr.ndim == 3:
            alpha3 = alpha[:, :, None]
            blended = (
                warped_prev.astype(np.float32) * alpha3
                + curr.astype(np.float32) * (1.0 - alpha3)
            )
        else:
            blended = (
                warped_prev.astype(np.float32) * alpha
                + curr.astype(np.float32) * (1.0 - alpha)
            )
        return np.clip(np.rint(blended), 0, 255).astype(np.uint8)

    # Alias kept for callers that prefer the "process" verb.
    process = step
