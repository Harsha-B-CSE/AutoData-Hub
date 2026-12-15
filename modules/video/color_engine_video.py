"""Temporal color stabilization using Exponential Moving Average (EMA) gain smoothing."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Set

import cv2
import numpy as np

from modules.image.color_engine import (
    ColorTriplet,
    apply_color_grading,
    compute_white_balance_gains,
)


DEFAULT_EMA_ALPHA = 0.15
DEFAULT_EXPOSURE = 0.0
DEFAULT_CONTRAST = 1.0
DEFAULT_TEMPERATURE = 0.0
DEFAULT_TINT = 0.0
DEFAULT_GAMMA = 1.0
DEFAULT_SATURATION = 1.0


def _as_color_vector(value: float | Sequence[float], name: str) -> np.ndarray:
    """Return a (B, G, R) float vector from a scalar or three-value sequence."""
    array = np.asarray(value, dtype=np.float32)
    if array.ndim == 0:
        array = np.repeat(array, 3)
    if array.shape != (3,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite or a finite three-element BGR sequence.")
    return array.reshape(1, 1, 3)


def _apply_tone_adjustments(
    unit_bgr: np.ndarray,
    *,
    exposure: float = DEFAULT_EXPOSURE,
    contrast: float = DEFAULT_CONTRAST,
    temperature: float = DEFAULT_TEMPERATURE,
    tint: float = DEFAULT_TINT,
    gamma: float | Sequence[float] = DEFAULT_GAMMA,
    saturation: float = DEFAULT_SATURATION,
) -> np.ndarray:
    """Apply per-frame exposure, contrast, temperature, tint, gamma, and saturation.

    All operations are vectorized over one frame and allocate only frame-sized
    intermediates, so the streaming pipeline keeps its constant O(1) memory.
    """
    exposure_value = float(exposure)
    contrast_value = float(contrast)
    temperature_value = float(np.clip(float(temperature), -1.0, 1.0))
    tint_value = float(np.clip(float(tint), -1.0, 1.0))
    saturation_value = float(saturation)
    if not np.all(np.isfinite([exposure_value, contrast_value, saturation_value])):
        raise ValueError("Exposure, contrast, and saturation must be finite.")
    if contrast_value < 0.0 or saturation_value < 0.0:
        raise ValueError("Contrast and saturation must be non-negative.")

    unit = unit_bgr
    if exposure_value:
        unit = unit * (2.0 ** exposure_value)
    if temperature_value or tint_value:
        # BGR order: positive temperature warms (R up, B down); positive tint is magenta.
        gains = np.array(
            [
                1.0 - 0.25 * temperature_value + 0.10 * tint_value,
                1.0 - 0.10 * tint_value,
                1.0 + 0.25 * temperature_value + 0.10 * tint_value,
            ],
            dtype=np.float32,
        )
        unit = unit * gains.reshape(1, 1, 3)
    if contrast_value != 1.0:
        unit = (unit - 0.5) * contrast_value + 0.5
    gamma_vector = _as_color_vector(gamma, "gamma")
    gamma_vector = np.maximum(gamma_vector, 1e-3)
    if not np.allclose(gamma_vector, 1.0):
        unit = np.power(np.clip(unit, 0.0, 1.0), 1.0 / gamma_vector)
    if saturation_value != 1.0:
        luma = (
            unit[:, :, 0:1] * 0.0722
            + unit[:, :, 1:2] * 0.7152
            + unit[:, :, 2:3] * 0.2126
        )
        unit = luma + (unit - luma) * saturation_value
    return np.clip(unit, 0.0, 1.0)


class TemporalColorStabilizer:
    """Smooth per-frame white-balance gains via EMA (alpha=0.15) to eliminate flicker."""

    def __init__(
        self,
        alpha: float = DEFAULT_EMA_ALPHA,
        method: str = "gray_world",
        *,
        record_history: bool = True,
        wb_max_dim: int = 256,
    ) -> None:
        alpha_val = float(alpha)
        if not np.isfinite(alpha_val) or not (0.0 < alpha_val <= 1.0):
            raise ValueError("EMA smoothing factor alpha must lie in (0, 1].")
        self.alpha = alpha_val
        self.method = str(method or "gray_world")
        self._record_history = record_history
        self._ema_gains: np.ndarray | None = None
        self.gain_history: List[List[float]] = []
        self.wb_max_dim = max(64, int(wb_max_dim))

    def reset(self) -> None:
        self._ema_gains = None
        self.gain_history.clear()

    def step(
        self,
        frame_bgr: np.ndarray,
        *,
        is_scene_cut: bool = False,
        apply_grading: bool = False,
        lift: ColorTriplet = 0.0,
        gamma: ColorTriplet = 1.0,
        gain: ColorTriplet = 1.0,
        saturation: float = 1.0,
        preset: str = "Custom",
        exposure: float = DEFAULT_EXPOSURE,
        contrast: float = DEFAULT_CONTRAST,
        temperature: float = DEFAULT_TEMPERATURE,
        tint: float = DEFAULT_TINT,
    ) -> np.ndarray:
        """Compute smoothed gains g_t = alpha * g_raw + (1 - alpha) * g_{t-1} and apply."""
        if frame_bgr is None or not isinstance(frame_bgr, np.ndarray) or frame_bgr.size == 0:
            raise ValueError("A non-empty frame is required.")

        if str(self.method).strip().lower() == "none":
            smoothed_gains = np.ones(3, dtype=np.float32)
        else:
            # Downscale for white balance computation (10x speedup with negligible accuracy loss)
            h, w = frame_bgr.shape[:2]
            if max(h, w) > self.wb_max_dim:
                scale = self.wb_max_dim / max(h, w)
                wb_h, wb_w = int(h * scale), int(w * scale)
                frame_wb = cv2.resize(frame_bgr, (wb_w, wb_h), interpolation=cv2.INTER_AREA)
            else:
                frame_wb = frame_bgr
            raw_gains = compute_white_balance_gains(frame_wb, method=self.method)
            if self._ema_gains is None or is_scene_cut:
                smoothed_gains = raw_gains.copy()
            else:
                smoothed_gains = (
                    self.alpha * raw_gains + (1.0 - self.alpha) * self._ema_gains
                ).astype(np.float32)

        self._ema_gains = smoothed_gains
        if self._record_history:
            self.gain_history.append([float(x) for x in smoothed_gains])

        if frame_bgr.ndim == 3 and frame_bgr.shape[2] == 4:
            bgr = frame_bgr[:, :, :3]
            alpha_chan = frame_bgr[:, :, 3]
        else:
            bgr = frame_bgr
            alpha_chan = None

        preset_name = str(preset or "Custom")
        unit = bgr.astype(np.float32) / 255.0
        balanced = np.clip(unit * smoothed_gains.reshape(1, 1, 3), 0.0, 1.0)
        toned = _apply_tone_adjustments(
            balanced,
            exposure=exposure,
            contrast=contrast,
            temperature=temperature,
            tint=tint,
            gamma=gamma,
            saturation=saturation,
        )
        out_bgr = np.round(toned * 255.0).astype(np.uint8)
        if alpha_chan is not None:
            out_frame = np.dstack([out_bgr, alpha_chan])
        else:
            out_frame = out_bgr

        if preset_name == "Custom":
            if apply_grading:
                out_frame = apply_color_grading(
                    out_frame,
                    lift=lift,
                    gamma=1.0,
                    gain=gain,
                    saturation=1.0,
                    preset="Custom",
                )
        else:
            out_frame = apply_color_grading(out_frame, preset=preset_name)
        return out_frame


def apply_temporal_color_balance(
    frames: Sequence[Any],
    *,
    alpha: float = DEFAULT_EMA_ALPHA,
    method: str = "gray_world",
    scene_cut_indices: Sequence[int] | Set[int] = (),
    apply_grading: bool = False,
    lift: ColorTriplet = 0.0,
    gamma: ColorTriplet = 1.0,
    gain: ColorTriplet = 1.0,
    saturation: float = 1.0,
    preset: str = "Custom",
    exposure: float = DEFAULT_EXPOSURE,
    contrast: float = DEFAULT_CONTRAST,
    temperature: float = DEFAULT_TEMPERATURE,
    tint: float = DEFAULT_TINT,
) -> Dict[str, Any]:
    """Apply EMA-smoothed white balance and optional color grading across frames."""
    if not frames:
        raise ValueError("At least one frame is required for temporal color stabilization.")
    cuts = set(int(idx) for idx in scene_cut_indices)
    stabilizer = TemporalColorStabilizer(alpha=alpha, method=method)
    stabilized_frames: List[np.ndarray] = []

    for seq_idx, item in enumerate(frames):
        frame_bgr = item.image_bgr if hasattr(item, "image_bgr") else item
        frame_index = int(getattr(item, "frame_index", seq_idx))
        stabilized = stabilizer.step(
            frame_bgr,
            is_scene_cut=frame_index in cuts,
            apply_grading=apply_grading,
            lift=lift,
            gamma=gamma,
            gain=gain,
            saturation=saturation,
            preset=preset,
            exposure=exposure,
            contrast=contrast,
            temperature=temperature,
            tint=tint,
        )
        stabilized_frames.append(stabilized)

    return {
        "alpha": stabilizer.alpha,
        "method": stabilizer.method,
        "preset": preset,
        "exposure": float(exposure),
        "contrast": float(contrast),
        "temperature": float(temperature),
        "tint": float(tint),
        "frames": stabilized_frames,
        "gain_history": stabilizer.gain_history,
        "frame_count": len(stabilized_frames),
    }
