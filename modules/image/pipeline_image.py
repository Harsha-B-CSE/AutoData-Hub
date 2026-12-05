"""Per-image snapshots: raw upload -> restoration -> grade -> export."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, replace
import os
from typing import Any

import numpy as np

from modules.image.color_engine import apply_auto_white_balance, apply_color_grading


# Total pixel bytes retained across processed ZIP members before eviction.
# Each 4x member keeps raw + restored + graded; 512 MiB holds several 720p runs.
BUFFER_CACHE_LIMIT_BYTES = int(
    os.environ.get("AUTODATA_IMAGE_BUFFER_CACHE_MB", "512")
) * 2**20


@dataclass(frozen=True)
class GradeSettings:
    wb_method: str = "None"
    preset: str = "Custom"
    lift: float = 0.0
    gamma: float = 1.0
    gain: float = 1.0
    saturation: float = 1.0

    def apply(self, base: np.ndarray) -> np.ndarray:
        if self.wb_method != "None":
            base = apply_auto_white_balance(base, method=self.wb_method)
        return apply_color_grading(
            base, lift=self.lift, gamma=self.gamma, gain=self.gain,
            saturation=self.saturation, preset=self.preset,
        )


@dataclass(frozen=True, eq=False)
class ImagePipelineBuffer:
    raw_bgr: np.ndarray
    restored_bgr: np.ndarray | None = None
    graded_bgr: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    grade_settings: GradeSettings | None = None

    def __post_init__(self) -> None:
        for name in ("raw_bgr", "restored_bgr", "graded_bgr"):
            image = getattr(self, name)
            if image is None and name != "raw_bgr":
                continue
            if (not isinstance(image, np.ndarray) or not image.size or image.dtype.kind not in "uif"
                    or not (image.ndim == 2 or (image.ndim == 3 and image.shape[2] in (3, 4)))):
                raise ValueError(f"{name} must be a non-empty grayscale, BGR, or BGRA image.")
            # Share existing immutable planes between versions, never an external mutable view.
            owner = image
            while isinstance(owner, np.ndarray):
                owner = owner.base
            if not isinstance(owner, bytes):
                image = np.frombuffer(image.tobytes(), dtype=image.dtype).reshape(image.shape)
                object.__setattr__(self, name, image)
        object.__setattr__(self, "metadata", deepcopy(self.metadata))

    def get_base_for_color_grading(self) -> np.ndarray:
        base = self.restored_bgr if self.restored_bgr is not None else self.raw_bgr
        return base.copy()

    def get_final_output(self) -> np.ndarray:
        """Return the latest read-only plane without copying pixels on every rerun."""
        if self.graded_bgr is not None:
            return self.graded_bgr
        return self.restored_bgr if self.restored_bgr is not None else self.raw_bgr

    def with_restoration(self, restored: np.ndarray, metadata: dict | None = None) -> ImagePipelineBuffer:
        buf = replace(self, restored_bgr=restored, graded_bgr=None, metadata=metadata or {})
        if self.grade_settings is not None:
            graded = self.grade_settings.apply(buf.get_base_for_color_grading())
            return buf.with_grading(graded, self.grade_settings)
        return buf

    def with_grading(self, graded: np.ndarray, settings: GradeSettings) -> ImagePipelineBuffer:
        return replace(self, graded_bgr=graded, grade_settings=settings)

    def without_grading(self) -> ImagePipelineBuffer:
        return replace(self, graded_bgr=None, grade_settings=None)

    def without_graded_pixels(self) -> ImagePipelineBuffer:
        """Keep the grade recipe but drop the derived plane; it is cheap to rebuild."""
        return replace(self, graded_bgr=None)

    def retained_nbytes(self) -> int:
        return sum(
            image.nbytes
            for image in (self.raw_bgr, self.restored_bgr, self.graded_bgr)
            if image is not None
        )

    def reset_to_raw(self) -> ImagePipelineBuffer:
        return ImagePipelineBuffer(self.raw_bgr)


def _enforce_buffer_cache(state: Any, active_name: str) -> None:
    """Evict derived planes, then whole members, while staying under the cap.

    Evicted members keep their grade/restoration recipe in ``image_recipes`` so
    the active image can be rebuilt (raw from the upload, grade re-applied) and
    the UI can honestly report that a neural result must be rerun.
    """
    buffers = state.get("image_buffers")
    if not isinstance(buffers, dict):
        return
    limit = max(0, BUFFER_CACHE_LIMIT_BYTES)

    def total() -> int:
        return sum(buffer.retained_nbytes() for buffer in buffers.values())

    # Stage 1: drop the cheapest-to-rebuild plane on the oldest inactive members.
    for name, buffer in list(buffers.items()):
        if total() <= limit:
            break
        if name != active_name and buffer.graded_bgr is not None:
            buffers[name] = buffer.without_graded_pixels()

    if total() <= limit:
        return

    # Stage 2: release whole inactive members; keep a recipe for re-running.
    recipes = state.get("image_recipes")
    if not isinstance(recipes, dict):
        recipes = {}
        state["image_recipes"] = recipes
    for name, buffer in list(buffers.items()):
        if total() <= limit:
            break
        if name == active_name:
            continue
        recipes[name] = {
            "grade_settings": buffer.grade_settings,
            "metadata": dict(buffer.metadata),
            "needs_rerun": buffer.restored_bgr is not None,
        }
        del buffers[name]


def bind_image_buffer(state: Any, buffer: ImagePipelineBuffer, *, selecting: bool = False) -> None:
    """Bind the active member; keep published UI outputs and downloads in sync."""
    state["image_buffer"] = buffer
    state["processed_image_bgr"] = buffer.get_final_output()
    if buffer.restored_bgr is None:
        state.pop("image_restoration_metadata", None)
    else:
        state["image_restoration_metadata"] = buffer.metadata
    state.pop("image_export_result", None)
    if selecting:
        state["image_sync_color_widgets"] = True
        state.pop("image_focus_metrics", None)
        return
    # Untouched ZIP members can be decoded on demand rather than retaining every raw plane.
    name = state["image_selected_name"]
    buffers = state["image_buffers"]
    if buffer.restored_bgr is None and buffer.graded_bgr is None:
        buffers.pop(name, None)
    else:
        buffers[name] = buffer
        recipes = state.get("image_recipes")
        if isinstance(recipes, dict):
            recipes.pop(name, None)
        _enforce_buffer_cache(state, name)
    state.pop("image_export_zip_bytes", None)
