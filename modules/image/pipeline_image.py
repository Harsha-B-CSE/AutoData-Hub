"""Per-image snapshots: raw upload -> restoration -> grade -> export."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, replace
import os
from typing import Any

import numpy as np

from modules.image.adaptive import (
    PRESET_CONFIGS,
    adaptive_enhance_image,
    apply_conservative_unsharp_mask,
    apply_lab_clahe,
    apply_nlm_denoising,
)
from modules.image.color_engine import apply_auto_white_balance, apply_color_grading
from modules.image.profiler import assess_image_quality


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

    def with_auto_route(
        self,
        *,
        auto_route: bool = True,
        preset: str = "balanced",
        grade_settings: GradeSettings | None = None,
    ) -> ImagePipelineBuffer:
        """Run the blind-IQA auto-routed pipeline at full resolution."""
        processed, metadata = run_image_pipeline(
            self.raw_bgr,
            auto_route=auto_route,
            preset=preset,
            grade_settings=grade_settings,
        )
        return self.with_restoration(processed, {**self.metadata, **metadata})


def _apply_auto_route_stage(
    image: np.ndarray,
    stage: str,
    iqa_profile: dict[str, Any],
    preset_key: str,
    grade_settings: GradeSettings | None,
) -> np.ndarray:
    cfg = PRESET_CONFIGS.get(preset_key, PRESET_CONFIGS["balanced"])
    if stage == "denoise":
        noise_sigma = float(iqa_profile.get("noise_sigma", 0.0) or 0.0)
        h_val = max(int(cfg["nlm_h"]), min(15, int(noise_sigma * 0.8))) if noise_sigma else int(cfg["nlm_h"])
        return apply_nlm_denoising(image, h=h_val)
    if stage == "neural_restore":
        from modules.image.neural_restoration import run_neural_restoration

        result = run_neural_restoration(
            image, "NAFNet (Fast Denoise/Deblur)", scale_factor=1
        )
        return result["image_bgr"]
    if stage == "clahe_tone":
        clip_limit = float(cfg["clahe_clip_limit"])
        if (
            iqa_profile.get("exposure_status") == "underexposed"
            and iqa_profile.get("is_noisy")
        ):
            # Damped CLAHE (<= 2.0) prevents shadow grain amplification.
            clip_limit = min(
                clip_limit, float(iqa_profile.get("clahe_clip_limit", 2.0))
            )
        return apply_lab_clahe(image, clip_limit=clip_limit)
    if stage == "sharpen":
        return apply_conservative_unsharp_mask(
            image,
            amount=float(cfg["unsharp_amount"]),
            radius=float(cfg["unsharp_radius"]),
            threshold=2.0,
        )
    if stage == "micro_sharpen":
        return apply_conservative_unsharp_mask(
            image, amount=0.25, radius=0.8, threshold=2.0
        )
    if stage == "color_grade":
        return (grade_settings or GradeSettings()).apply(image)
    raise ValueError(f"Unknown auto-route stage: {stage}")


def run_image_pipeline(
    image_bgr: np.ndarray,
    *,
    auto_route: bool = True,
    preset: str = "balanced",
    grade_settings: GradeSettings | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run the image pipeline, optionally routing stages by blind IQA.

    With ``auto_route=True`` (the adaptive-mode default) the image is first
    assessed with :func:`assess_image_quality`; the recommended stages are
    then executed in that measured order and the returned metadata carries
    ``iqa_profile``, ``recommended_stage_order``, and the actually
    ``executed_stage_order``. With ``auto_route=False`` the classical
    adaptive enhancer runs unordered-by-IQA and its executed stages are
    mapped into the same vocabulary.
    """
    if image_bgr is None or not isinstance(image_bgr, np.ndarray) or image_bgr.size == 0:
        raise ValueError("A non-empty image is required to run the image pipeline.")
    preset_key = str(preset or "balanced").lower()
    if preset_key not in PRESET_CONFIGS:
        preset_key = "balanced"

    if not auto_route:
        processed, audit = adaptive_enhance_image(
            image_bgr, preset=preset_key, auto_route=False
        )
        return processed, {
            "auto_route": False,
            "preset": preset_key,
            "iqa_profile": {},
            "recommended_stage_order": [],
            "executed_stage_order": list(audit.get("executed_stage_order", [])),
            "adaptive_audit": audit,
        }

    iqa_profile = assess_image_quality(image_bgr)
    recommended = list(iqa_profile.get("recommended_stage_order", []))
    working = image_bgr
    executed: list[str] = []
    failed: list[dict[str, Any]] = []
    for stage in recommended:
        try:
            working = _apply_auto_route_stage(
                working, stage, iqa_profile, preset_key, grade_settings
            )
            executed.append(stage)
        except Exception as exc:
            failed.append(
                {"stage": stage, "error": f"{type(exc).__name__}: {exc}"}
            )
    metadata: dict[str, Any] = {
        "auto_route": True,
        "preset": preset_key,
        "iqa_profile": iqa_profile,
        "recommended_stage_order": recommended,
        "executed_stage_order": executed,
        "clahe_clip_limit": iqa_profile.get("clahe_clip_limit"),
    }
    if failed:
        metadata["failed_stages"] = failed
    return working, metadata


def build_image_lineage_manifest(
    raw_bgr: np.ndarray,
    processed_bgr: np.ndarray | None = None,
    metadata: dict[str, Any] | None = None,
    *,
    preset: str = "balanced",
) -> Any:
    """Build a ``PipelineManifest`` (modality ``image``) for one image run.

    Captures the deterministic ``input_sha256`` of the raw raster, the IQA
    profile and executed stage order from the run metadata (assessing the
    raw raster when they are absent), and before/after quality deltas
    (``sharpness_delta`` on the normalized blur score and
    ``dynamic_range_delta``) when a processed raster is supplied.
    """
    from core.lineage import PipelineManifest

    run_metadata = dict(metadata or {})
    iqa_profile = run_metadata.get("iqa_profile") or assess_image_quality(raw_bgr)
    executed = list(
        run_metadata.get("executed_stage_order")
        or iqa_profile.get("recommended_stage_order", [])
    )
    quality_delta: dict[str, Any] = {}
    if processed_bgr is not None:
        after = assess_image_quality(processed_bgr)
        quality_delta = {
            "sharpness_before": iqa_profile.get("blur_score"),
            "sharpness_after": after.get("blur_score"),
            "sharpness_delta": round(
                float(after.get("blur_score", 0.0)) - float(iqa_profile.get("blur_score", 0.0)),
                6,
            ),
            "dynamic_range_before": iqa_profile.get("dynamic_range_p95_p5"),
            "dynamic_range_after": after.get("dynamic_range_p95_p5"),
            "dynamic_range_delta": round(
                float(after.get("dynamic_range_p95_p5", 0.0))
                - float(iqa_profile.get("dynamic_range_p95_p5", 0.0)),
                6,
            ),
            "noise_sigma_before": iqa_profile.get("noise_sigma"),
            "noise_sigma_after": after.get("noise_sigma"),
            "noise_sigma_delta": round(
                float(after.get("noise_sigma", 0.0)) - float(iqa_profile.get("noise_sigma", 0.0)),
                6,
            ),
            "mean_luma_before": iqa_profile.get("mean_luma"),
            "mean_luma_after": after.get("mean_luma"),
            "mean_luma_delta": round(
                float(after.get("mean_luma", 0.0)) - float(iqa_profile.get("mean_luma", 0.0)),
                6,
            ),
        }
    snippet = (
        "from modules.image.pipeline_image import run_image_pipeline\n"
        f"processed_bgr, metadata = run_image_pipeline(raw_bgr, auto_route=True, preset={str(preset)!r})"
    )
    return PipelineManifest.for_artifact(
        np.ascontiguousarray(raw_bgr).tobytes(),
        modality="image",
        parameters={
            "auto_route": True,
            "preset": str(preset),
            "iqa_profile": iqa_profile,
            "executed_stage_order": executed,
            "recommended_stage_order": list(
                iqa_profile.get("recommended_stage_order", [])
            ),
            "raw_shape": [int(v) for v in raw_bgr.shape],
            "raw_dtype": str(raw_bgr.dtype),
        },
        quality_delta=quality_delta,
        reproducible_snippet=snippet,
    )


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
    # The committed pixels changed; sharpness telemetry must be re-evaluated.
    state.pop("image_focus_metrics", None)
    if buffer.restored_bgr is None:
        state.pop("image_restoration_metadata", None)
    else:
        state["image_restoration_metadata"] = buffer.metadata
    state.pop("image_export_result", None)
    if selecting:
        state["image_sync_color_widgets"] = True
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
