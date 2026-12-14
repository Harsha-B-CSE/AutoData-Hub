"""Dual-tier classical and neural image restoration UI."""

from __future__ import annotations

from html import escape

import cv2
import streamlit as st

from core.modality_lifecycle import release_cuda_workspace
from core.model_registry import ExecutionTier, ModelRegistry
from modules.image.clahe_contrast import apply_clahe_contrast
from modules.image.denoiser import (
    apply_bilateral_denoise,
    apply_gaussian_denoise,
)
from modules.image.gpu_manager import get_vision_execution_context, release_vision_memory
from modules.image.neural_restoration import (
    MODEL_REGISTRY,
    get_neural_model_status,
    run_neural_restoration,
)
from modules.image.pipeline_image import bind_image_buffer
from modules.image.profiler import assess_image_quality
from ui.tabs_image.common import bgr_to_display, make_ui_proxy_image
from ui.theme import badge
from ui.utils_ux import render_tab_guidance_header


TIER_CLASSICAL = "⚡ Tier-1: Classical Fast Filters (OpenCV)"
TIER_NEURAL = "🚀 Tier-2: SOTA Deep Learning Models (ONNX/PyTorch)"


def _rerun_full_app() -> None:
    """Refresh sibling tabs (Focus, Color, Export) after committing pixels."""
    try:
        st.rerun(scope="app")
    except TypeError:  # Older Streamlit builds without scoped reruns.
        st.rerun()


def _apply_classical_restoration(image, settings: dict):
    """Run Tier-1 OpenCV filters for one image at any resolution."""
    if settings.get("denoise_method") == "Bilateral Filter":
        processed = apply_bilateral_denoise(
            image,
            d=settings["diameter"],
            sigma_color=settings["sigma_color"],
            sigma_space=settings["sigma_space"],
        )
    elif settings.get("denoise_method") == "Gaussian Blur":
        processed = apply_gaussian_denoise(
            image,
            kernel_size=settings["gaussian_kernel"],
            sigma=settings["gaussian_sigma"],
        )
    else:
        processed = image.copy()
    if settings.get("apply_clahe", False):
        processed = apply_clahe_contrast(
            processed,
            clip_limit=settings["clip_limit"],
            tile_grid_size=(
                settings["tile_grid_size"],
                settings["tile_grid_size"],
            ),
        )
    return processed


def _format_hardware_status_badge(
    vision_context: dict,
    *,
    tier: str | None = None,
    device: str | None = None,
) -> str:
    """Build the styled hardware status_badge pill for image restoration."""
    if tier == TIER_CLASSICAL:
        return badge("💻 CPU Host Mode · OpenCV CPU", variant="accent")
    if device == "cpu":
        if "CPUExecutionProvider" not in vision_context["providers"]:
            return badge("CPU Host Mode · OpenCV fallback", variant="warning")
        return badge(
            f"CPU Host Mode · ONNX CPU requested (thread cap: {vision_context['num_threads']})",
            variant="accent",
        )
    return badge(
        escape(vision_context["status_badge"]),
        variant="success" if vision_context["onnx_cuda_available"] else "accent",
    )


@st.fragment
def _render_auto_iqa_diagnostics(image_bgr) -> dict:
    """Compact Auto-IQA badge bar, isolated in a fragment rerun boundary."""
    try:
        iqa = assess_image_quality(image_bgr)
    except Exception as exc:
        st.warning(f"Auto-IQA diagnostics unavailable: {exc}")
        return {}
    badge1, badge2, badge3, badge4 = st.columns(4)
    badge1.metric(
        "Noise σ",
        f"{float(iqa['noise_sigma']):.2f}",
        "noisy" if iqa["is_noisy"] else "clean",
    )
    badge2.metric(
        "Sharpness",
        f"{float(iqa['blur_score']):.4f}",
        "blurry" if iqa["is_blurry"] else "sharp",
    )
    badge3.metric(
        "Exposure",
        str(iqa["exposure_status"]),
        f"mean luma {float(iqa['mean_luma']):.0f}",
    )
    badge4.metric(
        "Dynamic Stage Order",
        " → ".join(iqa.get("recommended_stage_order", [])) or "—",
    )
    return iqa


def render_tab_restoration(uploaded_file) -> None:
    """Render classical and optional ONNX restoration controls."""
    render_tab_guidance_header(
        title="Dual-Tier Image Restoration",
        objective="Denoise, deblur, and upscale images with deterministic fallback.",
        methodology=(
            "Tier-1 runs OpenCV Bilateral/Gaussian + LAB CLAHE; Tier-2 runs "
            "singleton-cached ONNX Runtime models (NAFNet, Restormer, Real-ESRGAN, SwinIR, RealPLKSR)."
        ),
        deliverable="Enhanced BGR image buffered in session state for Color & Export.",
    )
    buffer = st.session_state.get("image_buffer")
    if buffer is None:
        st.info("Select a decodable image to configure restoration.")
        return
    original = buffer.raw_bgr

    vision_tier = ModelRegistry.resolve_tier("nafnet")
    if vision_tier == ExecutionTier.SOTA_NEURAL:
        st.success("⚡ Active Engine: **SOTA Neural Pipeline (NAFNet / Restormer ONNX)**")
    else:
        st.info(
            "ℹ️ Active Engine: **Tier-1 Classical Fallback (OpenCV LAB CLAHE + Bilateral)** — "
            "Pre-fetch weights via `python utils/setup_models.py --vision` for SOTA Neural mode."
        )

    _render_auto_iqa_diagnostics(original)

    tier = st.radio(
        "Processing Tier",
        options=[TIER_CLASSICAL, TIER_NEURAL],
        key="image_processing_tier",
        help=(
            "**What it does:** Selects between fast OpenCV classical filters (**Tier-1**) and ONNX deep-learning restoration/upscaling (**Tier-2**).\n\n"
            "**When to use Tier-1:** Quick contrast balancing (CLAHE), mild noise smoothing, dark exposure recovery, or ultra-fast batch runs.\n\n"
            "**When to use Tier-2:** Motion blur, severe compression artifacts, or 4× super-resolution upscaling.\n\n"
            "**When NOT to use Tier-2:** Latency-critical CPU runs on huge 4K+ images if mild CLAHE is enough."
        ),
    )
    vision_context = get_vision_execution_context() if tier == TIER_NEURAL else {}
    settings = {"tier": tier}

    if tier == TIER_CLASSICAL:
        st.markdown(
            _format_hardware_status_badge(vision_context, tier=TIER_CLASSICAL),
            unsafe_allow_html=True,
        )
        st.caption("Vision execution provider: OpenCV CPU")
        st.caption("Fast local processing; no neural model weights are required.")
        apply_clahe = st.toggle(
            "Enable LAB-space CLAHE",
            value=True,
            key="restoration_enable_clahe",
            help=(
                "**What it does:** Enhances local contrast on the luminance (`L*`) channel without distorting hue/saturation.\n\n"
                "**When to use:** Underexposed, hazy, foggy, or low-dynamic-range photos.\n\n"
                "**When NOT to use:** Already well-lit studio images or flat gradients (can amplify background noise)."
            ),
        )
        control1, control2 = st.columns(2)
        clip_limit = control1.slider(
            "CLAHE Clip Limit",
            min_value=1.0,
            max_value=8.0,
            value=2.0,
            step=0.1,
            disabled=not apply_clahe,
            key="restoration_clahe_clip",
            help=(
                "**What it does:** Caps histogram amplification per tile before redistributing contrast.\n\n"
                "**When to raise (3.0–6.0):** Very dark shadows, muddy X-rays/CCTV frames.\n\n"
                "**When to lower (1.2–2.0):** Portraits or noisy ISO photos — high clip limits blow out grain and halos."
            ),
        )
        tile_grid_size = control2.slider(
            "CLAHE Tile Grid Size",
            min_value=2,
            max_value=16,
            value=8,
            step=1,
            disabled=not apply_clahe,
            key="restoration_clahe_grid",
            help=(
                "**What it does:** Divides the image into an `N × N` grid for localized contrast stretching.\n\n"
                "**When to raise (10–16):** Scenes with tiny localized dark/bright spots.\n\n"
                "**When to lower (2–6):** Smooth skies/gradients where small tiles could create boxy seams."
            ),
        )
        denoise_method = st.radio(
            "Denoising",
            options=["None", "Bilateral Filter", "Gaussian Blur"],
            horizontal=True,
            key="restoration_denoise_method",
            help=(
                "**What it does:** Smooths grain/speckle noise.\n\n"
                "- **None:** Keep raw texture untouched.\n"
                "- **Bilateral Filter:** Edge-preserving — smooths flat areas while keeping sharp boundaries.\n"
                "- **Gaussian Blur:** Uniform smoothing — fastest, but softens edges; avoid for crisp text/sharp details."
            ),
        )
        settings.update({
            "apply_clahe": apply_clahe,
            "clip_limit": clip_limit,
            "tile_grid_size": tile_grid_size,
            "denoise_method": denoise_method,
        })
        if denoise_method == "Bilateral Filter":
            parameter1, parameter2, parameter3 = st.columns(3)
            settings["diameter"] = parameter1.slider(
                "Bilateral Diameter",
                3,
                15,
                9,
                2,
                key="restoration_bilateral_diameter",
                help=(
                    "**What it does:** Pixel neighborhood window size for filtering.\n\n"
                    "**When to raise (11–15):** Heavy coarse noise.\n\n"
                    "**When to lower (3–7):** Fine noise or faster processing (runtime scales quadratically)."
                ),
            )
            settings["sigma_color"] = parameter2.slider(
                "Sigma Color",
                10.0,
                150.0,
                75.0,
                5.0,
                key="restoration_sigma_color",
                help=(
                    "**What it does:** Color difference tolerance within the filter window.\n\n"
                    "**When to raise (80–150):** Strong blotchy color noise.\n\n"
                    "**When to lower (15–45):** Subtle grain; high values smear fine textures into a painterly look."
                ),
            )
            settings["sigma_space"] = parameter3.slider(
                "Sigma Space",
                10.0,
                150.0,
                75.0,
                5.0,
                key="restoration_sigma_space",
                help=(
                    "**What it does:** Spatial reach of neighboring pixels.\n\n"
                    "**When to raise:** Broad low-frequency noise.\n\n"
                    "**When to lower:** Keep tiny edge details crisp."
                ),
            )
        elif denoise_method == "Gaussian Blur":
            parameter1, parameter2 = st.columns(2)
            settings["gaussian_kernel"] = parameter1.slider(
                "Gaussian Kernel",
                3,
                15,
                5,
                2,
                key="restoration_gaussian_kernel",
                help=(
                    "**What it does:** Blur kernel width/height in pixels.\n\n"
                    "**When to use:** Only for strong high-frequency salt/pepper pre-smoothing; avoid if sharp text/edges must survive."
                ),
            )
            settings["gaussian_sigma"] = parameter2.slider(
                "Gaussian Sigma",
                0.0,
                5.0,
                1.0,
                0.1,
                key="restoration_gaussian_sigma",
                help=(
                    "**What it does:** Standard deviation of the Gaussian falloff (`0` = auto from kernel size).\n\n"
                    "**When to raise:** Stronger blur.\n\n"
                    "**When to lower (0.4–1.0):** Mild noise reduction without losing structure."
                ),
            )
    else:
        st.caption(
            "ONNX Runtime is optional. Missing runtime or local model weights "
            "automatically activates an audited OpenCV fallback."
        )
        model_name = st.selectbox(
            "Neural Restoration Model",
            options=list(MODEL_REGISTRY),
            format_func=lambda name: (
                f"{name} — {MODEL_REGISTRY[name]['recommendation_label']}"
            ),
            key="restoration_neural_model",
            help=(
                "**What it does:** Selects the deep-learning architecture for restoration/upscaling:\n\n"
                "- **NAFNet (1×):** Fast sensor-noise & mild blur cleanup.\n"
                "- **Restormer (1×):** Heavy motion blur / camera-shake transformer (slower on CPU).\n"
                "- **Real-ESRGAN (4×):** General-purpose 4× super-resolution & artifact cleanup.\n"
                "- **SwinIR (4×):** High-detail architectural/textured restoration.\n"
                "- **RealPLKSR (4×, MIT):** Natural portraits & skin textures.\n"
                "- **DAT Nomos8k (4×):** Heavily compressed JPEG/web screenshots.\n"
                "- **UltraSharp V2 (4×):** Crisp digital art/game assets (non-commercial)."
            ),
        )
        model_status = get_neural_model_status(model_name, execution_context=vision_context)
        st.caption(
            f"Task: {model_status['task']} | Native scale: "
            f"{model_status['native_scale']}×"
        )
        if model_status["fallback_only"]:
            st.info(
                f"{model_status['availability_note']} The audited OpenCV "
                "low-light fallback will be used."
            )
        elif not model_status["weights_available"]:
            st.warning(
                "Local ONNX weights are missing. Expected file: "
                f"{model_status['model_path']}. OpenCV fallback will be used."
            )
            if model_status["availability_note"]:
                st.caption(model_status["availability_note"])
        elif not model_status["integrity_valid"]:
            st.error(
                "Local ONNX weights failed checksum verification. Neural execution "
                "is disabled and OpenCV fallback will be used."
            )
        elif not model_status["runtime_available"]:
            st.warning(
                "ONNX Runtime is unavailable. OpenCV fallback will be used."
            )
        parameter1, parameter2, parameter3 = st.columns(3)
        scale_options = [1, 2, 4]
        native_scale = model_status["native_scale"]
        scale_factor = parameter1.selectbox(
            "Final Output Scale",
            options=scale_options,
            index=scale_options.index(native_scale),
            format_func=lambda value: f"{value}×",
            key=(
                "restoration_scale_factor_"
                f"{list(MODEL_REGISTRY).index(model_name)}"
            ),
            help=(
                "**What it does:** Final resolution multiplier after inference.\n\n"
                "**When to match Native Scale (1× or 4×):** Preserves sharpest neural detail without extra resizing.\n\n"
                "**When to use 1×/2× on a 4× model:** When you want neural artifact cleanup without creating huge 4× files."
            ),
        )
        if scale_factor != native_scale:
            parameter1.warning(
                f"The model runs natively at {native_scale}× and will be "
                f"post-resized to {scale_factor}×."
            )
        blend_alpha = parameter2.slider(
            "Blend Alpha",
            min_value=0.0,
            max_value=1.0,
            value=1.0,
            step=0.05,
            key="restoration_blend_alpha",
            help=(
                "**What it does:** Wet/dry mix between resized original (`0.0`) and neural output (`1.0`).\n\n"
                "**When to lower (0.5–0.8):** If a 4× GAN model looks overly synthetic on skin/faces — blending back 20–40% raw texture keeps it natural."
            ),
        )
        device = parameter3.selectbox(
            "Device",
            options=(
                ["cuda", "cpu"] if model_status["cuda_available"] else ["cpu"]
            ),
            key="restoration_device",
            help=(
                "**What it does:** Selects `cuda` (GPU) or `cpu` execution for ONNX Runtime.\n\n"
                "**When to use `cpu`:** If GPU VRAM is low on ultra-high-resolution images or `CUDAExecutionProvider` is unavailable."
            ),
        )
        tier_status_badge = _format_hardware_status_badge(
            vision_context,
            tier=TIER_NEURAL,
            device=device,
        )
        st.markdown(tier_status_badge, unsafe_allow_html=True)
        if device == "cuda":
            st.caption("Requested ONNX provider: CUDAExecutionProvider (CPU fallback enabled)")
        else:
            if (
                vision_context["torch_cuda_available"]
                and not vision_context["onnx_cuda_available"]
            ):
                st.caption(
                    "PyTorch can use CUDA, but the ONNX CUDA provider is unavailable "
                    "in this process. Check the GPU runtime installation."
                )
            else:
                st.caption("Requested ONNX provider: CPUExecutionProvider")
        settings.update({
            "model_name": model_name,
            "scale_factor": scale_factor,
            "blend_alpha": blend_alpha,
            "device": device,
        })

    apply_col, reset_col = st.columns(2)
    apply_clicked = apply_col.button(
        "Run Restoration",
        width="stretch",
        key="image_run_restoration",
    )
    reset_clicked = reset_col.button(
        "Reset to Original",
        width="stretch",
        key="image_reset_restoration",
    )

    if apply_clicked:
        try:
            with st.spinner("Running selected image restoration pipeline..."):
                if tier == TIER_CLASSICAL:
                    processed = _apply_classical_restoration(original, settings)
                    result_metadata = {
                        "status": "success",
                        "runtime": "opencv",
                        "message": "Applied Tier-1 classical restoration.",
                    }
                else:
                    result_metadata = run_neural_restoration(
                        original,
                        model_name=settings["model_name"],
                        scale_factor=settings["scale_factor"],
                        device=settings["device"],
                        execution_context=vision_context,
                    )
                    processed = result_metadata["image_bgr"]
                    if settings["blend_alpha"] < 1.0:
                        original_for_blend = cv2.resize(
                            original,
                            (processed.shape[1], processed.shape[0]),
                            interpolation=cv2.INTER_LANCZOS4,
                        )
                        if original_for_blend.ndim == 2 and processed.ndim == 3:
                            original_for_blend = cv2.cvtColor(original_for_blend, cv2.COLOR_GRAY2BGR)
                        if (
                            original_for_blend.ndim == 3
                            and processed.ndim == 3
                            and original_for_blend.shape[2] != processed.shape[2]
                        ):
                            original_for_blend = original_for_blend[:, :, :3]
                            processed = processed[:, :, :3]
                        processed = cv2.addWeighted(
                            processed,
                            settings["blend_alpha"],
                            original_for_blend,
                            1.0 - settings["blend_alpha"],
                            0.0,
                        )
                        del original_for_blend

                metadata = {k: v for k, v in result_metadata.items() if k != "image_bgr"}
                metadata["restoration_recipe"] = {
                    "tier": tier,
                    "model_name": settings.get("model_name"),
                    "scale_factor": settings.get("scale_factor"),
                    "device": settings.get("device"),
                    "blend_alpha": settings.get("blend_alpha"),
                }
                try:
                    iqa_profile = assess_image_quality(original)
                    metadata["iqa_profile"] = iqa_profile
                    metadata["recommended_stage_order"] = list(
                        iqa_profile.get("recommended_stage_order", [])
                    )
                    if tier == TIER_NEURAL:
                        metadata["executed_stage_order"] = ["neural_restore"]
                    else:
                        executed_stages = []
                        if settings.get("denoise_method") not in (None, "None"):
                            executed_stages.append("denoise")
                        if settings.get("apply_clahe"):
                            executed_stages.append("clahe_tone")
                        metadata["executed_stage_order"] = executed_stages
                except Exception:
                    pass
                buffer = buffer.with_restoration(processed, metadata)
                bind_image_buffer(st.session_state, buffer)
                del result_metadata
                del processed
                release_cuda_workspace()
                st.session_state.pop("image_restoration_notice", None)
                # Color/Export/Sharpness must see the committed restoration.
                _rerun_full_app()
        except MemoryError as exc:
            # Release cached sessions and unused CUDA pools before the next attempt.
            release_vision_memory(vision_context)
            st.error(
                "Not enough memory to finish this restoration. The app released cached "
                "GPU/model memory; lower the scale factor or use a smaller image, then "
                f"try again. Details: {exc}"
            )

    if reset_clicked:
        bind_image_buffer(st.session_state, buffer.reset_to_raw())
        st.session_state["image_sync_color_widgets"] = True
        st.rerun()

    metadata = st.session_state.get("image_restoration_metadata")
    if metadata:
        if metadata.get("status") == "fallback":
            st.warning(metadata["message"])
        else:
            st.success(metadata["message"])
        st.caption(
            f"Runtime: {metadata.get('runtime', 'unknown')} | "
            f"Latency: {float(metadata.get('latency_ms', 0.0)):.1f} ms"
        )

    original_preview = make_ui_proxy_image(original)
    if tier == TIER_CLASSICAL:
        processed_preview = _apply_classical_restoration(original_preview, settings)
        st.caption(
            "Live preview uses a ≤1024 px proxy. Click **Run Restoration** to "
            "apply the same recipe at full resolution."
        )
    else:
        processed_preview = make_ui_proxy_image(
            buffer.restored_bgr if buffer.restored_bgr is not None else original
        )
    original_col, processed_col = st.columns(2)
    original_col.markdown("**Original Raw**")
    original_col.image(bgr_to_display(original_preview), width="stretch")
    processed_col.markdown("**Processed / Enhanced Output**")
    processed_col.image(bgr_to_display(processed_preview), width="stretch")
