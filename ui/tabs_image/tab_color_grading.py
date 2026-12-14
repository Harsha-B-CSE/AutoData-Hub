"""Auto white balance and ASC CDL Lift-Gamma-Gain color grading tab."""

from __future__ import annotations

import streamlit as st

from core.modality_lifecycle import release_cuda_workspace
from modules.image.color_engine import COLOR_GRADING_PRESETS
from modules.image.pipeline_image import GradeSettings, bind_image_buffer
from ui.tabs_image.common import bgr_to_display, make_ui_proxy_image
from ui.theme import badge
from ui.utils_ux import render_tab_guidance_header


def _rerun_full_app() -> None:
    """Refresh sibling tabs (Focus, Restoration, Export) after committing pixels."""
    try:
        st.rerun(scope="app")
    except TypeError:  # Older Streamlit builds without scoped reruns.
        st.rerun()


def render_tab_color(uploaded_file) -> None:
    """Render auto white balance and ASC CDL Lift-Gamma-Gain color grading."""
    del uploaded_file
    render_tab_guidance_header(
        title="Color Balance & Grading",
        objective="Neutralize color casts and apply filmic tonal grading.",
        methodology=(
            "Gray-World or Max-RGB chromatic scaling paired with ASC CDL "
            "Lift-Gamma-Gain non-linear transfer and Rec.709 saturation control."
        ),
        deliverable="Color-balanced image persisted for Export Studio.",
    )
    buffer = st.session_state.get("image_buffer")
    if buffer is None:
        st.info("Select a decodable image to configure color grading.")
        return

    flash_message = st.session_state.pop("image_color_flash_message", None)
    if flash_message:
        st.success(flash_message)

    restored_active = buffer.restored_bgr is not None
    base_badge = (
        badge("🧠 Restored Neural Base (v1)", variant="success")
        if restored_active
        else badge("📷 Raw Base (v0)", variant="accent")
    )
    st.markdown(base_badge, unsafe_allow_html=True)

    current = buffer.grade_settings or GradeSettings()
    sync = st.session_state.pop("image_sync_color_widgets", False)
    for param, value in vars(current).items():
        key = "image_color_" + ("sat" if param == "saturation" else param)
        if sync or key not in st.session_state:
            st.session_state[key] = value

    col_a, col_b = st.columns(2)
    wb_method = col_a.selectbox(
        "Auto White Balance",
        options=["None", "gray_world", "max_rgb"],
        format_func=lambda val: {
            "None": "Disabled",
            "gray_world": "Gray-World (μ_gray / μ_C)",
            "max_rgb": "Max-RGB (1.0 / max I_C)",
        }[val],
        key="image_color_wb_method",
        help=(
            "**What it does:** Removes warm/cool lighting color casts before grading.\n\n"
            "- **Gray-World:** Assumes average scene reflectance is neutral gray — best for natural outdoor/indoor photos.\n"
            "- **Max-RGB:** Stretches brightest specular highlights to pure white — best for dull/underexposed shots.\n"
            "- **Disabled:** Use when intentional sunset/neon/amber mood lighting should NOT be neutralized."
        ),
    )
    preset = col_b.selectbox(
        "Color Grading Preset",
        options=list(COLOR_GRADING_PRESETS),
        key="image_color_preset",
        help=(
            "**What it does:** Applies curated ASC CDL filmic looks or unlocks manual **Lift / Gamma / Gain / Saturation** sliders (`Custom`).\n\n"
            "**When to use `Custom`:** Precise exposure/contrast correction or dataset augmentation.\n\n"
            "**When NOT to use stylized presets:** Medical, forensic, or color-critical product photography."
        ),
    )

    lift = 0.0
    gamma = 1.0
    gain = 1.0
    saturation = 1.0
    if preset == "Custom":
        c1, c2, c3, c4 = st.columns(4)
        lift = c1.slider(
            "Lift (Shadows)", -0.25, 0.25, step=0.01, key="image_color_lift",
            help=(
                "**What it does:** Shifts black-point and deep shadow brightness.\n\n"
                "**When to raise (+0.02 to +0.12):** Crushed dark shadows.\n\n"
                "**When to lower (-0.02 to -0.10):** Washed-out gray blacks (adds punch/contrast)."
            ),
        )
        gamma = c2.slider(
            "Gamma (Midtones)", 0.5, 2.0, step=0.05, key="image_color_gamma",
            help=(
                "**What it does:** Non-linear midtone exposure curve without clipping pure black or pure white.\n\n"
                "**When to raise (>1.0):** Dark midtones/subjects.\n\n"
                "**When to lower (<1.0):** Over-bright, flat midtones."
            ),
        )
        gain = c3.slider(
            "Gain (Highlights)", 0.5, 1.8, step=0.05, key="image_color_gain",
            help=(
                "**What it does:** Multiplies upper tonal brightness/highlights.\n\n"
                "**When to raise (>1.0):** Dim overcast scenes needing pop.\n\n"
                "**When to lower (<1.0):** Bright skies/skin near clipping (avoid >1.3 on bright highlights)."
            ),
        )
        saturation = c4.slider(
            "Saturation", 0.0, 2.0, step=0.05, key="image_color_sat",
            help=(
                "**What it does:** Scales Rec.709 color vividness (`0.0` = grayscale, `1.0` = neutral).\n\n"
                "**When to raise (1.1–1.4):** Dull landscapes or washed-out scans.\n\n"
                "**When to lower (<1.0):** Oversaturated neon lighting or unnatural skin tones."
            ),
        )

    apply_col, reset_col = st.columns(2)
    apply_clicked = apply_col.button(
        "Apply Color Pipeline",
        width="stretch",
        key="image_apply_color",
    )
    reset_clicked = reset_col.button(
        "↺ Reset Color Balance to Neutral",
        width="stretch",
        key="image_reset_color",
    )

    if reset_clicked:
        bind_image_buffer(st.session_state, buffer.without_grading())
        st.session_state["image_sync_color_widgets"] = True
        st.rerun()

    settings = GradeSettings(wb_method, preset, lift, gamma, gain, saturation)
    if apply_clicked:
        base_img = buffer.get_base_for_color_grading()
        graded = settings.apply(base_img)
        del base_img
        buffer = buffer.with_grading(graded, settings)
        bind_image_buffer(st.session_state, buffer)
        del graded
        release_cuda_workspace()
        st.session_state["image_color_flash_message"] = (
            f"Applied color pipeline (WB={wb_method}, preset={preset})."
        )
        # Focus, Restoration, and Export must see the committed grade.
        _rerun_full_app()
    elif settings != current:
        # A pending grade changes the final pixels, so any cached export is stale.
        st.session_state.pop("image_export_zip_bytes", None)
        st.session_state.pop("image_export_result", None)
        st.caption(
            "Live preview is rendered from a ≤1024 px proxy. Click "
            "**Apply Color Pipeline** to write the full-resolution result."
        )

    left, right = st.columns(2)
    restored = buffer.restored_bgr is not None
    base_for_preview = buffer.restored_bgr if restored else buffer.raw_bgr
    left.markdown("**Restored Base**" if restored else "**Original Raw**")
    left.image(bgr_to_display(make_ui_proxy_image(base_for_preview)), width="stretch")
    right.markdown("**Color Graded Output**")
    if buffer.graded_bgr is not None and settings == current:
        preview_source = buffer.get_final_output()
    else:
        preview_source = settings.apply(make_ui_proxy_image(base_for_preview))
    right.image(bgr_to_display(make_ui_proxy_image(preview_source)), width="stretch")
