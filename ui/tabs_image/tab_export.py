"""Aspect-preserving resize and image/ZIP export tab."""

from __future__ import annotations

import io
from pathlib import PurePosixPath
import zipfile

import streamlit as st

from modules.image.resizer import letterbox_resize
from ui.tabs_image.common import (
    bgr_to_display,
    decode_image_bytes,
    encode_image,
)
from ui.utils_ux import render_tab_guidance_header


RESOLUTION_PRESETS = {
    "512x512": (512, 512),
    "1024x1024": (1024, 1024),
    "224x224 (ML Baseline)": (224, 224),
}


def _hex_to_bgr(value: str) -> tuple[int, int, int]:
    value = value.lstrip("#")
    red, green, blue = (
        int(value[0:2], 16),
        int(value[2:4], 16),
        int(value[4:6], 16),
    )
    return blue, green, red


def _export_name(source_name: str, extension: str) -> str:
    path = PurePosixPath(source_name.replace("\\", "/"))
    return path.with_suffix(extension).as_posix()


def _render_image_lineage_download(buffer) -> None:
    """One-click PipelineManifest (.json) lineage export for the active image."""
    try:
        from modules.image.pipeline_image import build_image_lineage_manifest

        manifest = build_image_lineage_manifest(
            buffer.raw_bgr,
            buffer.get_final_output(),
            buffer.metadata,
        )
        payload = manifest.to_dict()
        quality = payload.get("quality_delta", {})
        st.caption(
            "Lineage quality delta — "
            f"sharpness Δ {quality.get('sharpness_delta', 0.0):+.4f} | "
            f"dynamic range Δ {quality.get('dynamic_range_delta', 0.0):+.2f}"
        )
        st.download_button(
            "Download Image Lineage (.json)",
            data=manifest.to_json().encode("utf-8"),
            file_name="image_lineage_manifest.json",
            mime="application/json",
            width="stretch",
            key="image_download_lineage",
        )
    except Exception as exc:
        st.warning(f"Image lineage manifest unavailable: {exc}")


def render_tab_export(uploaded_file) -> None:
    """Resize the processed image and provide individual or ZIP downloads."""
    render_tab_guidance_header(
        title="Image Export Studio",
        objective="Standardize image dimensions and export production-ready assets.",
        methodology=(
            "Applies aspect-preserving letterbox padding with selectable interpolation "
            "(Lanczos/Bicubic/Bilinear/Nearest) and encodes PNG, JPEG, WEBP, or ZIP."
        ),
        deliverable="Resized individual image or batch-processed ZIP archive.",
    )
    buffer = st.session_state.get("image_buffer")
    if buffer is None:
        st.info("Select and process an image before export.")
        return

    control1, control2 = st.columns(2)
    with control1:
        resolution = st.selectbox(
            "Target Resolution",
            options=[
                "512x512",
                "1024x1024",
                "224x224 (ML Baseline)",
                "Custom",
            ],
            key="image_export_resolution",
            help=(
                "**What it does:** Standardizes output canvas dimensions using aspect-preserving letterbox padding (never stretches/distorts).\n\n"
                "- **224×224:** ImageNet/ResNet/ViT classification training.\n"
                "- **512×512 / 1024×1024:** Diffusion, detection, or high-res datasets.\n"
                "- **Custom:** Exact width/height for custom model input shapes."
            ),
        )
    with control2:
        output_format = st.selectbox(
            "Output Format",
            options=[".png", ".jpg", ".webp"],
            key="image_export_format",
            help=(
                "**What it does:** Chooses output file encoding.\n\n"
                "- **.png:** Lossless — use for segmentation masks, OCR, or archival quality.\n"
                "- **.jpg:** Smallest widely compatible lossy format — best for large RGB photo datasets.\n"
                "- **.webp:** Modern high-efficiency compression — smallest footprint for web/ML."
            ),
        )

    if resolution == "Custom":
        width_col, height_col = st.columns(2)
        target_width = int(
            width_col.number_input(
                "Custom Width",
                min_value=1,
                max_value=16_384,
                value=512,
                step=1,
                key="image_export_width",
                help="Target canvas width in pixels (1–16384).",
            )
        )
        target_height = int(
            height_col.number_input(
                "Custom Height",
                min_value=1,
                max_value=16_384,
                value=512,
                step=1,
                key="image_export_height",
                help="Target canvas height in pixels (1–16384).",
            )
        )
    else:
        target_width, target_height = RESOLUTION_PRESETS[resolution]

    option1, option2 = st.columns(2)
    interpolation = option1.selectbox(
        "Resize Interpolation",
        options=["lanczos", "bicubic", "bilinear", "nearest"],
        key="image_export_interpolation",
        help=(
            "**What it does:** Resampling kernel used during resizing.\n\n"
            "- **lanczos / bicubic:** Sharpest photo downscaling/upscaling.\n"
            "- **bilinear:** Fast smooth scaling.\n"
            "- **nearest:** Preserves exact pixel class IDs — ONLY use for segmentation masks or pixel art; never for photos."
        ),
    )
    pad_color_hex = option2.color_picker(
        "Letterbox Color",
        value="#000000",
        key="image_export_pad_color",
        help=(
            "**What it does:** Border fill color added around non-square images to preserve aspect ratio.\n\n"
            "**When to change:** Use `#808080` (neutral gray) for YOLO/detection training, or `#FFFFFF` for white-background product catalogs."
        ),
    )
    pad_color_bgr = _hex_to_bgr(pad_color_hex)

    quality = 95
    png_compression = 4
    if output_format in {".jpg", ".webp"}:
        quality = st.slider(
            "Output Quality",
            min_value=50,
            max_value=100,
            value=95,
            key="image_export_quality",
            help=(
                "**What it does:** Lossy quality level (higher = sharper, larger file).\n\n"
                "**When to lower (75–85):** Saving storage on large training datasets.\n\n"
                "**When to keep high (90–100):** Fine text, edges, or archival outputs."
            ),
        )
    else:
        png_compression = st.slider(
            "PNG Compression",
            min_value=0,
            max_value=9,
            value=4,
            key="image_export_png_compression",
            help=(
                "**What it does:** Lossless zlib compression level (`0` = fastest/largest, `9` = slowest/smallest).\n\n"
                "**Note:** Quality is identical at every level — only export speed vs. file size changes."
            ),
        )

    options = (target_width, target_height, output_format, interpolation, pad_color_bgr, quality, png_compression)
    if st.session_state.get("image_export_options") != options:
        st.session_state["image_export_options"] = options
        st.session_state.pop("image_export_result", None)
        st.session_state.pop("image_export_zip_bytes", None)

    if st.button(
        "Prepare Resized Image",
        width="stretch",
        key="image_prepare_export",
    ):
        with st.spinner("Resizing and encoding image..."):
            resized = letterbox_resize(
                buffer.get_final_output(),
                target_size=(target_width, target_height),
                interpolation=interpolation,
                fill_color=pad_color_bgr,
            )
            encoded, extension, mime = encode_image(
                resized,
                output_format.lstrip("."),
                quality=quality,
                png_compression=png_compression,
                jpeg_background_bgr=pad_color_bgr,
            )
            selected_name = st.session_state.get(
                "image_selected_name", "processed_image"
            )
            st.session_state["image_export_result"] = {
                "bytes": encoded,
                "extension": extension,
                "mime": mime,
                "filename": PurePosixPath(selected_name).with_suffix(
                    extension
                ).name,
                "preview_bgr": resized,
            }

    export_result = st.session_state.get("image_export_result")
    if export_result:
        st.image(
            bgr_to_display(export_result["preview_bgr"]),
            caption=(
                f"Export preview: {target_width}x{target_height} "
                f"{output_format}"
            ),
            width="stretch",
        )
        st.download_button(
            "Download Processed Image",
            data=export_result["bytes"],
            file_name=export_result["filename"],
            mime=export_result["mime"],
            width="stretch",
            key="image_download_processed",
        )

    _render_image_lineage_download(buffer)

    source_items = st.session_state.get("image_source_items", [])
    if len(source_items) > 1 and st.button(
        "Build ZIP Export",
        width="stretch",
        key="image_build_zip",
    ):
        buffers = st.session_state["image_buffers"]
        archive_buffer = io.BytesIO()
        with st.spinner("Resizing and packaging image dataset..."):
            with zipfile.ZipFile(
                archive_buffer,
                mode="w",
                compression=zipfile.ZIP_DEFLATED,
                compresslevel=6,
            ) as archive:
                for item in source_items:
                    member = buffers.get(item["name"])
                    image = member.get_final_output() if member is not None else decode_image_bytes(item["bytes"])
                    resized = letterbox_resize(
                        image,
                        target_size=(target_width, target_height),
                        interpolation=interpolation,
                        fill_color=pad_color_bgr,
                    )
                    encoded, extension, _ = encode_image(
                        resized,
                        output_format.lstrip("."),
                        quality=quality,
                        png_compression=png_compression,
                        jpeg_background_bgr=pad_color_bgr,
                    )
                    archive.writestr(
                        _export_name(item["name"], extension),
                        encoded,
                    )
        st.session_state["image_export_zip_bytes"] = archive_buffer.getvalue()

    if st.session_state.get("image_export_zip_bytes"):
        st.download_button(
            "Download Processed ZIP",
            data=st.session_state["image_export_zip_bytes"],
            file_name="processed_images.zip",
            mime="application/zip",
            width="stretch",
            key="image_download_zip",
        )
