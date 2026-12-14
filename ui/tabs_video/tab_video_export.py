"""Processed video playback, frame archive and telemetry downloads."""

from __future__ import annotations

import streamlit as st

from core.lineage import PipelineManifest
from modules.video.artifacts import manifest_bytes
from modules.video.pipeline_video import build_video_lineage_manifest
from ui.tabs.tab_video import render_video_download_panel
from ui.utils_ux import render_tab_guidance_header


def _video_lineage_manifest(result, source_name: str = "") -> PipelineManifest:
    """PipelineManifest for this video run: input hash, CRF, and restoration parameters."""
    return build_video_lineage_manifest(result, source_name)


def _render_video_lineage_download(result, source_name: str) -> None:
    """One-click PipelineManifest (.json) lineage export for the active video run."""
    try:
        manifest = _video_lineage_manifest(result, source_name)
        quality = manifest.quality_delta
        parameters = manifest.parameters
        st.caption(
            "Lineage — "
            f"tier {parameters.get('processing_tier')} | "
            f"CRF {parameters.get('selected_crf')} "
            f"({parameters.get('motion_complexity_tier')} complexity) | "
            f"temporal gain {float(quality.get('temporal_consistency_gain') or 0.0):.3f}"
        )
        st.download_button(
            "Download Video Lineage (.json)",
            data=manifest.to_json().encode("utf-8"),
            file_name="video_lineage_manifest.json",
            mime="application/json",
            width="stretch",
            key="video_download_lineage",
            on_click="ignore",
        )
    except Exception as exc:
        st.warning(f"Video lineage manifest unavailable: {exc}")


def render_tab_video_export(result, source_name: str) -> None:
    """Play and download the current run, keeping diagnostic samples available independently."""
    render_tab_guidance_header(
        title="Video Export Studio",
        objective="Play the processed movie and download it or its extracted frames.",
        methodology=(
            "The MP4 contains the full processed timeline. The ZIP contains the sampled, "
            "stabilized PNGs named by source frame index and a JSON diagnostics manifest. "
            "The lineage JSON binds the source hash, processing tier, adaptive CRF, temporal "
            "consistency gain, and color/restoration parameters for reproducibility."
        ),
        deliverable="1080p MP4, extracted frames ZIP, telemetry JSON, and a reproduction lineage JSON.",
    )
    render_video_download_panel(result.module_result.metrics)
    _render_video_lineage_download(result, source_name)
    st.download_button(
        "Download Video Telemetry (JSON)",
        data=manifest_bytes(result, source_name),
        file_name="video_telemetry_manifest.json",
        mime="application/json",
        width="stretch",
        key="video_download_manifest",
        on_click="ignore",
    )
