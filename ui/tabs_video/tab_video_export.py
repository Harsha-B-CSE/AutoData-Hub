"""Processed video playback, frame archive and telemetry downloads."""

from __future__ import annotations

import streamlit as st

from modules.video.artifacts import manifest_bytes
from ui.tabs.tab_video import render_video_download_panel
from ui.utils_ux import render_tab_guidance_header


def render_tab_video_export(result, source_name: str) -> None:
    """Play and download the current run, keeping diagnostic samples available independently."""
    render_tab_guidance_header(
        title="Video Export Studio",
        objective="Play the processed movie and download it or its extracted frames.",
        methodology=(
            "The MP4 contains the full processed timeline. The ZIP contains the sampled, "
            "stabilized PNGs named by source frame index and a JSON diagnostics manifest."
        ),
        deliverable="1080p MP4, extracted frames ZIP, and a separate telemetry JSON download.",
    )
    render_video_download_panel(result.module_result.metrics)
    st.download_button(
        "Download Video Telemetry (JSON)",
        data=manifest_bytes(result, source_name),
        file_name="video_telemetry_manifest.json",
        mime="application/json",
        width="stretch",
        key="video_download_manifest",
        on_click="ignore",
    )
