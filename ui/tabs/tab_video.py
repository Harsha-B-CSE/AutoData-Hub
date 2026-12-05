"""Playback and co-located downloads for the current Video workspace run."""

from contextlib import contextmanager
from functools import partial
import os
from pathlib import Path

import streamlit as st

from modules.video.artifacts import file_signature, media_snapshots


@contextmanager
def _open_published(path: Path, signature: tuple):
    if path not in media_snapshots():
        raise FileNotFoundError("This media file is no longer published. Refresh the export view.")
    with path.open("rb") as stream:
        if file_signature(os.fstat(stream.fileno())) != signature:
            raise ValueError("This media file has been replaced. Refresh the export view.")
        yield stream


def _download_bytes(path: Path, signature: tuple) -> bytes:
    with _open_published(path, signature) as stream:
        size = os.fstat(stream.fileno()).st_size
        data = stream.read(size)
        if len(data) != size or file_signature(os.fstat(stream.fileno())) != signature:
            raise ValueError("The media file changed during download. Refresh the export view.")
        return data


def _download_button(column, path: Path, signature: tuple, *, label: str, key: str) -> None:
    column.download_button(
        label, data=partial(_download_bytes, path, signature), file_name=path.name,
        mime="video/mp4" if path.suffix.lower() == ".mp4" else "application/zip",
        key=key, width="stretch", on_click="ignore",
    )


def render_video_download_panel() -> None:
    """Render the registered MP4 and put its download panel directly below the player."""
    files = media_snapshots() if st.session_state.get("video_output_path") else {}
    signatures = st.session_state.get("video_artifact_signatures")

    def registered(key, extension):
        stored = st.session_state.get(key)
        if not isinstance(stored, (str, os.PathLike)) or not stored:
            return None
        path = Path(stored)
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[2] / path
        if (path.suffix.lower() == extension and path in files
                and (signatures is None or signatures.get(path.name) == files[path])):
            return path
        return None

    video = registered("video_output_path", ".mp4")
    if video:
        try:
            with _open_published(video, files[video]) as stream:
                st.video(stream, format="video/mp4")
        except (OSError, ValueError):
            video = None
    if not video:
        st.warning("The processed video for this run is missing or has been replaced. Run the video pipeline to publish it again.")
        return

    st.markdown("### ⬇️ Download Enhanced Media Artifacts")
    left, right = st.columns(2)
    _download_button(left, video, files[video], label="🎬 Download Processed Video (.mp4)", key="dl_video_mp4_in_tab")
    archive = registered("video_zip_path", ".zip")
    if archive:
        _download_button(right, archive, files[archive], label="📦 Download Extracted Frames (.zip)", key="dl_video_zip_in_tab")
