"""Audit the published MP4 without generating or substituting an artifact.

Start FastAPI on loopback for the HTTP probe, or pass --url with the complete
stream or job export URL. A finished file cannot establish how it was published.
"""

import argparse
import hashlib
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import av
import cv2
import httpx


ROOT_DIR = Path(__file__).resolve().parents[1]
OUT_DIR = Path(os.environ.get("STORAGE_BASE_DIR", ROOT_DIR / "storage")).resolve() / "out"
TARGET_VIDEO = OUT_DIR / "video_processed_1080p.mp4"
DEFAULT_URL = "http://127.0.0.1:8000/api/v1/video/stream"


def _inspect_media(path: Path) -> str:
    if not path.is_file():
        alternatives = sorted(p.name for p in path.parent.glob("*.mp4") if p.is_file())
        raise ValueError(f"Missing {path}. Alternative MP4 names (not substitutes): {alternatives}")
    size = path.stat().st_size
    if size == 0:
        raise ValueError(f"{path.name} is empty (0 bytes).")

    with av.open(str(path), options={"protocol_whitelist": "file"}) as media:
        # FFmpeg uses the same demuxer for QuickTime, 3GP and MP4. Check the file brands too.
        major = media.metadata.get("major_brand", "").strip().lower()
        compatible = media.metadata.get("compatible_brands", "").lower()
        brands = [major, *(compatible[i:i + 4].strip() for i in range(0, len(compatible), 4))]
        mp4_brand = any(b.startswith("iso") or b in {"mp41", "mp42", "avc1", "m4v", "dash", "cmfc", "cmfs"} for b in brands)
        if "mp4" not in media.format.name.split(",") or major.startswith(("qt", "3gp", "3g2")) or not mp4_brand:
            raise ValueError(f"Not an MP4 container: demuxer={media.format.name}, brand={major!r}.")
        if not media.streams.video or not media.streams.audio:
            raise ValueError("Expected both an H.264 video track and an AAC audio track.")
        video, audio = media.streams.video[0], media.streams.audio[0]
        codecs = video.codec_context.name, audio.codec_context.name
        if codecs != ("h264", "aac"):
            raise ValueError(f"Expected H.264/AAC, found {codecs[0]}/{codecs[1]}.")
        if (video.width, video.height) != (1920, 1080):
            raise ValueError(f"Expected 1920x1080, found {video.width}x{video.height}.")
        fps = float(video.average_rate or video.guessed_rate or 0)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("No positive, finite video frame rate.")

        frames = audio_samples = 0
        for packet in media.demux(video, audio):
            if packet.is_corrupt:
                raise ValueError("Demuxer marked a packet corrupt.")
            for frame in packet.decode():
                if frame.is_corrupt:
                    raise ValueError("Decoder marked a frame corrupt.")
                if isinstance(frame, av.VideoFrame):
                    if ((frame.width, frame.height) != (1920, 1080) or frame.interlaced_frame
                            or frame.format.name not in ("yuv420p", "yuvj420p")):
                        raise ValueError("Expected progressive 1920x1080, 8-bit 4:2:0 video throughout.")
                    frames += 1
                else:
                    audio_samples += frame.samples
        if not frames or not audio_samples or (video.frames and frames != video.frames):
            raise ValueError(f"Incomplete decode: {frames} video frames (declared {video.frames}), {audio_samples} audio samples.")
        duration = float(video.duration * video.time_base) if video.duration else frames / fps
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("No positive, finite video duration.")

    cap = cv2.VideoCapture(str(path))
    try:
        ok, image = cap.read()
        if not cap.isOpened() or not ok or image is None or image.shape[:2] != (1080, 1920):
            raise ValueError("OpenCV could not read a 1920x1080 frame.")
    finally:
        cap.release()
    return (f"{size:,} bytes; MP4 H.264/AAC, 1920x1080 progressive, {fps:.3f} fps, "
            f"{frames} frames, {duration:.3f} s, {audio_samples} decoded audio samples.")


def _matches_player_input(data, path: Path) -> bool:
    if isinstance(data, (str, Path)):
        return Path(data).is_file() and Path(data).samefile(path)
    if isinstance(data, (bytes, bytearray, memoryview)):
        digest = hashlib.sha256(data).digest()
    elif hasattr(data, "read") and not getattr(data, "closed", True) and data.seekable():
        position = data.tell()
        try:
            digest = hashlib.file_digest(data, "sha256").digest()
        finally:
            data.seek(position)
    else:
        return False
    with path.open("rb") as local:
        return digest == hashlib.file_digest(local, "sha256").digest()


def _check_ui(path: Path) -> str:
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    from core.schema_inference import ExecutionStatus, ModuleResult
    from modules.video.pipeline_video import VideoTransformResult

    # Mount the actual Export Studio with an inert result. Do not run an encoder
    # or click any download button: the audit must not create its own deliverable.
    view = AppTest.from_string(
        "import streamlit as st\nfrom ui.tabs_video.tab_video_export import render_tab_video_export\n"
        "render_tab_video_export(st.session_state.audit_result, 'video.mp4')"
    )
    view.session_state["audit_result"] = VideoTransformResult(
        status=ExecutionStatus.SUCCESS, module_result=ModuleResult.success("video_processing", "audit")
    )
    # Supply the same registered file paths as a finished run without generating media.
    view.session_state["video_output_path"] = path
    view.session_state["video_zip_path"] = path.with_name("video_frames_archive.zip")
    player = st.video
    matched = []

    def observe(data, *args, **kwargs):
        matched.append(path.is_file() and _matches_player_input(data, path))
        return player(data, *args, **kwargs)

    with patch.object(st, "video", observe):
        view.run(timeout=30)
    if view.exception:
        raise ValueError(f"Export Studio exception: {view.exception[0].message}")
    if not path.is_file():
        for banner in view.warning:
            text = banner.value.lower()
            if ("video" in text or "mp4" in text) and any(
                term in text for term in ("missing", "not found", "unavailable", "not available", "no processed", "not yet")
            ):
                return f"Missing-file warning rendered: {banner.value} (playback not testable)."
        raise ValueError(f"Target missing; {len(view.get('video'))} video widgets and no missing-video st.warning in Export Studio.")
    if not any(matched) or not view.get("video"):
        raise ValueError("Export Studio did not render st.video with the target path or matching binary data.")
    return "Export Studio rendered st.video for the actual file (widget check, not browser playback)."


def _check_http(client, url: str, path: Path) -> str:
    size = path.stat().st_size if path.is_file() else 0
    start = size // 2
    end = min(start + 15, size - 1) if size else 15
    headers = {"Accept-Encoding": "identity"}
    with client.stream("GET", url, headers={**headers, "Range": f"bytes={start}-{end}"}) as response:
        mime = response.headers.get("content-type", "").partition(";")[0].strip().lower()
        span = response.headers.get("content-range")
        if (response.status_code != 206 or mime != "video/mp4" or not size
                or response.headers.get("accept-ranges", "").lower() != "bytes"
                or span != f"bytes {start}-{end}/{size}"):
            raise ValueError(f"Range GET: HTTP {response.status_code}, Content-Type={mime!r}, "
                             f"Accept-Ranges={response.headers.get('accept-ranges')!r}, Content-Range={span!r}.")
        with path.open("rb") as local:
            local.seek(start)
            expected = local.read(end - start + 1)
        if len(expected) != end - start + 1:
            raise ValueError("The local file changed while checking the byte range.")
        chunks = response.iter_bytes(chunk_size=len(expected))
        if next(chunks, None) != expected or next(chunks, None) is not None:
            raise ValueError("Range body differs from the on-disk MP4.")

    with client.stream("GET", url, headers=headers) as response:
        mime = response.headers.get("content-type", "").partition(";")[0].strip().lower()
        if response.status_code != 200 or mime != "video/mp4":
            raise ValueError(f"Full GET: HTTP {response.status_code}, Content-Type={mime!r}.")
        with path.open("rb") as local:
            for chunk in response.iter_bytes(chunk_size=64 * 1024):
                if local.read(len(chunk)) != chunk:
                    raise ValueError("Full response differs from the on-disk MP4.")
            if local.read(1):
                raise ValueError("Full response ended before the on-disk MP4.")
    return f"HTTP 200 video/mp4 matched disk; HTTP 206 returned the exact bytes {start}-{end}/{size}."


def verify_video_artifact(url: str = DEFAULT_URL) -> bool:
    print(f"Video deliverable: {TARGET_VIDEO}\nREST endpoint: {url}")

    def snapshot():
        try:
            info = TARGET_VIDEO.stat()
        except FileNotFoundError:
            return None
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns

    try:
        initial = snapshot()
    except OSError as exc:
        print(f"[FAIL] Cannot stat the target: {exc}")
        return False
    success = True
    with httpx.Client(timeout=10, trust_env=False) as client:
        checks = (("File/codec", _inspect_media, (TARGET_VIDEO,)), ("Streamlit", _check_ui, (TARGET_VIDEO,)),
                  ("REST", _check_http, (client, url, TARGET_VIDEO)))
        for label, check, args in checks:
            try:
                detail = check(*args)
            except (OSError, ValueError, RuntimeError, ImportError, av.FFmpegError, cv2.error, httpx.HTTPError) as exc:
                print(f"[FAIL] {label}: {exc}")
                success = False
            else:
                print(f"[PASS] {label}: {detail}")
    try:
        if snapshot() != initial:
            raise ValueError("The target changed during the audit; rerun against a stable publication.")
    except (OSError, ValueError) as exc:
        print(f"[FAIL] Snapshot: {exc}")
        success = False
    print("[REVIEW] Atomic publication cannot be inferred from a finished MP4. Trace the closed scratch file to the final replace in the video writer.")
    print("Runtime checks passed." if success else "Runtime checks failed.")
    return success


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DEFAULT_URL, help="Full HTTP URL serving this exact MP4 (default: %(default)s).")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT_DIR))  # Support direct invocation from any working directory.
    raise SystemExit(0 if verify_video_artifact(args.url) else 1)
