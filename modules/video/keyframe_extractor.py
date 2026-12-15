"""Streamed memory-bounded video frame and keyframe extraction."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from fractions import Fraction
import io
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
from typing import Any, BinaryIO, Dict, Iterator, Tuple

import cv2
import numpy as np
from dotenv import load_dotenv

try:
    import av
except Exception:
    av = None

# Load .env if present; idempotent and safe when absent (no exception raised).
load_dotenv()


# Worker buffer allowance, not an RSS limit. Leave headroom for imports,
# allocators, and native codec state inside a roughly 500 MB worker.
_DEFAULT_MEMORY_BUDGET_BYTES = 224 * 1024 * 1024
_DEFAULT_UPLOAD_BYTES = 200 * 1024 * 1024
MAX_MEMORY_BUDGET_BYTES = _DEFAULT_MEMORY_BUDGET_BYTES
MAX_UPLOAD_BYTES = _DEFAULT_UPLOAD_BYTES
_CHUNK_BYTES = 256 * 1024
_FIXED_WORKSPACE = 1024 * 1024
_MAX_DECODE_PIXELS = 4096 * 2160

# Env-configurable clamp bounds (MiB).
_MIN_BUDGET_MIB = 64
_MAX_BUDGET_MIB = 8192
_MIN_UPLOAD_MIB = 64
_MAX_UPLOAD_MIB = 8192
_MIN_KEYFRAMES = 1
_MAX_KEYFRAMES = 10000
_DEFAULT_MAX_KEYFRAMES = 120
_DEFAULT_CUDA_BUDGET_MIB = 1024


def _parse_env_int(name: str, default: int, minimum: int, maximum: int) -> int:
    """Parse an env var int, clamping to [minimum, maximum]; fallback to default on malformed/absent."""
    try:
        raw = os.getenv(name)
        if raw is None:
            return default
        value = int(raw)
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, value))


def _env_or_constant(env_name: str, current_constant: int, default_constant: int,
                     default_mib: int, min_mib: int, max_mib: int) -> int:
    """Return env value when set and constant is at default; else the constant.

    Lets `.env` edits and ``monkeypatch.setenv`` take effect at runtime, while
    keeping module-level constants monkeypatchable for existing tests.
    """
    if os.getenv(env_name) is not None and current_constant == default_constant:
        return _parse_env_int(env_name, default_mib, min_mib, max_mib) * 1024 * 1024
    return current_constant


def get_video_memory_budget_bytes() -> int:
    """Resolve the working memory budget from VIDEO_MEMORY_BUDGET_MIB (env or .env).

    Falls back to the module-level constant when the env var is absent or
    malformed, so existing imports/tests that monkeypatch the constant keep
    working when no env override is present.
    """
    return _env_or_constant("VIDEO_MEMORY_BUDGET_MIB", MAX_MEMORY_BUDGET_BYTES,
                            _DEFAULT_MEMORY_BUDGET_BYTES,
                            _DEFAULT_MEMORY_BUDGET_BYTES // (1024 * 1024),
                            _MIN_BUDGET_MIB, _MAX_BUDGET_MIB)


def get_video_max_upload_bytes() -> int:
    """Resolve the max staged upload bytes from VIDEO_MAX_UPLOAD_MIB (env or .env)."""
    return _env_or_constant("VIDEO_MAX_UPLOAD_MIB", MAX_UPLOAD_BYTES,
                            _DEFAULT_UPLOAD_BYTES,
                            _DEFAULT_UPLOAD_BYTES // (1024 * 1024),
                            _MIN_UPLOAD_MIB, _MAX_UPLOAD_MIB)


def get_video_max_keyframes() -> int:
    """Resolve the max sampled keyframes from VIDEO_MAX_KEYFRAMES (env or .env)."""
    if os.getenv("VIDEO_MAX_KEYFRAMES") is not None:
        return _parse_env_int("VIDEO_MAX_KEYFRAMES", _DEFAULT_MAX_KEYFRAMES,
                              _MIN_KEYFRAMES, _MAX_KEYFRAMES)
    return _DEFAULT_MAX_KEYFRAMES


def get_video_cuda_memory_budget_bytes() -> int:
    """Resolve the optional CUDA workspace ceiling from VIDEO_CUDA_MEMORY_BUDGET_MIB."""
    return _parse_env_int("VIDEO_CUDA_MEMORY_BUDGET_MIB", _DEFAULT_CUDA_BUDGET_MIB,
                          256, _MAX_BUDGET_MIB) * 1024 * 1024


def prefer_gpu() -> bool:
    """Resolve PREFER_GPU (env or .env); defaults to true."""
    raw = os.getenv("PREFER_GPU")
    if raw is None:
        return True
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def should_prefer_gpu() -> bool:
    """Alias for :func:`prefer_gpu`; resolves whether CUDA should be primary."""
    return prefer_gpu()


@dataclass(frozen=True)
class VideoMetadata:
    """Stream metadata probed from a video container."""

    source_name: str
    fps: float
    frame_count: int
    width: int
    height: int
    duration_seconds: float


@dataclass
class ExtractedKeyframe:
    """Single decoded video frame with stream index and timestamp."""

    frame_index: int
    timestamp_sec: float
    image_bgr: np.ndarray


@dataclass(frozen=True)
class StagedVideoUpload:
    """An already staged upload; its compressed bytes still count toward the budget."""

    path: Path
    name: str


def _positive_int(value: int, name: str) -> int:
    try:
        value = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a positive integer.") from exc
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return value


@contextmanager
def open_video_source(
    video_source: Any, *, memory_budget_bytes: int | None = None,
) -> Iterator[Tuple[Path, str]]:
    """Stage without cloning uploads; rewind and restore seekable streams."""
    if memory_budget_bytes is None:
        memory_budget_bytes = get_video_memory_budget_bytes()
    budget = min(_positive_int(memory_budget_bytes, "memory_budget_bytes"), get_video_memory_budget_bytes())
    if isinstance(video_source, (str, os.PathLike, StagedVideoUpload)):
        staged = isinstance(video_source, StagedVideoUpload)
        path = video_source.path if staged else Path(video_source)
        if not path.is_file():
            raise ValueError(f"Video file does not exist: {path}")
        if not path.stat().st_size:
            raise ValueError("Video payload is empty.")
        yield path, video_source.name if staged else path.name
        return

    if isinstance(video_source, dict):
        payload = video_source.get("source", video_source.get("bytes", b""))
        name = str(video_source.get("filename") or video_source.get("name") or "video.mp4")
    else:
        payload = video_source
        name = str(getattr(payload, "name", "video.mp4"))

    # Charge uploads as resident even when a supplied stream is disk-backed.
    # The chunk allowance is separate from the compressed payload itself.
    chunk_size = min(_CHUNK_BYTES, max(1, budget // 8))
    is_buffer = isinstance(payload, (bytes, bytearray, memoryview))
    limit = min(get_video_max_upload_bytes(), budget if is_buffer else budget - chunk_size)
    oversize = f"Video upload exceeds the {limit}-byte staging limit for this budget."
    suffix = Path(name).suffix
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / ("upload" + (suffix if 0 < len(suffix) <= 10 else ".mp4"))
        with path.open("wb") as target:
            if is_buffer:
                with memoryview(payload) as view:
                    if view.nbytes > limit:
                        raise ValueError(oversize)
                    if not view.c_contiguous:
                        raise ValueError("Video payload must be a contiguous byte buffer.")
                    target.write(view.cast("B"))
            elif hasattr(payload, "read"):
                pos = None
                try:
                    if hasattr(payload, "seek") and hasattr(payload, "tell"):
                        try:
                            pos = payload.tell()
                            size = payload.seek(0, os.SEEK_END)
                        except OSError:  # pipes and other non-seekable uploads
                            pos = None
                        else:
                            if size is not None and size > limit:
                                raise ValueError(oversize)
                            payload.seek(0)
                    total = 0
                    while True:
                        request = min(chunk_size, limit - total + 1)
                        chunk = payload.read(request)
                        if not isinstance(chunk, (bytes, bytearray, memoryview)):
                            raise TypeError("Video stream must return binary data.")
                        count = memoryview(chunk).nbytes
                        if count > request or total + count > limit:
                            raise ValueError(oversize)
                        if not count:
                            break
                        target.write(chunk)
                        total += count
                        del chunk
                finally:
                    if pos is not None:
                        payload.seek(pos)
            else:
                raise TypeError("Expected a video path, byte buffer, or binary readable stream.")
            if not target.tell():
                raise ValueError("Video payload is empty.")
        yield path, name


@contextmanager
def _open_capture(path: Path, name: str) -> Iterator[Tuple[cv2.VideoCapture, VideoMetadata]]:
    # One decoder thread per capture, not a process-wide OpenCV thread setting.
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        if not cap.isOpened():
            raise ValueError(f"Could not open video stream with FFmpeg: {name}")
        width = cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0
        height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0
        if not (
            0 < width <= 4096 and 0 < height <= 4096
            and width == int(width) and height == int(height)
            and width * height <= _MAX_DECODE_PIXELS
        ):
            raise ValueError(
                f"Invalid or oversized source dimensions: {width} x {height} "
                f"(maximum {_MAX_DECODE_PIXELS} pixels; longest edge 4096)."
            )
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        if not np.isfinite(fps) or fps <= 0:
            fps = 30.0
        count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        frame_count = int(count) if np.isfinite(count) and count > 0 else 0
        yield cap, VideoMetadata(name, fps, frame_count, int(width), int(height), frame_count / fps)
    finally:
        cap.release()


def probe_video_metadata(video_source: Any) -> VideoMetadata:
    """Inspect video dimensions, FPS, and frame count without buffering frames."""
    with open_video_source(video_source) as (path, name):
        with _open_capture(path, name) as (_, metadata):
            return metadata


def _sampling_plan(
    metadata: VideoMetadata, max_dimension: int | None, budget: int,
    source_bytes: int, reserve_processing: bool,
) -> tuple[tuple[int, int], int, list[tuple[int, int]]]:
    width, height = metadata.width, metadata.height
    if max_dimension is not None:
        edge = _positive_int(max_dimension, "max_dimension")
        if edge < max(width, height):
            scale = edge / max(width, height)
            width, height = max(1, round(width * scale)), max(1, round(height * scale))
    pixels = width * height
    base = source_bytes + _FIXED_WORKSPACE
    # Each phase is (fixed workspace, bytes per retained sample). Decode and
    # analysis do not overlap. Allow for native reference/conversion buffers
    # at SOURCE resolution, even when the result is resized to a tiny preview.
    phases = [(base + 24 * metadata.width * metadata.height, 3 * pixels + 512)]
    if reserve_processing:
        # Grading has several live RGB float32 planes; sharpness/flow have
        # Sobel/flow pyramids. Reserve scratch plus original AND output and
        # Python diagnostics per sample. No change to the analysis algorithms.
        phases.append((base + 128 * pixels, 6 * pixels + 4096))
        # An on-demand Streamlit ZIP is spooled to disk, then returned as one
        # buffer alongside the frame pairs. Allow for incompressible PNGs.
        phases.append((base, 10 * pixels + 8192))
    capacity = min((budget - fixed) // per_sample for fixed, per_sample in phases)
    if capacity < 1:
        raise ValueError(
            f"Working memory budget ({budget} bytes) cannot fit one source "
            f"{metadata.width}x{metadata.height} / analysis {width}x{height} frame. "
            "Reduce the source or analysis resolution, or use a path instead of a resident upload."
        )
    return (width, height), capacity, phases


def _sample_frames(cap, metadata, size, stride, limit, progress) -> Iterator[ExtractedKeyframe]:
    sampled = 0
    while cap.grab():
        idx = progress["frames_scanned"]
        progress["frames_scanned"] += 1
        if (cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) != (
            metadata.width, metadata.height,
        ):
            raise ValueError("Video dimensions changed during decoding; refusing an unbudgeted frame.")
        if idx % stride:
            continue
        if sampled == limit:  # Look ahead without allocating another BGR frame.
            progress["sampling_stop_reason"] = "sample_limit"
            return
        ok, frame = cap.retrieve()
        if not ok or frame is None:
            progress["sampling_stop_reason"] = "decode_error"
            return
        if frame.shape != (metadata.height, metadata.width, 3) or frame.dtype != np.uint8:
            raise ValueError("Decoded frame layout differs from the budgeted 8-bit BGR dimensions.")
        if size != (metadata.width, metadata.height):
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        yield ExtractedKeyframe(idx, idx / metadata.fps, frame)
        del frame
        sampled += 1
    if progress["frames_scanned"] < metadata.frame_count:
        progress["sampling_stop_reason"] = "early_end_of_stream"


def iter_video_frames(
    video_path: str | os.PathLike[str],
    *,
    stride: int = 1,
    max_frames: int | None = None,
    max_dimension: int | None = None,
) -> Iterator[ExtractedKeyframe]:
    """Yield one sampled frame at a time; frames retained by the caller are external."""
    stride = _positive_int(stride, "stride")
    limit = None if max_frames is None else _positive_int(max_frames, "max_frames")
    path = Path(video_path)
    with _open_capture(path, path.name) as (cap, metadata):
        size, _, _ = _sampling_plan(metadata, max_dimension, get_video_memory_budget_bytes(), 0, False)
        progress = {"frames_scanned": 0, "sampling_stop_reason": "end_of_stream"}
        for count, item in enumerate(_sample_frames(cap, metadata, size, stride, None, progress), 1):
            yield item
            if count == limit:
                return
        if progress["sampling_stop_reason"] in ("decode_error", "early_end_of_stream"):
            raise ValueError(f"Video stream ended unexpectedly after {progress['frames_scanned']} frames.")


def extract_keyframes(
    video_source: Any,
    *,
    sample_every_n_frames: int = 1,
    max_keyframes: int | None = None,
    max_dimension: int | None = 1080,
    memory_budget_bytes: int | None = None,
    reserve_processing: bool = False,
    neural_native_scale: int = 0,
) -> Dict[str, Any]:
    """Extract sampled BGR frames, optionally reserving the downstream pipeline's workspace."""
    if memory_budget_bytes is None:
        memory_budget_bytes = get_video_memory_budget_bytes()
    budget = min(_positive_int(memory_budget_bytes, "memory_budget_bytes"), get_video_memory_budget_bytes())
    stride = _positive_int(sample_every_n_frames, "sample_every_n_frames")
    if max_keyframes is None:
        requested = get_video_max_keyframes()
    else:
        requested = _positive_int(max_keyframes, "max_keyframes")
    if budget <= _FIXED_WORKSPACE:
        raise ValueError("Working memory budget is too small for the decoder workspace.")
    with open_video_source(video_source, memory_budget_bytes=budget) as (path, name):
        source_bytes = 0 if isinstance(video_source, (str, os.PathLike)) else path.stat().st_size
        if source_bytes + _FIXED_WORKSPACE >= budget:
            raise ValueError("Video upload leaves too little working memory budget for the decoder.")
        with _open_capture(path, name) as (cap, metadata):
            size, capacity, phases = _sampling_plan(metadata, max_dimension, budget, source_bytes, reserve_processing)
            neural_workspace = 0
            if neural_native_scale:
                scale = _positive_int(neural_native_scale, "neural_native_scale")
                # The graph may produce 4x pixels even when keyframes are returned at 1x.
                # Allow for padding/fixed tiles, RGB floats, overlap weights and conversion.
                pw, ph = (max(128, (edge + 63) // 64 * 64) for edge in size)
                workspace = 32 * pw * ph * scale ** 2
                fixed = source_bytes + _FIXED_WORKSPACE + workspace
                per_sample = 6 * size[0] * size[1] + 4096
                neural_capacity = (budget - fixed) // per_sample
                if neural_capacity >= 1:
                    capacity = min(capacity, neural_capacity)
                    phases.append((fixed, per_sample))
                    neural_workspace = workspace
            progress = {"frames_scanned": 0, "sampling_stop_reason": "end_of_stream"}
            keyframes = list(_sample_frames(cap, metadata, size, stride, min(capacity, requested), progress))

    if not keyframes:
        raise ValueError("No readable frames found in the video stream.")
    if progress["sampling_stop_reason"] == "sample_limit":
        progress["sampling_stop_reason"] = "memory_budget" if capacity < requested else "max_keyframes"
    retained = sum(item.image_bgr.nbytes for item in keyframes)
    estimated_peak = max(fixed + len(keyframes) * per_sample for fixed, per_sample in phases)
    if progress["sampling_stop_reason"] == "end_of_stream":
        total, basis = progress["frames_scanned"], "observed_eof"
    elif metadata.frame_count and metadata.frame_count >= progress["frames_scanned"]:
        total, basis = metadata.frame_count, "container_estimate"
    else:
        total, basis = None, "unknown"
    return {
        **progress,
        "source_name": name,
        "fps": metadata.fps,
        "reported_frame_count": metadata.frame_count,
        "decoded_span_frames": keyframes[-1].frame_index + 1,
        "width": metadata.width,
        "height": metadata.height,
        "analysis_width": size[0],
        "analysis_height": size[1],
        "keyframes": keyframes,
        "keyframe_count": len(keyframes),
        "coverage_total_frames": total,
        "coverage_basis": basis,
        "coverage_ratio": len(keyframes) / total if total else None,
        "neural_workspace_bytes": neural_workspace,
        "memory_bytes": retained,
        "memory_mb": round(retained / (1024 * 1024), 3),
        "source_buffer_bytes": source_bytes,
        "estimated_peak_bytes": estimated_peak,
        "memory_budget_bytes": budget,
        "within_memory_budget": estimated_peak <= budget,
    }


def _get_ffmpeg_exe() -> str | None:
    """Return a bundled ffmpeg executable when available, else None.

    ``imageio_ffmpeg.get_ffmpeg_exe()`` is preferred when that package is
    installed; PyAV remains the primary backend because it is a declared
    dependency and bundles its own FFmpeg libraries.
    """
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        exe = None
    if exe and Path(str(exe)).is_file():
        return str(exe)
    return shutil.which("ffmpeg")


def _parse_ffmpeg_probe_output(text: str) -> Dict[str, Any]:
    """Parse the video line from ``ffmpeg -i`` stderr as a probe fallback."""
    import re

    video_line = ""
    for line in text.splitlines():
        if "Video:" in line:
            video_line = line
            break
    if not video_line:
        raise ValueError("No video stream found")
    codec_match = re.search(r"Video:\s*([A-Za-z0-9_]+)", video_line)
    codec = codec_match.group(1) if codec_match else ""
    dimensions = re.search(r"\b(\d{2,5})x(\d{2,5})\b", video_line)
    if not dimensions:
        raise ValueError("No video stream found")
    width, height = int(dimensions.group(1)), int(dimensions.group(2))
    pix_fmt = ""
    cleaned_line = re.sub(r"\([^)]*\)", "", video_line)
    parts = [part.strip() for part in cleaned_line.split(",")]
    for index, part in enumerate(parts):
        if re.search(r"\b\d{2,5}x\d{2,5}\b", part) and index > 0:
            previous = parts[index - 1].split("(")[0].strip()
            pix_fmt = previous.split()[-1] if previous else ""
            break
    fps_match = re.search(r"(\d+(?:\.\d+)?)\s*fps", video_line)
    fps = float(fps_match.group(1)) if fps_match else 30.0
    duration = 0.0
    duration_match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", text)
    if duration_match:
        duration = (
            int(duration_match.group(1)) * 3600
            + int(duration_match.group(2)) * 60
            + float(duration_match.group(3))
        )
    return {
        "width": width,
        "height": height,
        "fps": fps if fps > 0 else 30.0,
        "codec": codec,
        "pix_fmt": pix_fmt,
        "duration": duration,
        "nb_frames": int(round(duration * fps)) if duration > 0 and fps > 0 else 0,
    }


def _probe_with_bundled_ffmpeg(path: Path) -> Dict[str, Any]:
    exe = _get_ffmpeg_exe()
    if not exe:
        raise ValueError("No bundled ffmpeg executable is available to probe this stream.")
    result = subprocess.run([exe, "-i", str(path)], capture_output=True, text=True, check=False)
    return _parse_ffmpeg_probe_output(result.stderr or result.stdout or "")


def _stream_fps(stream: Any) -> float:
    rate = (
        getattr(stream, "average_rate", None)
        or getattr(stream, "guessed_rate", None)
        or getattr(stream, "base_rate", None)
    )
    try:
        fps = float(rate) if rate else 0.0
    except (TypeError, ValueError, OverflowError):
        return 0.0
    return fps if np.isfinite(fps) and fps > 0 else 0.0


def _probe_video_stream_info(video_source: Any) -> Dict[str, Any]:
    """Probe video stream metadata with PyAV instead of a system probe binary.

    Accepts a path, ``StagedVideoUpload``, byte buffer, binary file-like
    upload, or a ``{"source": ..., "filename": ...}`` mapping (all staged
    through :func:`open_video_source`).
    """
    with open_video_source(video_source) as (path, name):
        if av is None:
            return _probe_with_bundled_ffmpeg(Path(path))
        try:
            with av.open(str(path)) as container:
                if not container.streams.video:
                    raise ValueError("No video stream found")
                stream = container.streams.video[0]
                pix_fmt = ""
                codec = ""
                try:
                    codec = stream.codec_context.name or ""
                except Exception:
                    codec = ""
                try:
                    fmt = stream.codec_context.format
                    pix_fmt = getattr(fmt, "name", "") or str(fmt)
                except Exception:
                    pix_fmt = str(getattr(stream, "pix_fmt", "") or "")
                duration = 0.0
                if stream.duration is not None and stream.time_base is not None:
                    duration = float(stream.duration * stream.time_base)
                elif container.duration:
                    duration = float(container.duration * av.time_base)
                return {
                    "width": int(stream.width or 0),
                    "height": int(stream.height or 0),
                    "fps": _stream_fps(stream) or 30.0,
                    "codec": codec,
                    "pix_fmt": pix_fmt,
                    "duration": duration,
                    "nb_frames": int(stream.frames or 0),
                }
        except ValueError:
            raise
        except Exception as exc:
            try:
                return _probe_with_bundled_ffmpeg(Path(path))
            except Exception:
                raise ValueError(f"Could not probe video stream {name!r}: {exc}") from exc


def _has_audio_stream(video_source: Any) -> bool:
    """Check whether a source has an audio stream, without a system probe binary."""
    try:
        with open_video_source(video_source) as (path, _name):
            if av is None:
                return False
            with av.open(str(path)) as container:
                return bool(container.streams.audio)
    except Exception:
        return False


def _cuda_available() -> bool:
    """Check if CUDA/NVENC is available for hardware encoding."""
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        pass
    try:
        # Fallback: check if nvidia-smi is available
        import subprocess
        result = subprocess.run(["nvidia-smi"], capture_output=True, timeout=2)
        return result.returncode == 0
    except Exception:
        return False


def _select_encoder(use_cuda: bool) -> str:
    """Select best available encoder: NVENC H.264 on CUDA, else libx264."""
    if use_cuda and _cuda_available():
        return "h264_nvenc"
    return "libx264"


_LIBX264_PRESETS = frozenset({
    "ultrafast", "superfast", "veryfast", "faster", "fast",
    "medium", "slow", "slower", "veryslow", "placebo",
})
_NVENC_PRESETS = frozenset({
    "p1", "p2", "p3", "p4", "p5", "p6", "p7",
    "fast", "medium", "slow", "hp", "hq", "bd", "ll", "llhq", "llhp", "lossless",
})


def _normalize_encoder_preset(encoder_name: str, preset: Any) -> str:
    name = str(preset or "").strip().lower()
    if encoder_name == "libx264":
        return name if name in _LIBX264_PRESETS else "veryfast"
    if name in _NVENC_PRESETS:
        return name
    if name == "veryslow":
        return "p7"
    if name in {"slow", "slower"}:
        return "p6"
    return "p4"


def _clamp_crf(crf: Any) -> int:
    try:
        value = int(crf)
    except (TypeError, ValueError, OverflowError):
        value = 18
    return max(0, min(51, value))


def _encoder_setup(encoder_name: str, width: int, height: int, crf: Any, preset: Any) -> Tuple[str, Dict[str, str]]:
    quality = _clamp_crf(crf)
    if encoder_name == "h264_nvenc":
        return "yuv420p", {
            "preset": _normalize_encoder_preset(encoder_name, preset),
            "cq": str(quality),
            "rc": "vbr",
            "maxrate": "12M",
            "bufsize": "12M",
        }
    pix_fmt = "yuv420p" if width % 2 == 0 and height % 2 == 0 else "yuv444p"
    return pix_fmt, {
        "preset": _normalize_encoder_preset(encoder_name, preset),
        "crf": str(quality),
        "maxrate": "12M",
        "bufsize": "12M",
    }


def _fps_fraction(fps: Any) -> Fraction:
    try:
        value = float(fps)
    except (TypeError, ValueError, OverflowError):
        value = 30.0
    if not np.isfinite(value) or value <= 0:
        value = 30.0
    fraction = Fraction(value).limit_denominator(120000)
    return fraction if fraction > 0 else Fraction(30, 1)


@contextmanager
def _open_decode_container(video_path: Path) -> Iterator[Tuple[Any, Any, int, int, float]]:
    if av is None:
        raise RuntimeError(
            "PyAV (`av`) is required for streaming video decode; "
            "install PyAV or imageio-ffmpeg (no system ffmpeg is assumed)."
        )
    try:
        container = av.open(str(video_path))
    except Exception as exc:
        raise ValueError(f"Could not open video stream {Path(video_path).name!r}: {exc}") from exc
    try:
        if not container.streams.video:
            raise ValueError("No video stream found")
        stream = container.streams.video[0]
        width, height = int(stream.width or 0), int(stream.height or 0)
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid or oversized source dimensions: {width} x {height}.")
        yield container, stream, width, height, _stream_fps(stream) or 30.0
    finally:
        container.close()


class _RawFrameReader:
    """Readable shim yielding raw frames from a PyAV decode iterator."""

    def __init__(self, frames: Any, pix_fmt: str, width: int, height: int) -> None:
        self._frames = iter(frames)
        self._pix_fmt = pix_fmt if pix_fmt in {"bgr24", "rgb24"} else "bgr24"
        self._width = width
        self._height = height
        self._buffer = b""
        self._eof = False
        self.closed = False

    def readable(self) -> bool:
        return not self.closed

    def read(self, size: int = -1) -> bytes:
        if self.closed:
            return b""
        if size is None or size < 0:
            chunks = []
            while True:
                chunk = self.read(1024 * 1024)
                if not chunk:
                    break
                chunks.append(chunk)
            return b"".join(chunks)
        if size == 0:
            return b""
        out = bytearray()
        while len(out) < size:
            if self._buffer:
                take = min(size - len(out), len(self._buffer))
                out.extend(self._buffer[:take])
                self._buffer = self._buffer[take:]
            elif self._eof:
                break
            else:
                try:
                    frame = next(self._frames)
                except StopIteration:
                    self._eof = True
                    break
                self._buffer = frame.to_ndarray(format=self._pix_fmt).tobytes()
        return bytes(out)

    def readinto(self, buffer: Any) -> int:
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)

    def close(self) -> None:
        self.closed = True
        self._buffer = b""
        self._frames = iter(())

    def __enter__(self) -> "_RawFrameReader":
        return self

    def __exit__(self, *exc: Any) -> bool:
        self.close()
        return False


class _AvDecodeProcess:
    """Minimal process-like shim around a :class:`_RawFrameReader`."""

    def __init__(self, reader: _RawFrameReader) -> None:
        self.stdout = reader
        self.stdin = None
        self.stderr = None
        self.returncode: int | None = None

    def poll(self) -> int | None:
        if self.returncode is not None:
            return self.returncode
        return 0 if getattr(self.stdout, "_eof", False) else None

    def terminate(self) -> None:
        was_eof = getattr(self.stdout, "_eof", False)
        self.stdout.close()
        if self.returncode is None:
            self.returncode = 0 if was_eof else -15

    def kill(self) -> None:
        self.terminate()

    def wait(self, timeout: float | None = None) -> int:
        if self.returncode is None:
            self.terminate()
        assert self.returncode is not None
        return self.returncode

    def communicate(self, input: Any = None, timeout: float | None = None) -> Tuple[bytes, bytes]:
        try:
            while self.stdout.read(65536):
                pass
        finally:
            if self.returncode is None:
                self.returncode = 0
            self.stdout.close()
        return b"", b""


@contextmanager
def _ffmpeg_decode_pipe(
    video_path: Any,
    *,
    pix_fmt: str = "bgr24",
    hwaccel: str | None = None,
) -> Iterator[Tuple[_AvDecodeProcess, int, int, float]]:
    """Compatibility decode pipe backed by PyAV rather than a system ffmpeg.

    Yields ``(process, width, height, fps)`` where ``process.stdout.read(n)``
    emits raw frames (``width * height * 3`` bytes for ``bgr24``/``rgb24``).
    Hardware decode is not required: ``hwaccel="cuda"`` falls back to the
    bundled software decoder so decode works without system binaries.
    """
    with open_video_source(video_path) as (path, _name):
        with _open_decode_container(Path(path)) as (container, stream, width, height, fps):
            proc = _AvDecodeProcess(_RawFrameReader(container.decode(stream), pix_fmt, width, height))
            try:
                yield proc, width, height, fps
            finally:
                proc.terminate()


def _stream_video_frames_cv2(
    video_source: Any,
    *,
    sample_every_n_frames: int = 1,
    max_frames: int | None = None,
    max_dimension: int | None = None,
) -> Iterator[ExtractedKeyframe]:
    """Fallback frame streaming using cv2.VideoCapture (constant memory)."""
    stride = _positive_int(sample_every_n_frames, "sample_every_n_frames")
    limit = None if max_frames is None else _positive_int(max_frames, "max_frames")

    with open_video_source(video_source) as (path, _name):
        with _open_capture(Path(path), _name) as (cap, metadata):
            width, height = metadata.width, metadata.height
            fps = metadata.fps
            if max_dimension is not None:
                edge = _positive_int(max_dimension, "max_dimension")
                if edge < max(width, height):
                    scale = edge / max(width, height)
                    out_width = max(1, round(width * scale))
                    out_height = max(1, round(height * scale))
                else:
                    out_width, out_height = width, height
            else:
                out_width, out_height = width, height

            frame_idx = 0
            yielded = 0
            while cap.grab():
                current = frame_idx
                frame_idx += 1
                if current % stride:
                    continue
                if limit is not None and yielded >= limit:
                    break
                ok, frame = cap.retrieve()
                if not ok or frame is None:
                    break
                if frame.shape != (height, width, 3) or frame.dtype != np.uint8:
                    raise ValueError("Decoded frame layout differs from the expected 8-bit BGR dimensions.")
                image = frame.copy()
                if (out_width, out_height) != (width, height):
                    image = cv2.resize(image, (out_width, out_height), interpolation=cv2.INTER_AREA)
                yield ExtractedKeyframe(current, current / fps if fps else 0.0, image)
                yielded += 1
                del image


def stream_video_frames(
    video_source: Any,
    *,
    sample_every_n_frames: int = 1,
    max_frames: int | None = None,
    max_dimension: int | None = None,
    hwaccel: str | None = None,
    progress: dict | None = None,
) -> Iterator[ExtractedKeyframe]:
    """Stream frames using PyAV's bundled FFmpeg libraries (constant memory).

    Falls back to cv2.VideoCapture when PyAV cannot open the source.

    Args:
        video_source: Path/str, ``StagedVideoUpload``, byte buffer, binary
            file-like upload, or ``{"source": ..., "filename": ...}`` mapping.
        sample_every_n_frames: Sample every N frames (1 = every frame).
        max_frames: Maximum frames to yield (None = all).
        max_dimension: Resize longest edge to this (None = no resize).
        hwaccel: Accepted for compatibility; software decode is used when
            hardware decode is unavailable.
        progress: Optional dict to receive progress info (frames_scanned, sampling_stop_reason).

    Yields:
        ExtractedKeyframe with frame_index, timestamp_sec, image_bgr.
    """
    stride = _positive_int(sample_every_n_frames, "sample_every_n_frames")
    limit = None if max_frames is None else _positive_int(max_frames, "max_frames")

    if progress is None:
        progress = {}
    progress.setdefault("frames_scanned", 0)
    progress.setdefault("sampling_stop_reason", "end_of_stream")

    with open_video_source(video_source) as (path, _name):
        # Try PyAV first
        frame_idx = 0
        yielded = 0
        try:
            with _open_decode_container(Path(path)) as (container, stream, width, height, fps):
                if max_dimension is not None:
                    edge = _positive_int(max_dimension, "max_dimension")
                    if edge < max(width, height):
                        scale = edge / max(width, height)
                        out_width = max(1, round(width * scale))
                        out_height = max(1, round(height * scale))
                    else:
                        out_width, out_height = width, height
                else:
                    out_width, out_height = width, height

                reported_frames = int(getattr(stream, "frames", 0) or 0)
                for frame in container.decode(stream):
                    if (frame.width, frame.height) != (width, height):
                        raise ValueError("Video dimensions changed during decoding.")
                    current = frame_idx
                    frame_idx += 1
                    progress["frames_scanned"] = frame_idx
                    if current % stride:
                        del frame
                        continue
                    if limit is not None and yielded >= limit:
                        progress["sampling_stop_reason"] = "sample_limit"
                        del frame
                        break
                    image = frame.to_ndarray(format="bgr24")
                    if image.shape != (height, width, 3) or image.dtype != np.uint8:
                        raise ValueError("Decoded frame layout differs from the expected 8-bit BGR dimensions.")
                    image = image.copy()
                    if (out_width, out_height) != (width, height):
                        image = cv2.resize(image, (out_width, out_height), interpolation=cv2.INTER_AREA)
                    del frame
                    yield ExtractedKeyframe(current, current / fps if fps else 0.0, image)
                    yielded += 1
                    # Release the intermediate frame reference immediately so the
                    # consumer's weakref/GC checks pass before the next decode.
                    del image
                else:
                    # Loop completed naturally (no break)
                    if reported_frames and frame_idx < reported_frames:
                        progress["sampling_stop_reason"] = "early_end_of_stream"
                return
        except Exception:
            # Only fall back when PyAV could not start decoding; never replay
            # frames that were already yielded.
            if yielded:
                raise

        # cv2 fallback - mirrors _sample_frames behavior
        with _open_capture(Path(path), _name) as (cap, metadata):
            width, height = metadata.width, metadata.height
            fps = metadata.fps
            if max_dimension is not None:
                edge = _positive_int(max_dimension, "max_dimension")
                if edge < max(width, height):
                    scale = edge / max(width, height)
                    out_width = max(1, round(width * scale))
                    out_height = max(1, round(height * scale))
                else:
                    out_width, out_height = width, height
            else:
                out_width, out_height = width, height

            frame_idx = 0
            yielded = 0
            frames_scanned = 0
            while cap.grab():
                # Check for dimension changes on each grab (like _sample_frames)
                if (cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) != (
                    width, height,
                ):
                    raise ValueError("Video dimensions changed during decoding; refusing an unbudgeted frame.")
                current = frame_idx
                frame_idx += 1
                frames_scanned += 1
                progress["frames_scanned"] = frames_scanned
                if current % stride:
                    continue
                if limit is not None and yielded >= limit:
                    progress["sampling_stop_reason"] = "sample_limit"
                    break
                ok, frame = cap.retrieve()
                if not ok or frame is None:
                    progress["sampling_stop_reason"] = "decode_error"
                    break
                if frame.shape != (height, width, 3) or frame.dtype != np.uint8:
                    raise ValueError("Decoded frame layout differs from the expected 8-bit BGR dimensions.")
                image = frame.copy()
                if (out_width, out_height) != (width, height):
                    image = cv2.resize(image, (out_width, out_height), interpolation=cv2.INTER_AREA)
                yield ExtractedKeyframe(current, current / fps if fps else 0.0, image)
                yielded += 1
                del image, frame
            else:
                # Loop completed naturally (no break)
                if metadata.frame_count and frames_scanned < metadata.frame_count:
                    progress["sampling_stop_reason"] = "early_end_of_stream"


class _AvVideoEncodeWriter:
    """Binary writer accepting raw BGR24 frames and encoding them via PyAV."""

    def __init__(
        self,
        output_path: Path,
        width: int,
        height: int,
        fps: Fraction,
        *,
        encoder_name: str,
        pix_fmt: str,
        encoder_options: Dict[str, str],
        audio_path: Path | None = None,
    ) -> None:
        self._output_path = Path(output_path)
        self._width = width
        self._height = height
        self._frame_size = width * height * 3
        self._time_base = Fraction(fps.denominator, fps.numerator) if fps else Fraction(1, 30)
        self._pix_fmt = pix_fmt
        self._buffer = bytearray()
        self._frame_index = 0
        self._finished = False
        self.closed = False
        self._output = None
        self._video_stream = None
        self._audio_in = None
        self._audio_out = None
        self._audio_iter = None
        self._pending_audio = None
        # Encoder metadata for pipeline
        self.encoder_name = encoder_name
        self.cuda_used = encoder_name != "libx264"
        try:
            self._output = av.open(str(self._output_path), "w")
            if audio_path is not None:
                self._setup_audio_copy(Path(audio_path))
            video_stream = self._output.add_stream(encoder_name, rate=fps)
            video_stream.width = width
            video_stream.height = height
            video_stream.pix_fmt = pix_fmt
            video_stream.time_base = self._time_base
            try:
                video_stream.codec_context.time_base = self._time_base
            except Exception:
                pass
            video_stream.options = dict(encoder_options)
            self._video_stream = video_stream
        except BaseException:
            self._close_resources()
            raise

    def _setup_audio_copy(self, audio_path: Path) -> None:
        ain = None
        try:
            ain = av.open(str(audio_path))
            if not ain.streams.audio:
                ain.close()
                return
            in_stream = ain.streams.audio[0]
            in_codec = in_stream.codec_context
            out_stream = self._output.add_stream(in_codec.name)
            fmt = getattr(in_codec, "format", None)
            if fmt is not None:
                try:
                    out_stream.format = fmt.name
                except Exception:
                    pass
            layout = getattr(in_stream, "layout", None) or getattr(in_codec, "layout", None)
            if layout is not None:
                try:
                    out_stream.layout = layout.name
                except Exception:
                    pass
            sample_rate = getattr(in_codec, "sample_rate", None) or getattr(in_stream, "rate", None)
            if sample_rate:
                try:
                    out_stream.sample_rate = int(sample_rate)
                except Exception:
                    pass
            if in_stream.time_base is not None:
                try:
                    out_stream.time_base = in_stream.time_base
                except Exception:
                    pass
            try:
                out_stream.profile = in_stream.profile
            except Exception:
                pass
            extradata = getattr(in_codec, "extradata", None)
            if extradata:
                try:
                    out_stream.codec_context.extradata = extradata
                except Exception:
                    pass
            self._audio_in = ain
            self._audio_out = out_stream
            self._audio_iter = iter(ain.demux(audio=0))
            self._advance_audio()
        except Exception:
            self._audio_in = None
            self._audio_out = None
            self._audio_iter = None
            self._pending_audio = None
            if ain is not None:
                try:
                    ain.close()
                except Exception:
                    pass

    def _advance_audio(self) -> None:
        self._pending_audio = None
        if self._audio_iter is None:
            return
        for packet in self._audio_iter:
            if packet.size:
                self._pending_audio = packet
                return

    def _drain_audio(self, upto: Fraction | None) -> None:
        while self._pending_audio is not None:
            packet = self._pending_audio
            pts = packet.pts if packet.pts is not None else packet.dts
            if upto is not None and pts is not None and packet.time_base is not None:
                if pts * packet.time_base > upto:
                    break
            packet.stream = self._audio_out
            self._output.mux(packet)
            self._advance_audio()

    def _mux_video_packets(self, packets: Any) -> None:
        for packet in packets:
            if self._pending_audio is not None and packet.pts is not None and packet.time_base is not None:
                self._drain_audio(packet.pts * packet.time_base)
            self._output.mux(packet)

    def _encode_raw_frame(self, raw: bytes) -> None:
        image = np.frombuffer(raw, dtype=np.uint8).reshape(self._height, self._width, 3).copy()
        frame = av.VideoFrame.from_ndarray(image, format="bgr24")
        frame.pts = self._frame_index
        frame.time_base = self._time_base
        self._frame_index += 1
        if self._pix_fmt != "bgr24":
            frame = frame.reformat(format=self._pix_fmt)
        self._mux_video_packets(self._video_stream.encode(frame))

    def write(self, data: Any) -> int:
        if self.closed or self._finished:
            raise ValueError("Video encode pipe is closed.")
        if data is None:
            raise TypeError("Video encode pipe requires bytes-like frame data.")
        try:
            view = memoryview(data)
        except TypeError:
            view = memoryview(bytes(data))
        if view.itemsize != 1:
            view = view.cast("B")
        chunk = view.tobytes()
        self._buffer.extend(chunk)
        while len(self._buffer) >= self._frame_size:
            raw = bytes(self._buffer[:self._frame_size])
            del self._buffer[:self._frame_size]
            self._encode_raw_frame(raw)
        return len(chunk)

    def flush(self) -> None:
        if self.closed:
            raise ValueError("Video encode pipe is closed.")

    def writable(self) -> bool:
        return not self.closed

    def readable(self) -> bool:
        return False

    def seekable(self) -> bool:
        return False

    def _close_resources(self) -> None:
        if self._output is not None:
            try:
                self._output.close()
            except Exception:
                pass
            self._output = None
        if self._audio_in is not None:
            try:
                self._audio_in.close()
            except Exception:
                pass
            self._audio_in = None
        self._audio_iter = None
        self._pending_audio = None
        self._buffer.clear()

    def finish(self) -> None:
        if self._finished:
            return
        self._finished = True
        self.closed = True
        try:
            if self._buffer:
                raise ValueError(
                    f"Incomplete raw video frame: {len(self._buffer)} of {self._frame_size} bytes received."
                )
            if self._frame_index == 0:
                raise ValueError("Video encode pipe closed without any frames.")
            if self._video_stream is not None:
                self._mux_video_packets(self._video_stream.encode(None))
            self._drain_audio(None)
        finally:
            self._close_resources()

    def close(self) -> None:
        try:
            self.finish()
        finally:
            self.closed = True

    def __enter__(self) -> "_AvVideoEncodeWriter":
        return self

    def __exit__(self, *exc: Any) -> bool:
        self.close()
        return False


def _encoder_is_usable(
    encoder_name: str,
    width: int,
    height: int,
    pix_fmt: str,
    encoder_options: Dict[str, str],
    fps: Fraction,
    time_base: Fraction,
) -> bool:
    if av is None:
        return False
    buffer = io.BytesIO()
    try:
        with av.open(buffer, mode="w", format="null") as out:
            stream = out.add_stream(encoder_name, rate=fps)
            stream.width = width
            stream.height = height
            stream.pix_fmt = pix_fmt
            stream.time_base = time_base
            stream.options = dict(encoder_options)
            image = np.zeros((height, width, 3), dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(image, format="bgr24")
            frame.pts = 0
            frame.time_base = time_base
            if pix_fmt != "bgr24":
                frame = frame.reformat(format=pix_fmt)
            out.mux(stream.encode(frame))
            out.mux(stream.encode())
        return True
    except Exception:
        return False


@contextmanager
def create_video_encode_pipe(
    output_path: Path,
    width: int,
    height: int,
    fps: float,
    *,
    use_cuda: bool = False,
    crf: int = 18,
    preset: str = "p4",
    audio_source_path: Any = None,
) -> Iterator[BinaryIO]:
    """Context manager for streaming video encode backed by PyAV.

    Yields a binary writer accepting raw BGR24 frames
    (``width * height * 3`` bytes each, in any chunking). On exit the
    encoder is flushed and, when the source has audio, its compressed
    audio packets are copied into the output so no system ffmpeg is
    needed. ``audio_source_path`` may be a path or any source accepted
    by :func:`open_video_source` (bytes / file-like uploads included).
    """
    if av is None:
        raise RuntimeError(
            "PyAV (`av`) is required for streaming video encode; "
            "install PyAV or imageio-ffmpeg (no system ffmpeg is assumed)."
        )
    width = _positive_int(width, "width")
    height = _positive_int(height, "height")
    fps_fraction = _fps_fraction(fps)
    time_base = Fraction(fps_fraction.denominator, fps_fraction.numerator)
    destination = Path(output_path)
    if str(destination.parent) not in {"", "."}:
        destination.parent.mkdir(parents=True, exist_ok=True)

    encoder_name = _select_encoder(use_cuda)
    pix_fmt, encoder_options = _encoder_setup(encoder_name, width, height, crf, preset)
    if encoder_name != "libx264" and not _encoder_is_usable(
        encoder_name, width, height, pix_fmt, encoder_options, fps_fraction, time_base
    ):
        encoder_name = "libx264"
        pix_fmt, encoder_options = _encoder_setup(encoder_name, width, height, crf, preset)

    with ExitStack() as stack:
        audio_path: Path | None = None
        if audio_source_path is not None and _has_audio_stream(audio_source_path):
            staged_path, _name = stack.enter_context(open_video_source(audio_source_path))
            audio_path = Path(staged_path)
        writer = _AvVideoEncodeWriter(
            destination,
            width,
            height,
            fps_fraction,
            encoder_name=encoder_name,
            pix_fmt=pix_fmt,
            encoder_options=encoder_options,
            audio_path=audio_path,
        )
        try:
            yield writer
        finally:
            writer.finish()


def stream_video_with_audio(
    input_path: Any,
    output_path: Path,
    *,
    process_frame: Any,
    sample_every_n_frames: int = 1,
    max_frames: int | None = None,
    max_dimension: int | None = None,
    hwaccel: str | None = None,
    use_cuda_encode: bool = False,
    crf: int = 18,
    preset: str = "p4",
) -> Dict[str, Any]:
    """Full streaming pipeline: decode -> process_frame -> encode with audio passthrough.

    ``input_path`` may be a path or any source accepted by
    :func:`open_video_source` (bytes / file-like uploads included).
    """
    info = _probe_video_stream_info(input_path)
    width, height = info["width"], info["height"]
    fps = info["fps"]
    has_audio = _has_audio_stream(input_path)

    if max_dimension is not None:
        edge = _positive_int(max_dimension, "max_dimension")
        if edge < max(width, height):
            scale = edge / max(width, height)
            out_width = max(1, round(width * scale))
            out_height = max(1, round(height * scale))
        else:
            out_width, out_height = width, height
    else:
        out_width, out_height = width, height

    frames_processed = 0

    with create_video_encode_pipe(
        output_path,
        out_width,
        out_height,
        fps,
        use_cuda=use_cuda_encode,
        crf=crf,
        preset=preset,
        audio_source_path=input_path if has_audio else None,
    ) as stdin_pipe:
        for extracted in stream_video_frames(
            input_path,
            sample_every_n_frames=sample_every_n_frames,
            max_frames=max_frames,
            max_dimension=max_dimension,
            hwaccel=hwaccel,
        ):
            processed = process_frame(
                extracted.image_bgr,
                extracted.frame_index,
                {"fps": fps, "width": width, "height": height},
            )
            if processed.shape[:2] != (out_height, out_width):
                processed = cv2.resize(processed, (out_width, out_height), interpolation=cv2.INTER_AREA)
            stdin_pipe.write(processed.tobytes())
            frames_processed += 1

    return {
        "frames_processed": frames_processed,
        "output_path": str(output_path),
        "width": out_width,
        "height": out_height,
        "fps": fps,
        "audio_copied": has_audio,
    }
