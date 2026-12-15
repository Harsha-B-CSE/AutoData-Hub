"""Stream a full, graded H.264/AAC MP4 into the caller's private staging file."""

from __future__ import annotations

from contextlib import ExitStack
from fractions import Fraction
from heapq import merge
from itertools import chain
from operator import itemgetter
from pathlib import Path
from typing import Any, Dict

import av
import cv2
import numpy as np

from core.schema_inference import ExecutionStatus
from modules.video.color_engine_video import TemporalColorStabilizer
from modules.video.keyframe_extractor import MAX_UPLOAD_BYTES
from modules.video.pipeline_video import VideoTransformResult
from modules.video.scene_detector import compare_histograms_pearson, compute_hsv_histogram


_WIDTH, _HEIGHT = 1920, 1080
_VIDEO_CLOCK = Fraction(1, 720_000)  # Exact ticks for 24/30/60 and their NTSC variants.
_AUDIO_RATE = 48_000
_MAX_SECONDS = 30 * 60
_MAX_FRAMES = 108_000
_MAX_PIXELS = 4096 * 2160
_MAX_OUTPUT_BYTES = 256 * 1024**2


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


def _select_encoder(use_cuda: bool, quality: int = 20, preset: str = "veryfast") -> tuple[str, Dict[str, str]]:
    """Select best available encoder: NVENC H.264 on CUDA, else libx264.
    
    Priority order when CUDA available:
    1. h264_nvenc with preset p2 (high quality) or p4 (balanced)
    2. Fallback to libx264 if NVENC fails
    
    Returns (encoder_name, encoder_options).
    """
    if use_cuda and _cuda_available():
        # NVENC presets: p1=fastest ... p7=slowest/best quality
        # p2 = high quality, p4 = balanced (default)
        nvenc_preset = "p2" if quality <= 18 else "p4"
        return "h264_nvenc", {
            "preset": nvenc_preset,
            "cq": str(quality),
            "rc": "vbr",
            "maxrate": "12M",
            "bufsize": "12M",
        }
    # CPU fallback
    return "libx264", {
        "preset": preset,
        "tune": "zerolatency",
        "crf": str(quality),
        "maxrate": "12M",
        "bufsize": "12M",
    }
_INPUT_OPTIONS = {
    "protocol_whitelist": "file",
    "format_whitelist": "mov,mp4,m4a,3gp,3g2,mj2,avi,matroska,webm,mpeg,mpegts",
    "max_streams": "16", "max_pixels": str(_MAX_PIXELS), "threads": "1", "err_detect": "explode",
}


def _clamp01(value: Any) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not value == value:  # NaN
        return 0.0
    return min(max(value, 0.0), 1.0)


def compute_adaptive_crf(motion_score: float, spatial_complexity: float, base_crf: int = 20) -> int:
    """Content-adaptive CRF: high motion/detail -> low CRF, static -> high CRF, within [16, 26]."""
    motion = _clamp01(motion_score)
    spatial = _clamp01(spatial_complexity)
    combined = min(1.0, (motion + spatial) / 2.0)
    base = min(max(int(base_crf), 16), 26)
    # combined=1 -> 16 (low CRF, high bitrate), combined=0 -> 26 (high CRF).
    crf = base + (1.0 - combined) * (26 - base) - combined * (base - 16)
    crf = int(round(crf))
    return int(min(26, max(16, crf)))


def compute_motion_complexity_tier(motion_score: float, spatial_complexity: float) -> str:
    """Classify the run's motion/spatial complexity as high, medium, or low."""
    combined = min(1.0, (_clamp01(motion_score) + _clamp01(spatial_complexity)) / 2.0)
    if combined >= 0.66:
        return "high"
    if combined <= 0.33:
        return "low"
    return "medium"


def record_adaptive_crf_metadata(metrics: Dict[str, Any]) -> None:
    """Record ``selected_crf`` and ``motion_complexity_tier`` in encoder run metadata."""
    if not isinstance(metrics, dict):
        return
    if "selected_crf" not in metrics:
        motion = metrics.get("motion_score")
        spatial = metrics.get("spatial_complexity")
        if motion is not None and spatial is not None:
            metrics["selected_crf"] = compute_adaptive_crf(
                motion, spatial, base_crf=int(metrics.get("base_crf", 20))
            )
    if "selected_crf" in metrics:
        metrics["selected_crf"] = int(metrics["selected_crf"])
        if "motion_complexity_tier" not in metrics:
            metrics["motion_complexity_tier"] = compute_motion_complexity_tier(
                metrics.get("motion_score", 0.0), metrics.get("spatial_complexity", 0.0)
            )


def _decoded(media, stream):
    video = stream.type == "video"
    layout = (stream.width, stream.height) if video else (stream.rate, stream.channels)
    stream.codec_context.thread_count = 1
    stream.codec_context.options = {"err_detect": "explode", "max_pixels": str(_MAX_PIXELS)}
    for packet in media.demux(stream):
        if packet.is_corrupt or packet.size > (48 if video else 4) * 1024**2:
            raise ValueError(f"Corrupt or oversized {stream.type} packet.")
        for frame in packet.decode():
            if frame.is_corrupt:
                raise ValueError(f"Decoder marked a {stream.type} frame corrupt.")
            if video and (frame.width, frame.height) != layout:
                raise ValueError("Source video dimensions changed during decoding.")
            if not video and ((frame.sample_rate, len(frame.layout.channels)) != layout or
                              not 0 < frame.samples <= frame.sample_rate):
                raise ValueError("Changing source audio layout/rate or oversized audio frame.")
            yield frame


def _progressive(frames):
    graph = None
    for frame in frames:
        if graph is None and frame.interlaced_frame:
            graph = av.filter.Graph()
            graph.threads = 1
            graph.link_nodes(graph.add_buffer(template=frame),
                             graph.add("yadif", "mode=send_frame:parity=auto:deint=interlaced"),
                             graph.add("buffersink"))
            graph.configure()
        if graph is None:
            yield frame
        else:
            graph.push(frame)
            while True:
                try:
                    yield graph.pull()
                except av.error.BlockingIOError:
                    break
    if graph is not None:
        graph.push(None)
        while True:
            try:
                yield graph.pull()
            except av.error.EOFError:
                break


def _timed_frames(media, stream, rate=None):
    """One-frame lookahead: presentation deltas for VFR, native sample spans for audio."""
    video = stream.type == "video"
    frames = _decoded(media, stream)
    if video:
        frames = _progressive(frames)
    previous = None
    count = 0
    start = at = (stream.start_time or 0) * stream.time_base
    span = Fraction(0)
    for frame in frames:
        count += 1
        if count > (_MAX_FRAMES if video else _MAX_SECONDS * 1000):
            raise ValueError(f"{stream.type} exceeds the full-encode frame limit.")
        tb = frame.time_base or stream.time_base
        when = frame.pts * tb if frame.pts is not None else at + span
        if previous is None:
            start = when
        else:
            if when <= at:
                raise ValueError(f"Non-increasing {stream.type} presentation timestamps.")
            yield at, when - at if video else span, previous
        at, previous = when, frame
        span = ((frame.duration * tb if frame.duration else 1 / rate) if video
                else Fraction(frame.samples, frame.sample_rate))
    if previous is None:
        raise ValueError(f"Declared {stream.type} track contained no readable frames.")
    if video and stream.frames and count != stream.frames:
        raise ValueError(f"Incomplete video decode: {count} frames, declared {stream.frames}.")
    if stream.duration is not None:
        declared_start = start if stream.start_time is None else stream.start_time * stream.time_base
        end = declared_start + stream.duration * stream.time_base
        if end - (at + span) > max(stream.time_base, Fraction(1, 1000)):
            raise ValueError(f"Incomplete {stream.type} decode: track ended before its declared duration.")
        # A final compressed audio access unit can contain encoder padding, not program audio.
        if not video and at < end < at + span:
            span = end - at
    yield at, span, previous


def _render(frame, sar, stabilizer, previous_hist, threshold, grading, canvas_width, canvas_height):
    rotation = frame.rotation % 360
    if rotation % 90:
        raise ValueError("Only right-angle display rotations can be exported.")
    ratio = Fraction(frame.width, frame.height) * sar
    if rotation in (90, 270):
        ratio = 1 / ratio
    width = max(2, 2 * round(min(canvas_width, canvas_height * ratio) / 2))
    height = max(2, 2 * round(min(canvas_height, canvas_width / ratio) / 2))
    # Never grade magnified pixels or include the matte in the histogram/white balance.
    raw_width, raw_height = (height, width) if rotation in (90, 270) else (width, height)
    image = frame.to_ndarray(format="bgr24", width=min(raw_width, frame.width),
                             height=min(raw_height, frame.height), threads=1)
    hist = compute_hsv_histogram(image)
    cut = previous_hist is not None and compare_histograms_pearson(previous_hist, hist) < threshold
    image = stabilizer.step(image, is_scene_cut=cut, **grading)
    canvas = np.zeros((canvas_height, canvas_width, 3), dtype=np.uint8)
    x, y = (canvas_width - width) // 2, (canvas_height - height) // 2
    cv2.resize(np.rot90(image, rotation // 90), (width, height), dst=canvas[y:y + height, x:x + width])
    rendered = av.VideoFrame.from_numpy_buffer(canvas, format="bgr24").reformat(
        format="yuv420p", dst_colorspace="ITU709", threads=1,
    )
    return rendered, hist


def _silence(start, end, rate, fmt="fltp", layout="mono"):
    while start < end:
        frame = av.AudioFrame(format=fmt, layout=layout, samples=min(4096, end - start))
        for plane in frame.planes:
            plane.update(bytes([128 if fmt in ("u8", "u8p") else 0]) * plane.buffer_size)
        frame.pts, frame.time_base, frame.sample_rate = start, Fraction(1, rate), rate
        yield frame
        start += frame.samples


def _aligned_audio(frame, at, span, cursor, time_base):
    hz = frame.sample_rate
    target = round(at * hz)
    # A millisecond Matroska clock quantizes otherwise contiguous sample PTS.
    tolerance = max(1, round(time_base * hz))
    if target < cursor - tolerance:
        raise ValueError("Overlapping source audio timestamps.")
    if target > cursor + tolerance:
        yield from _silence(cursor, target, hz, frame.format.name, frame.layout.name)
        cursor = target
    samples = round(span * hz)
    if not samples:
        return
    if samples < frame.samples:
        width = 1 if frame.format.is_planar else len(frame.layout.channels)
        data = np.ascontiguousarray(frame.to_ndarray()[:, :samples * width])
        frame = av.AudioFrame.from_ndarray(data, format=frame.format.name, layout=frame.layout.name)
    frame.pts, frame.time_base, frame.sample_rate = cursor, Fraction(1, hz), hz
    yield frame


def encode_processed_video(
    source_path: Path,
    destination: Path,
    result: VideoTransformResult,
    *,
    crf: int | None = None,
    preset: str | None = None,
    output_scale: float | None = None,
    output_fps: float | None = None,
) -> Dict[str, Any]:
    """Encode all frames of the primary video and preserve its primary audio on a shared clock.

    `destination` must be an absent or empty private staging MP4, never a published file.
    Sampling caps are not encoding caps. Decode errors, inconsistent timing and safety limits
    raise instead of returning a shortened deliverable. CRF, encoder preset, output scale,
    and an optional FPS cap are read from an explicit argument or the pipeline metrics.
    Returns encoder metadata including the effective ``selected_crf`` and
    ``motion_complexity_tier``.
    """
    source_path, destination = Path(source_path), Path(destination)
    if not source_path.is_file() or not 0 < source_path.stat().st_size <= MAX_UPLOAD_BYTES:
        raise ValueError("Missing, empty or oversized source video.")
    if (destination.suffix.lower() != ".mp4" or destination.is_symlink()
            or (destination.exists() and (not destination.is_file() or destination.stat().st_size))):
        raise ValueError("Destination must be a new or empty private staging .mp4.")
    if result.status not in (ExecutionStatus.SUCCESS, ExecutionStatus.PARTIAL) or result.module_result is None:
        raise ValueError("Cannot encode a failed or missing video analysis.")
    metrics = result.module_result.metrics
    if metrics.get("sampling_stop_reason") not in {"end_of_stream", "max_keyframes", "memory_budget"}:
        raise ValueError("Video analysis did not finish with a readable source.")
    try:
        stabilizer = TemporalColorStabilizer(metrics["ema_alpha"], metrics["white_balance_method"], record_history=False)
        threshold = metrics["scene_cut_threshold"]
        grading = {key: metrics[key] for key in ("apply_grading", "lift", "gamma", "gain", "saturation")}
        grading["preset"] = metrics["color_preset"]
    except KeyError as exc:
        raise ValueError(f"Missing pipeline color/scene setting {exc}; rerun video analysis.") from exc
    grading.update({
        "exposure": float(metrics.get("exposure", 0.0)),
        "contrast": float(metrics.get("contrast", 1.0)),
        "temperature": float(metrics.get("temperature", 0.0)),
        "tint": float(metrics.get("tint", 0.0)),
    })
    record_adaptive_crf_metadata(metrics)
    selected_metric = metrics.get("selected_crf")
    if crf is not None:
        quality = int(crf)
        adaptive_applied = False
    elif (
        str(metrics.get("processing_tier", "")).lower() == "tier2"
        and selected_metric is not None
    ):
        # Tier-2 is the restoration/quality path: spend content-adaptive
        # bitrate where motion/detail need it and shrink static shots.
        quality = int(selected_metric)
        adaptive_applied = True
    else:
        # Preserve the historical Tier-1 default: the run's configured CRF.
        quality = int(metrics.get("output_crf", 21))
        adaptive_applied = False
    quality = max(0, min(51, quality))
    selected_crf = int(metrics.get("selected_crf", quality))
    motion_complexity_tier = str(
        metrics.get("motion_complexity_tier")
        or compute_motion_complexity_tier(
            metrics.get("motion_score", 0.0), metrics.get("spatial_complexity", 0.0)
        )
    )
    metrics.setdefault("selected_crf", selected_crf)
    metrics.setdefault("motion_complexity_tier", motion_complexity_tier)
    encoder_preset = str(preset or metrics.get("output_preset") or "veryfast")
    scale = float(output_scale if output_scale is not None else metrics.get("output_scale", 1.0))
    if not np.isfinite(scale) or not (0.05 <= scale <= 1.0):
        raise ValueError("output_scale must be a finite value in [0.05, 1.0].")
    canvas_width = max(2, 2 * round(_WIDTH * scale / 2))
    canvas_height = max(2, 2 * round(_HEIGHT * scale / 2))
    target_fps = output_fps if output_fps is not None else metrics.get("output_fps")
    target_fps = float(target_fps) if target_fps is not None else None
    if target_fps is not None and (not np.isfinite(target_fps) or target_fps <= 0):
        raise ValueError("output_fps must be a positive finite value.")

    with ExitStack() as stack:
        media = stack.enter_context(av.open(str(source_path), options=_INPUT_OPTIONS))
        video = next((s for s in media.streams.video if not s.disposition & av.stream.Disposition.attached_pic), None)
        if video is None or not (0 < video.width <= 4096 and 0 < video.height <= 4096
                                 and video.width * video.height <= _MAX_PIXELS):
            raise ValueError("No primary video with supported source dimensions.")
        rate = Fraction(video.average_rate or video.guessed_rate or 0)
        if not 0 < rate <= 120 or video.frames > _MAX_FRAMES or (media.duration or 0) > _MAX_SECONDS * av.time_base:
            raise ValueError("Source exceeds the full-encode rate, frame or duration limit.")
        fps_cap = target_fps if target_fps is not None and target_fps < float(rate) - 1e-6 else None
        next_video_at = 0.0
        sar = Fraction(video.sample_aspect_ratio or 1)
        if not Fraction(1, 64) <= sar <= 64:
            raise ValueError("Invalid source sample aspect ratio.")
        video_frames = _timed_frames(media, video, rate)
        first = next(video_frames)
        origin = first[0]
        events = chain((first,), video_frames)
        del first
        audio = None
        if media.streams.audio:
            # Independent cursors keep even poorly interleaved files bounded to one lookahead
            # per track, without ever retaining PCM or encoded packets for an entire movie.
            sound = stack.enter_context(av.open(str(source_path), options=_INPUT_OPTIONS))
            audio = sound.streams.best("audio")
            if audio is None or not (4000 <= audio.rate <= 192_000 and 1 <= audio.channels <= 8):
                raise ValueError("Unsupported declared audio track.")
            audio_frames = _timed_frames(sound, audio)
            first_audio = next(audio_frames)
            origin = min(origin, first_audio[0])
            events = merge(events, chain((first_audio,), audio_frames), key=itemgetter(0))
            del first_audio

        # Select encoder: NVENC H.264 on CUDA, else libx264 with adaptive CRF
        cuda_available = _cuda_available()
        encoder_name, encoder_options = _select_encoder(cuda_available, quality=quality, preset=encoder_preset)
        # _select_encoder already applies quality and preset, but keep for backward compatibility

        try:
            with av.open(str(destination), "w", format="mp4", options={
                "movflags": "+faststart", "movie_timescale": str(_VIDEO_CLOCK.denominator),
            }) as output:
                picture = output.add_stream(encoder_name, rate=rate)
                picture.width, picture.height, picture.pix_fmt = canvas_width, canvas_height, "yuv420p"
                picture.time_base = picture.codec_context.time_base = _VIDEO_CLOCK
                picture.codec_context.thread_count = 2
                picture.codec_context.flags |= av.codec.context.Flags.frame_duration
                picture.codec_context.colorspace = picture.codec_context.color_range = 1  # BT.709 matrix, TV range
                picture.codec_context.sample_aspect_ratio = Fraction(1)
                picture.options = encoder_options
                soundtrack = output.add_stream("aac", rate=_AUDIO_RATE)
                soundtrack.layout = "mono" if audio is None or audio.channels == 1 else "stereo"
                soundtrack.bit_rate = 96_000 if soundtrack.layout.name == "mono" else 160_000
                soundtrack.codec_context.thread_count = 1
                encoded_bytes = 0
                packet_counts = {picture.index: 0, soundtrack.index: 0}

                def mux(packets):
                    nonlocal encoded_bytes
                    for packet in packets:
                        encoded_bytes += packet.size
                        if encoded_bytes > _MAX_OUTPUT_BYTES:
                            raise ValueError("Encoded MP4 exceeds the output size limit.")
                        output.mux(packet)
                        packet_counts[packet.stream.index] += 1

                hist = None
                audio_cursor = 0
                video_count = 0
                latest = Fraction(0)
                for at, span, frame in events:
                    at -= origin
                    end = at + span
                    if at < 0 or span <= 0 or end > _MAX_SECONDS:
                        raise ValueError("Invalid timestamp or full-encode duration limit exceeded.")
                    latest = max(end, latest)
                    if isinstance(frame, av.VideoFrame):
                        at_seconds = float(at)
                        if fps_cap is not None:
                            if at_seconds + 1e-9 < next_video_at:
                                continue
                            next_video_at = at_seconds + 1.0 / fps_cap
                        video_count += 1
                        graded, hist = _render(
                            frame, sar, stabilizer, hist, threshold, grading,
                            canvas_width, canvas_height,
                        )
                        graded.pts, graded.time_base = round(at / _VIDEO_CLOCK), _VIDEO_CLOCK
                        graded.duration = round(end / _VIDEO_CLOCK) - graded.pts
                        if graded.duration <= 0:
                            raise ValueError("Video timestamps are closer than the output clock resolution.")
                        mux(picture.encode(graded))
                        blocks = _silence(audio_cursor, round(end * _AUDIO_RATE), _AUDIO_RATE) if audio is None else ()
                    else:
                        blocks = _aligned_audio(frame, at, span, audio_cursor, audio.time_base)
                    for block in blocks:
                        audio_cursor = block.pts + block.samples
                        mux(soundtrack.encode(block))
                if video_count < metrics["frames_scanned"]:
                    raise ValueError("Incomplete video decode: fewer frames than already scanned by analysis.")
                # Some containers (notably Matroska) declare only a container duration.
                if (media.duration and not media.start_time and len(media.streams) == 1 + (audio is not None)
                        and Fraction(media.duration, av.time_base) - (origin + latest) > Fraction(1, 100)):
                    raise ValueError("Incomplete decode: source ended before its declared container duration.")
                mux(picture.encode())
                mux(soundtrack.encode())
                if packet_counts[picture.index] != video_count or not packet_counts[soundtrack.index]:
                    raise ValueError("Encoder did not emit every video frame and a nonempty audio track.")
            if not 0 < destination.stat().st_size <= _MAX_OUTPUT_BYTES:
                raise ValueError("Empty MP4 or output size limit exceeded after finalization.")
        except BaseException:
            destination.unlink(missing_ok=True)
            raise

    return {
        "selected_crf": int(selected_crf),
        "motion_complexity_tier": motion_complexity_tier,
        "adaptive_crf_applied": bool(adaptive_applied),
        "output_crf": int(quality),
        "encoder_used": encoder_name,
        "cuda_used": cuda_available,
    }
