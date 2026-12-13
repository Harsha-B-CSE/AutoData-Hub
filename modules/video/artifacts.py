"""Publish the latest video and its sampled-frame archive to local storage."""

from __future__ import annotations

from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile
from threading import Lock
from typing import BinaryIO
import zipfile

import cv2
import numpy as np

from core.schema_inference import ExecutionStatus
from modules.video.pipeline_video import VideoTransformResult


_DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "storage"
_VIDEO = "video_processed_1080p.mp4"
_ARCHIVE = "video_frames_archive.zip"
_ARCHIVE_TOO_LARGE = "Frame archive exceeds the remaining working memory budget."
# Serialize encoders, but let discovery see the previous pair throughout staging.
_PUBLISH_LOCK = Lock()
_OUTPUT_LOCK = Lock()

_KEYFRAME_THUMBNAIL_DIR = Path("intermediate") / "video_keyframes"
_THUMBNAIL_MAX_EDGE = 640
_THUMBNAIL_JPEG_QUALITY = 85


def _safe_run_id(run_id: str) -> str:
    cleaned = "".join(
        character if character.isalnum() or character in "-_" else "_"
        for character in str(run_id)
    ).strip("_")[:64]
    return cleaned or hashlib.sha256(str(run_id).encode("utf-8")).hexdigest()[:16]


def keyframe_thumbnail_directory(run_id: str) -> Path:
    """Absolute directory for one run's scrubber thumbnails (not created)."""
    return storage_root() / _KEYFRAME_THUMBNAIL_DIR / _safe_run_id(run_id)


def _thumbnail_frame(frame: np.ndarray, max_edge: int) -> np.ndarray:
    height, width = frame.shape[:2]
    longest = max(height, width)
    if longest <= max_edge:
        return frame
    scale = float(max_edge) / float(longest)
    target = (
        max(1, min(max_edge, int(round(width * scale)))),
        max(1, min(max_edge, int(round(height * scale)))),
    )
    return cv2.resize(frame, target, interpolation=cv2.INTER_AREA)


def write_keyframe_thumbnails(
    result: VideoTransformResult,
    run_id: str,
    *,
    quality: int = _THUMBNAIL_JPEG_QUALITY,
    max_edge: int = _THUMBNAIL_MAX_EDGE,
) -> dict:
    """Write lightweight JPEG scrubber thumbnails and return their manifest.

    Full-resolution ``result.transformed_frames`` remain untouched for the
    encoder/archive and public API compatibility.
    """
    frames = list(getattr(result, "transformed_frames", ()) or ())
    directory = keyframe_thumbnail_directory(run_id)
    directory.mkdir(parents=True, exist_ok=True)
    files: list[str] = []
    for index, frame in enumerate(frames):
        thumbnail = _thumbnail_frame(np.asarray(frame), int(max_edge))
        name = f"frame_{index:04d}.jpg"
        wrote = cv2.imwrite(
            str(directory / name),
            thumbnail,
            [cv2.IMWRITE_JPEG_QUALITY, int(quality)],
        )
        if not wrote:
            raise ValueError(f"Could not encode keyframe thumbnail {index}.")
        files.append(name)
        del thumbnail
    return {
        "run_id": _safe_run_id(run_id),
        "directory": str(directory),
        "count": len(files),
        "files": files,
        "max_edge": int(max_edge),
        "quality": int(quality),
    }


def load_keyframe_thumbnail(
    run_id_or_manifest: str | dict,
    index: int,
) -> np.ndarray | None:
    """Load exactly one scrubber thumbnail by index, or None when absent."""
    if isinstance(run_id_or_manifest, dict):
        directory = Path(run_id_or_manifest["directory"])
    else:
        directory = keyframe_thumbnail_directory(str(run_id_or_manifest))
    path = directory / f"frame_{int(index):04d}.jpg"
    if not path.is_file():
        return None
    return cv2.imread(str(path))


def _redirected(info: os.stat_result) -> bool:
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def _directory_info(path: Path, *, create: bool = False) -> os.stat_result:
    try:
        info = path.lstat()
    except FileNotFoundError:
        if not create:
            raise
        path.mkdir(parents=True, exist_ok=True)
        info = path.lstat()
    if _redirected(info) or not stat.S_ISDIR(info.st_mode):
        raise ValueError(f"Expected an ordinary storage directory: {path}")
    return info


def _file_info(path: Path, *, nonempty: bool = False) -> os.stat_result:
    info = path.lstat()
    if _redirected(info) or not stat.S_ISREG(info.st_mode):
        raise ValueError(f"Expected an ordinary file: {path}")
    if nonempty and info.st_size == 0:
        raise ValueError(f"Cannot use an empty video artifact or source: {path.name}")
    return info


def _existing_file(path: Path) -> os.stat_result | None:
    try:
        return _file_info(path)
    except FileNotFoundError:
        return None


def storage_root() -> Path:
    """Return the configured absolute storage root without creating directories."""
    root = Path(os.path.abspath(os.environ.get("STORAGE_BASE_DIR") or _DEFAULT_ROOT))
    for directory in (*reversed(root.parents), root):
        try:
            _directory_info(directory)
        except FileNotFoundError:
            break
    return root.resolve()


def file_signature(info: os.stat_result) -> tuple[int, int, int, int]:
    """Identity to compare when opening a particular publication for download."""
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def media_snapshots() -> dict[Path, tuple[int, int, int, int]]:
    """Snapshot eligible top-level media and their identities between pair swaps."""
    with _OUTPUT_LOCK:
        try:
            out = storage_root() / "out"
            _directory_info(out)
            files = {}
            for path in sorted(out.iterdir(), key=lambda p: (p.name.casefold(), p.name)):
                if path.name.startswith(".") or path.suffix.casefold() not in {".mp4", ".zip"}:
                    continue
                try:
                    info = _file_info(path)
                except (OSError, ValueError):
                    continue
                hidden = getattr(info, "st_file_attributes", 0) & (
                    stat.FILE_ATTRIBUTE_HIDDEN | stat.FILE_ATTRIBUTE_TEMPORARY
                )
                if info.st_size > 0 and not hidden:
                    files[path] = file_signature(info)
        except (OSError, ValueError):
            return {}
        return files


def list_media_artifacts() -> list[Path]:
    """List visible, nonempty MP4/ZIP files immediately inside the output root."""
    return list(media_snapshots())


def manifest_bytes(result: VideoTransformResult, source_name: str) -> bytes:
    """Serialize the same run manifest for the JSON download and frame archive."""
    manifest = {
        "source_name": source_name,
        "status": result.status.value,
        "metrics": result.module_result.metrics,
        "audit_log": result.audit_log,
        "actions": [action.to_dict() for action in result.applied_actions],
    }
    return json.dumps(manifest, indent=2, default=str).encode("utf-8")


def write_frame_archive(
    result: VideoTransformResult, manifest_bytes: bytes, file_or_path: str | os.PathLike[str] | BinaryIO,
) -> None:
    """Write one processed PNG at a time. A supplied seekable file stays open at EOF."""
    metrics = result.module_result.metrics
    available = (metrics["memory_budget_bytes"] - metrics["source_buffer_bytes"]
                 - metrics["retained_original_bytes"] - metrics["retained_output_bytes"])
    if len(manifest_bytes) > available:
        raise ValueError(_ARCHIVE_TOO_LARGE)
    if isinstance(file_or_path, (str, os.PathLike)):
        path = Path(file_or_path)
        _existing_file(path)
        destination = path.open("wb")
    else:
        destination = nullcontext(file_or_path)

    with destination as buf:
        buf.seek(0)
        buf.truncate()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as archive:
            archive.writestr("video_telemetry_manifest.json", manifest_bytes)
            keyframes = result.module_result.artifacts["keyframes"]
            for item, frame in zip(keyframes, result.transformed_frames, strict=True):
                ok, encoded = cv2.imencode(".png", frame)
                if not ok:
                    raise ValueError(f"Could not encode source frame {item.frame_index}.")
                if buf.tell() + encoded.nbytes > available:
                    raise ValueError(_ARCHIVE_TOO_LARGE)
                archive.writestr(f"frames/frame_{item.frame_index:04d}.png", memoryview(encoded).cast("B"))
                del encoded
        if buf.tell() > available:  # Includes ZIP headers and the central directory.
            raise ValueError(_ARCHIVE_TOO_LARGE)


def publish_video_artifacts(
    source_path: Path, result: VideoTransformResult, source_name: str,
) -> tuple[Path, Path]:
    """Stage both outputs, then replace each atomically with in-process rollback.

    The fixed paths denote the latest publication, not an OS-wide pair transaction.
    """
    module = result.module_result
    if module is None or module.status != result.status or result.status == ExecutionStatus.FAILED:
        raise ValueError("Cannot publish a failed video analysis.")
    reason = module.metrics.get("sampling_stop_reason")
    complete = module.metrics.get("sampling_complete")
    if not ((reason == "end_of_stream" and complete is True and result.status == ExecutionStatus.SUCCESS)
            or (reason in {"max_keyframes", "memory_budget"} and complete is False
                and result.status == ExecutionStatus.PARTIAL)):
        raise ValueError(f"Cannot publish incomplete video decoding (sampling stop: {reason}).")
    count = len(result.transformed_frames)
    if (not count or count != len(module.artifacts.get("keyframes", ()))
            or module.metrics.get("keyframe_count", count) != count):
        raise ValueError("Cannot publish a missing or incomplete set of processed video frames.")
    source_path = Path(source_path)
    _file_info(source_path, nonempty=True)

    from modules.video.video_encoder import encode_processed_video

    with _PUBLISH_LOCK:
        root = storage_root()
        out, scratch = root / "out", root / "scratch"
        if _directory_info(out, create=True).st_dev != _directory_info(scratch, create=True).st_dev:
            raise ValueError("Video output and scratch must be on the same filesystem.")
        video, archive = out / _VIDEO, out / _ARCHIVE
        _existing_file(video)
        _existing_file(archive)
        with tempfile.TemporaryDirectory(dir=scratch, prefix=".video-") as directory:
            stage = Path(directory)
            new_video, new_archive = stage / _VIDEO, stage / _ARCHIVE
            encode_processed_video(source_path, new_video, result)
            write_frame_archive(result, manifest_bytes(result, source_name), new_archive)
            signatures = {p.name: file_signature(_file_info(p, nonempty=True)) for p in (new_video, new_archive)}

            with _OUTPUT_LOCK:
                _directory_info(root)
                _directory_info(out)
                existing_video = _existing_file(video)
                _existing_file(archive)
                # Only the first replacement needs undoing if the second fails.
                # Keep the rollback inode outside the auto-cleaned stage: even a
                # second filesystem fault during rollback must not destroy it.
                previous = stage.with_name(stage.name + ".previous.mp4")
                moved_previous = False
                if existing_video is not None:
                    try:
                        os.link(video, previous)
                    except (OSError, NotImplementedError):
                        if _existing_file(previous) is not None:
                            raise
                        os.replace(video, previous)  # Filesystem without hard links.
                        moved_previous = True
                installed_video = False
                discard_previous = existing_video is not None
                try:
                    os.replace(new_video, video)
                    installed_video = True
                    os.replace(new_archive, archive)
                except BaseException:
                    if moved_previous or installed_video:
                        if existing_video is not None:
                            discard_previous = False
                            try:
                                os.replace(previous, video)
                            except OSError:
                                try:
                                    if installed_video:
                                        video.rename(new_video)
                                    previous.rename(video)
                                except OSError as exc:
                                    raise OSError(f"Video rollback failed; prior MP4 retained at {previous}") from exc
                        else:
                            video.unlink()
                    raise
                finally:
                    if discard_previous:
                        previous.unlink()
                result.metadata["video_artifact_signatures"] = signatures
        return video, archive
