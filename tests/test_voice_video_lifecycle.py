"""Voice/video rerun isolation, resource cleanup, and disk-backed thumbnails."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import core.modality_lifecycle as lifecycle
import modules.video.pipeline_video as pipeline_video
from core.schema_inference import ExecutionStatus, ModuleResult
from modules.video.artifacts import (
    load_keyframe_thumbnail,
    write_keyframe_thumbnails,
)
from modules.video.pipeline_video import VideoTransformResult
from modules.voice import enhancer_sota


def test_switching_from_voice_releases_cached_model_and_cuda(monkeypatch):
    enhancer_sota._MODEL_CACHE["engine"] = object()
    releases: list[bool] = []
    monkeypatch.setattr(
        lifecycle,
        "release_cuda_workspace",
        lambda: releases.append(True),
    )
    state = {
        "active_modality": "voice",
        "voice_raw_audio": np.zeros(8, dtype=np.float32),
        "voice_export_path": "storage/out/enhanced.wav",
    }

    result = lifecycle.switch_active_modality("video", state)

    assert enhancer_sota._MODEL_CACHE == {}
    assert result["released_voice_model"] is True
    assert result["previous_modality"] == "voice"
    assert state["active_modality"] == "video"
    assert "voice_raw_audio" not in state
    assert state["voice_export_path"].endswith(".wav")
    assert releases == [True]


def test_disk_backed_keyframe_thumbnails_are_lightweight(tmp_path, monkeypatch):
    monkeypatch.setenv("STORAGE_BASE_DIR", str(tmp_path / "storage"))
    frames = [
        np.full((720, 1280, 3), (index * 20, 40, 80), dtype=np.uint8)
        for index in range(3)
    ]
    keyframes = [
        SimpleNamespace(frame_index=index, timestamp=float(index), image_bgr=frame)
        for index, frame in enumerate(frames)
    ]
    result = VideoTransformResult(
        status=ExecutionStatus.SUCCESS,
        transformed_frames=frames,
        module_result=ModuleResult.success(
            "video_processing",
            "test",
            metrics={"keyframe_count": 3},
            artifacts={"keyframes": keyframes},
        ),
    )

    manifest = write_keyframe_thumbnails(result, "run-001")

    directory = Path(manifest["directory"])
    assert directory == (
        tmp_path / "storage" / "intermediate" / "video_keyframes" / "run-001"
    )
    jpegs = sorted(directory.glob("frame_*.jpg"))
    assert len(jpegs) == 3
    assert all(path.stat().st_size < frame.nbytes // 20 for path, frame in zip(jpegs, frames))

    thumbnail = load_keyframe_thumbnail(manifest, 1)
    assert thumbnail is not None
    assert max(thumbnail.shape[:2]) <= 640
    assert load_keyframe_thumbnail(manifest, 99) is None
    # Public API/backward compatibility: full-resolution frames still exist.
    assert len(result.transformed_frames) == 3


def _write_clip(path: Path) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 12, (64, 48))
    assert writer.isOpened()
    try:
        for index in range(6):
            frame = np.full((48, 64, 3), (40, 90, 160), np.uint8)
            cv2.rectangle(frame, (4 + index * 4, 8), (20 + index * 4, 24), (230, 230, 230), -1)
            writer.write(frame)
    finally:
        writer.release()
    return path


def test_video_pipeline_releases_cuda_before_budget(tmp_path, monkeypatch):
    events: list[str] = []
    real_budget = pipeline_video.get_video_memory_budget_bytes

    def budget():
        events.append("budget")
        return real_budget()

    monkeypatch.setattr(
        pipeline_video,
        "release_cuda_workspace",
        lambda: events.append("release"),
    )
    monkeypatch.setattr(pipeline_video, "get_video_memory_budget_bytes", budget)

    clip = _write_clip(tmp_path / "lifecycle.avi")
    result = pipeline_video.process_video_pipeline(
        clip,
        sample_every_n_frames=1,
        max_keyframes=2,
        processing_tier="tier1",
    )

    assert events[:2] == ["release", "budget"]
    assert result.status in {ExecutionStatus.SUCCESS, ExecutionStatus.PARTIAL}
    assert result.error_message is None
