"""Phase 4 video temporal restoration, adaptive CRF, and lineage tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from modules.video.pipeline_video import (
    build_video_lineage_manifest,
    process_video_pipeline,
)
from modules.video.temporal_blur import MotionCompensatedTemporalFilter
from modules.video.video_encoder import (
    compute_adaptive_crf,
    compute_motion_complexity_tier,
)


def _textured_translation(
    *, height: int = 320, width: int = 480, count: int = 8, step: int = 2,
    noise_sigma: float = 3.5, seed: int = 7,
):
    """A textured scene translating by ``step`` pixels plus per-frame flicker."""
    rng = np.random.RandomState(seed)
    canvas = rng.randint(
        0, 256, (height + step * count + 16, width + step * count + 16, 3),
        dtype=np.uint8,
    )
    canvas = cv2.GaussianBlur(canvas, (5, 5), 1.2)
    clean, noisy = [], []
    for i in range(count):
        y, x = 8, 8 + i * step
        frame = canvas[y:y + height, x:x + width].copy()
        clean.append(frame)
        noisy.append(
            np.clip(
                frame.astype(np.float32) + rng.normal(0, noise_sigma, frame.shape),
                0, 255,
            ).astype(np.uint8)
        )
    return clean, noisy


def _mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.square(a.astype(np.float32) - b.astype(np.float32))))


def _aligned_temporal_energy(frames, step: int) -> float:
    """Frame-to-frame flicker energy after compensating the known translation."""
    energies = []
    for index in range(1, len(frames)):
        # Content at x in the newer frame lives at x + step in the older crop.
        current = frames[index][:, :-step].astype(np.float32)
        previous = frames[index - 1][:, step:].astype(np.float32)
        energies.append(float(np.mean(np.square(current - previous))))
    return float(np.mean(energies)) if energies else 0.0


def _random_frame(seed: int, shape=(320, 480, 3)) -> np.ndarray:
    rng = np.random.RandomState(seed)
    frame = rng.randint(0, 256, shape, dtype=np.uint8)
    return cv2.GaussianBlur(frame, (5, 5), 1.2)


def test_motion_compensated_filter_reduces_flicker_and_resets_on_cut():
    clean, noisy = _textured_translation()
    temporal = MotionCompensatedTemporalFilter(
        blend_alpha=0.7, max_flow_dim=320, scene_cut_residual_threshold=40.0
    )

    restored = []
    previous = None
    for frame in noisy:
        output = frame.copy() if previous is None else temporal.step(previous, frame)
        restored.append(output)
        previous = output

    assert temporal.steps == len(noisy) - 1
    assert temporal.blend_steps >= len(noisy) - 2

    # Motion-compensated blending must reduce flicker without ghosting the pan.
    input_error = float(np.mean([_mse(n, c) for n, c in zip(noisy, clean)]))
    output_error = float(np.mean([_mse(r, c) for r, c in zip(restored, clean)]))
    assert output_error < input_error * 0.9
    assert _aligned_temporal_energy(restored, 2) < _aligned_temporal_energy(noisy, 2) * 0.9

    # A hard cut must reset the temporal weight to exactly zero (no ghosting).
    cut = _random_frame(seed=99)
    cut_output = temporal.step(previous, cut)
    np.testing.assert_array_equal(cut_output, cut)
    assert temporal.scene_cut_steps >= 1

    # The next frame after the cut also starts a fresh rolling window.
    next_frame = noisy[-1]
    np.testing.assert_array_equal(temporal.step(cut, next_frame), next_frame)


@pytest.mark.parametrize("base_crf", [16, 18, 20, 22, 26])
def test_compute_adaptive_crf_bounds_and_direction(base_crf):
    high = compute_adaptive_crf(0.95, 0.95, base_crf=base_crf)
    low = compute_adaptive_crf(0.02, 0.02, base_crf=base_crf)

    assert high < low
    assert high >= 16 and low <= 26
    assert compute_motion_complexity_tier(0.95, 0.95) == "high"
    assert compute_motion_complexity_tier(0.02, 0.02) == "low"
    assert compute_motion_complexity_tier(0.5, 0.5) == "medium"

    for motion in (0.0, 0.25, 0.5, 0.75, 1.0):
        for spatial in (0.0, 0.25, 0.5, 0.75, 1.0):
            selected = compute_adaptive_crf(motion, spatial, base_crf=base_crf)
            assert 16 <= selected <= 26
            assert isinstance(selected, int)


def _write_static_clip(path: Path, frames: int = 4) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 12, (64, 48))
    assert writer.isOpened()
    try:
        frame = np.full((48, 64, 3), (45, 90, 160), np.uint8)
        cv2.rectangle(frame, (10, 12), (40, 30), (225, 225, 225), -1)
        for _ in range(frames):
            writer.write(frame)
    finally:
        writer.release()
    return path


def _video_result(tmp_path: Path):
    clip = _write_static_clip(tmp_path / "lineage.avi")
    result = process_video_pipeline(
        clip,
        sample_every_n_frames=1,
        processing_tier="tier1",
        temporal_stabilize=True,
    )
    return clip, result


def test_video_lineage_manifest_records_phase4_metrics(tmp_path):
    clip, result = _video_result(tmp_path)
    metrics = result.module_result.metrics

    assert metrics["input_sha256"] == hashlib.sha256(clip.read_bytes()).hexdigest()
    assert 16 <= metrics["selected_crf"] <= 26
    assert metrics["temporal_stabilize"] is True
    assert metrics["temporal_consistency_gain"] > 0.0

    manifest = build_video_lineage_manifest(result, "lineage.avi")
    payload = json.loads(manifest.to_json())

    assert payload["modality"] == "video"
    assert payload["input_sha256"] == metrics["input_sha256"]
    assert len(payload["input_sha256"]) == 64
    assert payload["parameters"]["processing_tier"] == "tier1"
    assert payload["parameters"]["selected_crf"] == metrics["selected_crf"]
    assert payload["parameters"]["motion_complexity_tier"] == metrics["motion_complexity_tier"]
    assert payload["parameters"]["temporal_stabilize"] is True
    assert payload["parameters"]["color_preset"] == "Custom"
    assert payload["parameters"]["ema_alpha"] == pytest.approx(metrics["ema_alpha"])
    assert payload["quality_delta"]["temporal_consistency_gain"] == pytest.approx(
        metrics["temporal_consistency_gain"]
    )
    assert "process_video_pipeline" in payload["reproducible_snippet"]

    from core.lineage import PipelineManifest

    assert PipelineManifest.from_dict(payload).to_dict() == payload


def test_video_lineage_ui_helper_and_download(tmp_path, monkeypatch):
    from ui.tabs_video import tab_video_export

    _clip, result = _video_result(tmp_path)
    manifest = tab_video_export._video_lineage_manifest(result, "lineage.avi")
    assert manifest.modality == "video"
    assert manifest.parameters["selected_crf"] == result.module_result.metrics["selected_crf"]

    captured = {}

    def fake_download_button(label, data=None, **kwargs):
        captured["label"] = label
        captured["data"] = data
        captured["kwargs"] = kwargs

    monkeypatch.setattr(tab_video_export.st, "download_button", fake_download_button)
    monkeypatch.setattr(tab_video_export.st, "caption", lambda *args, **kwargs: None)
    tab_video_export._render_video_lineage_download(result, "lineage.avi")

    assert captured["label"] == "Download Video Lineage (.json)"
    payload = json.loads(captured["data"].decode("utf-8"))
    assert payload["modality"] == "video"
    assert payload["input_sha256"] == result.module_result.metrics["input_sha256"]


def test_encoder_reports_and_applies_tier2_adaptive_crf(tmp_path):
    from modules.video.video_encoder import encode_processed_video

    clip, result = _video_result(tmp_path)
    metrics = result.module_result.metrics
    metrics["processing_tier"] = "tier2"
    destination = tmp_path / "tier2.mp4"

    metadata = encode_processed_video(clip, destination, result)

    assert destination.is_file() and destination.stat().st_size > 0
    assert metadata["selected_crf"] == metrics["selected_crf"]
    assert metadata["output_crf"] == metrics["selected_crf"]
    assert metadata["adaptive_crf_applied"] is True
    assert metadata["motion_complexity_tier"] == metrics["motion_complexity_tier"]
