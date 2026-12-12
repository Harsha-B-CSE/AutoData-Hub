"""Custom Adjustments expander, single-frame preview, and pipeline plumbing."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from core.schema_inference import ExecutionStatus
from modules.video import process_video_pipeline
from ui.tabs_video.custom_adjustments import (
    PREVIEW_FRAME_KEY,
    apply_custom_adjustments,
    fetch_preview_frame,
)


def _write_clip(path: Path) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 12, (64, 48))
    assert writer.isOpened()
    try:
        for i in range(4):
            frame = np.full((48, 64, 3), (40, 90, 160), np.uint8)
            cv2.rectangle(frame, (4 + i * 4, 8), (20 + i * 4, 24), (230, 230, 230), -1)
            writer.write(frame)
    finally:
        writer.release()
    return path


def test_apply_custom_adjustments_brightens_and_saturates():
    frame = np.full((16, 16, 3), (80, 80, 80), np.uint8)
    adjusted = apply_custom_adjustments(
        frame,
        {"exposure": 1.0, "contrast": 1.0, "saturation": 1.0, "gamma": 1.0,
         "temperature": 0.0, "tint": 0.0, "ema_alpha": 0.15},
    )
    assert adjusted.shape == frame.shape
    assert float(adjusted.mean()) > float(frame.mean()) * 1.5

    gray = apply_custom_adjustments(
        frame,
        {"exposure": 0.0, "contrast": 1.0, "saturation": 0.0, "gamma": 1.0,
         "temperature": 0.0, "tint": 0.0, "ema_alpha": 0.15},
    )
    assert np.allclose(gray[:, :, 0], gray[:, :, 2])


def test_fetch_preview_frame_decodes_one_small_frame(tmp_path):
    clip = _write_clip(tmp_path / "preview.avi")
    frame = fetch_preview_frame(clip, max_dimension=32)
    assert frame.shape[0] <= 32 and frame.shape[1] <= 32
    assert frame.dtype == np.uint8


def test_pipeline_records_custom_adjustments_in_metrics(tmp_path):
    clip = _write_clip(tmp_path / "custom.avi")
    result = process_video_pipeline(
        clip,
        sample_every_n_frames=1,
        exposure=0.5,
        contrast=1.2,
        saturation=1.5,
        temperature=0.4,
        tint=-0.2,
        gamma=1.3,
        ema_alpha=0.3,
        scene_cut_threshold=0.8,
        crf=22,
        output_scale=0.5,
        output_fps=12.0,
    )
    assert result.status == ExecutionStatus.SUCCESS, result.error_message
    m = result.module_result.metrics
    assert m["exposure"] == pytest.approx(0.5)
    assert m["contrast"] == pytest.approx(1.2)
    assert m["saturation"] == pytest.approx(1.5)
    assert m["temperature"] == pytest.approx(0.4)
    assert m["tint"] == pytest.approx(-0.2)
    assert m["gamma"] == pytest.approx(1.3)
    assert m["ema_alpha"] == pytest.approx(0.3)
    assert m["scene_cut_threshold"] == pytest.approx(0.8)
    assert m["output_crf"] == 22
    assert m["output_scale"] == pytest.approx(0.5)
    assert m["output_fps"] == pytest.approx(12.0)


def test_custom_adjustments_expander_reset_and_preview(tmp_path, monkeypatch):
    from ui.tabs_video import main_layout

    clip = _write_clip(tmp_path / "ui_custom.avi")
    captured: dict = {}
    real_pipeline = main_layout.process_video_pipeline

    def capturing(source, **kwargs):
        captured.update(kwargs)
        return real_pipeline(source, **kwargs)

    monkeypatch.setattr(main_layout, "process_video_pipeline", capturing)
    monkeypatch.setattr(main_layout, "publish_video_artifacts", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("skip publish")))

    app = AppTest.from_string(
        "import streamlit as st\nfrom ui.tabs_video.main_layout import render_video_app\n"
        "render_video_app(st.session_state.clip)"
    )
    app.session_state["clip"] = str(clip)
    app.run(timeout=60)
    assert not app.exception, [e.value for e in app.exception]
    assert any(exp.label == "Custom Adjustments" for exp in app.expander)

    app.slider(key="video_custom_exposure").set_value(0.5).run(timeout=60)
    app.slider(key="video_custom_contrast").set_value(1.25).run(timeout=60)
    app.slider(key="video_custom_gamma").set_value(1.5).run(timeout=60)
    app.slider(key="video_ema_alpha").set_value(0.05).run(timeout=60)
    app.slider(key="video_custom_crf").set_value(24).run(timeout=60)
    app.slider(key="video_custom_output_scale").set_value(0.5).run(timeout=60)
    app.slider(key="video_custom_output_fps").set_value(24).run(timeout=60)
    assert not app.exception

    app.button(key="video_custom_preview").click().run(timeout=60)
    assert not app.exception, [e.value for e in app.exception]
    preview = app.session_state[PREVIEW_FRAME_KEY]
    assert preview is not None and max(preview.shape[:2]) <= 480

    app.button(key="video_custom_reset").click().run(timeout=60)
    assert not app.exception
    assert app.session_state["video_custom_exposure"] == 0.0
    assert app.session_state["video_custom_contrast"] == 1.0
    assert app.session_state["video_custom_gamma"] == 1.0
    assert app.session_state["video_ema_alpha"] == pytest.approx(0.15)
    assert app.session_state["video_custom_crf"] == 18
    assert app.session_state["video_custom_output_fps"] == 0
    assert PREVIEW_FRAME_KEY not in app.session_state

    app.slider(key="video_custom_exposure").set_value(-0.5).run(timeout=60)
    app.button(key="video_run_pipeline").click().run(timeout=60)
    assert captured["exposure"] == pytest.approx(-0.5)
    assert captured["contrast"] == pytest.approx(1.0)
    assert captured["gamma"] == pytest.approx(1.0)
    assert captured["ema_alpha"] == pytest.approx(0.15)
    assert captured["scene_cut_threshold"] == pytest.approx(0.65)
    assert captured["crf"] == 18
    assert captured["output_scale"] == pytest.approx(1.0)
    assert captured["output_fps"] is None
