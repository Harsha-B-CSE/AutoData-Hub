"""Regression tests for ModelRegistry, weight fallback hardening, and ImagePipelineBuffer."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from core.model_registry import ExecutionTier, ModelMeta, ModelRegistry
from modules.image.neural_restoration import run_neural_restoration
from modules.image.pipeline_image import GradeSettings, ImagePipelineBuffer
from modules.voice.bandwidth_extension import apply_voicefixer_sota
from modules.voice.denoiser_sota import apply_deepfilternet3_sota


def test_model_registry_resolves_classical_fallback_when_weights_missing(tmp_path: Path, monkeypatch):
    monkeypatch.setitem(
        ModelRegistry.REGISTRY,
        "test_missing_model",
        ModelMeta(
            name="test_missing_model",
            modality="vision",
            local_path=tmp_path / "does_not_exist.onnx",
            user_cache_dir=tmp_path / "empty_cache",
            pkg_name="onnxruntime",
            description="Missing weight test",
        ),
    )
    assert ModelRegistry.resolve_tier("test_missing_model") is ExecutionTier.CLASSICAL_FALLBACK
    assert ModelRegistry.resolve_tier("unknown_model_key") is ExecutionTier.CLASSICAL_FALLBACK


def test_model_registry_resolves_sota_neural_when_weights_exist(tmp_path: Path, monkeypatch):
    weight_file = tmp_path / "present.onnx"
    weight_file.write_bytes(b"onnx-stub")
    monkeypatch.setitem(
        ModelRegistry.REGISTRY,
        "test_present_model",
        ModelMeta(
            name="test_present_model",
            modality="voice",
            local_path=weight_file,
            user_cache_dir=tmp_path / "empty_cache",
            pkg_name="onnxruntime",
            description="Present weight test",
        ),
    )
    assert ModelRegistry.resolve_tier("test_present_model") is ExecutionTier.SOTA_NEURAL

    cache_dir = tmp_path / "user_cache"
    cache_dir.mkdir()
    (cache_dir / "cached.onnx").write_bytes(b"cached-stub")
    monkeypatch.setitem(
        ModelRegistry.REGISTRY,
        "test_cached_model",
        ModelMeta(
            name="test_cached_model",
            modality="voice",
            local_path=tmp_path / "missing_local.onnx",
            user_cache_dir=cache_dir,
            pkg_name="df",
            description="User cache weight test",
        ),
    )
    assert ModelRegistry.resolve_tier("test_cached_model") is ExecutionTier.SOTA_NEURAL


def test_image_pipeline_buffer_non_mutating_state_sync():
    raw = np.full((32, 32, 3), 60, dtype=np.uint8)
    restored = np.full((32, 32, 3), 120, dtype=np.uint8)

    buf_v0 = ImagePipelineBuffer(raw_bgr=raw)
    assert np.array_equal(buf_v0.get_base_for_color_grading(), raw)
    assert np.array_equal(buf_v0.get_final_output(), raw)

    # Tier-1/Tier-2 restoration creates v1 without mutating v0
    buf_v1 = buf_v0.with_restoration(restored, {"runtime": "opencv"})
    assert np.array_equal(buf_v1.raw_bgr, raw)
    assert np.array_equal(buf_v1.get_base_for_color_grading(), restored)

    # Color grading applies ON TOP of restored_bgr (v1 -> v2), never raw_bgr
    settings = GradeSettings(wb_method="None", preset="Custom", lift=0.05, gamma=1.0, gain=1.1, saturation=1.0)
    graded = settings.apply(buf_v1.get_base_for_color_grading())
    buf_v2 = buf_v1.with_grading(graded, settings)
    assert buf_v2.graded_bgr is not None
    assert not np.array_equal(buf_v2.get_final_output(), raw)
    assert np.array_equal(buf_v2.restored_bgr, restored)

    # Re-running restoration updates v1 and automatically re-applies active grade_settings
    restored_2 = np.full((32, 32, 3), 150, dtype=np.uint8)
    buf_v2_re = buf_v2.with_restoration(restored_2, {"runtime": "onnx"})
    assert np.array_equal(buf_v2_re.restored_bgr, restored_2)
    assert buf_v2_re.grade_settings == settings
    assert buf_v2_re.graded_bgr is not None
    assert not np.array_equal(buf_v2_re.graded_bgr, graded)


def test_vision_and_voice_graceful_fallback_when_weights_missing(tmp_path: Path, monkeypatch):
    # Vision missing weights -> classical OpenCV fallback, zero crash
    monkeypatch.setenv("AUTODATA_IMAGE_MODEL_DIR", str(tmp_path / "empty_vision"))
    img = np.random.default_rng(42).integers(20, 220, size=(64, 64, 3), dtype=np.uint8)
    vision_res = run_neural_restoration(img, model_name="NAFNet (Fast Denoise/Deblur)", scale_factor=1, device="cpu")
    assert vision_res["status"] == "fallback"
    assert vision_res["fallback_reason"] == "weights_missing"
    assert vision_res["image_bgr"].shape == img.shape

    # Voice missing weights -> classical DSP fallback, zero crash
    monkeypatch.setenv("AUTODATA_VOICE_MODELS_DIR", str(tmp_path / "empty_voice"))
    sr = 16000
    t = np.linspace(0.0, 0.25, int(sr * 0.25), endpoint=False, dtype=np.float32)
    audio = 0.2 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
    denoise_res = apply_deepfilternet3_sota(audio, sr=sr, device_ctx={"voice_model_dir": str(tmp_path / "empty_voice")})
    assert denoise_res["status"] == "fallback"
    assert denoise_res["fallback_reason"] == "weights_missing"
    assert denoise_res["engine_used"] == "Tier1_STFT_Spectral_Gating"
    assert denoise_res["audio"].size > 0

    bwe_res = apply_voicefixer_sota(audio, sr_in=sr, target_sr=48000, device_ctx={"voice_model_dir": str(tmp_path / "empty_voice")})
    assert bwe_res["status"] == "fallback"
    assert bwe_res["fallback_reason"] == "weights_missing"
    assert bwe_res["audio"].size > 0


def test_video_tier2_neural_and_fallback(tmp_path: Path, monkeypatch):
    import cv2
    from core.schema_inference import ExecutionStatus
    from modules.video.pipeline_video import process_video_pipeline

    clip_path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*"MJPG"), 12.0, (64, 48))
    assert writer.isOpened()
    try:
        for idx in range(4):
            frame = np.full((48, 64, 3), 40 + idx * 30, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()

    # Empty image model dir -> graceful Tier-1 fallback with fallback reason recorded
    monkeypatch.setenv("AUTODATA_IMAGE_MODEL_DIR", str(tmp_path / "empty_vision"))
    assert ModelRegistry.resolve_tier("real-esrgan") is ExecutionTier.CLASSICAL_FALLBACK
    fallback_res = process_video_pipeline(
        clip_path,
        sample_every_n_frames=2,
        processing_tier="tier2",
        neural_model="Real-ESRGAN (4x Super-Res)",
    )
    assert fallback_res.status == ExecutionStatus.SUCCESS
    assert fallback_res.module_result.metrics["neural_applied"] is False
    assert fallback_res.module_result.metrics["neural_fallback_reason"] == "weights_missing"
    assert fallback_res.module_result.metrics["engine_used"] == "Tier1_Video_Classical"

    # Real workspace weights -> Tier-2 SOTA neural executes if present on disk
    monkeypatch.delenv("AUTODATA_IMAGE_MODEL_DIR", raising=False)
    if ModelRegistry.resolve_tier("real-esrgan") is ExecutionTier.SOTA_NEURAL:
        sota_res = process_video_pipeline(
            clip_path,
            sample_every_n_frames=2,
            processing_tier="tier2",
            neural_model="Real-ESRGAN (4x Super-Res)",
        )
        assert sota_res.status == ExecutionStatus.SUCCESS
        assert sota_res.module_result.metrics["neural_applied"] is True
        assert sota_res.module_result.metrics["neural_frames_enhanced"] == 2
        assert sota_res.module_result.metrics["engine_used"] == "SOTA_Neural_Video"
