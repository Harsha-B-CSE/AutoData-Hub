"""Video staging, working-set admission, partial results, and deferred export."""

from contextlib import nullcontext
import io
import json
import zipfile

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from core.schema_inference import ExecutionStatus
from modules.video import extract_keyframes, iter_video_frames, open_video_source, process_video_pipeline
from modules.video import keyframe_extractor as extractor
from modules.video.keyframe_extractor import (
    get_video_memory_budget_bytes,
    get_video_max_upload_bytes,
    get_video_max_keyframes,
    prefer_gpu,
)
from modules.video.artifacts import publish_video_artifacts
from ui.tabs import tab_video
from ui.tabs_video import main_layout


class ChunkedUpload(io.BytesIO):
    def __init__(self, payload):
        super().__init__(payload)
        self.requests = []

    def getvalue(self):
        pytest.fail("An upload must not be materialized with getvalue().")

    def read(self, n=-1):
        assert 0 < n <= 256 * 1024
        self.requests.append(n)
        return super().read(n)


@pytest.fixture
def clip(tmp_path):
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 24, (160, 96))
    assert writer.isOpened()
    try:
        for i in range(24):
            frame = np.full((96, 160, 3), (40, 90, 160) if i < 12 else (180, 80, 20), np.uint8)
            cv2.rectangle(frame, (i * 2, 12), (i * 2 + 15, 35), (230, 230, 230), -1)
            writer.write(frame)
    finally:
        writer.release()
    return path


def test_staging_uses_bounded_reads_restores_cursor_and_cleans_up():
    data = b"video" * 150_000
    stream = ChunkedUpload(data)
    stream.seek(31)
    with open_video_source({"source": stream, "filename": "sample.avi"}) as (path, name):
        assert name == "sample.avi" and path.read_bytes() == data
        assert stream.tell() == 31
    assert len(stream.requests) > 2
    assert not path.exists()


def test_staging_rejects_oversize_without_materializing_or_leaking(tmp_path, monkeypatch):
    monkeypatch.setattr(extractor, "MAX_UPLOAD_BYTES", 1024)
    monkeypatch.setattr(extractor.tempfile, "tempdir", str(tmp_path))
    seekable = ChunkedUpload(b"x" * 1025)
    seekable.seek(44)
    with pytest.raises(ValueError, match="staging limit"), open_video_source(seekable):
        pytest.fail("Oversized seekable upload admitted.")
    assert not seekable.requests and seekable.tell() == 44

    class Pipe(ChunkedUpload):
        def tell(self):
            raise io.UnsupportedOperation("not seekable")

    pipe = Pipe(b"y" * 2048)
    with pytest.raises(ValueError, match="staging limit"), open_video_source(pipe):
        pytest.fail("Oversized pipe admitted.")
    assert pipe.requests == [1025]  # only one excess byte needed to reject
    with pytest.raises(ValueError, match="staging limit"), open_video_source(memoryview(b"z" * 1025)):
        pytest.fail("Oversized buffer admitted.")
    with pytest.raises(TypeError, match="binary readable"), open_video_source({"bytes": 10**12}):
        pytest.fail("Integer was implicitly converted into a huge byte string.")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("budget", [0, -1, 1, float("nan"), float("inf")])
def test_unusable_budget_fails_before_reading_upload(budget):
    source = ChunkedUpload(b"not even opened")
    result = process_video_pipeline(source, memory_budget_bytes=budget)
    assert result.status == result.module_result.status == ExecutionStatus.FAILED
    assert "budget" in result.error_message and not result.transformed_frames
    assert not source.requests


@pytest.mark.parametrize("source", [b"", {"filename": "bad.mp4", "bytes": b"not a movie"}])
def test_empty_and_corrupt_sources_fail_without_outputs(source):
    result = process_video_pipeline(source)
    assert result.status == result.module_result.status == ExecutionStatus.FAILED
    assert result.error_message and not result.transformed_frames


class Capture:
    """Metadata can lie; this decoder never allocates above 16x16 in a test."""

    def __init__(self, width, height, reported=5, readable=2):
        self.width, self.height = width, height
        self.reported, self.readable = reported, readable
        self.grabs = self.retrieves = 0
        self.released = False

    def isOpened(self):
        return True

    def release(self):
        self.released = True

    def get(self, prop):
        return {
            cv2.CAP_PROP_FRAME_WIDTH: self.width, cv2.CAP_PROP_FRAME_HEIGHT: self.height,
            cv2.CAP_PROP_FRAME_COUNT: self.reported, cv2.CAP_PROP_FPS: 24.0,
        }[prop]

    def grab(self):
        self.grabs += 1
        return self.grabs <= self.readable

    def retrieve(self):
        self.retrieves += 1
        return True, np.zeros((16, 16, 3), np.uint8)


@pytest.mark.parametrize("width,height,error", [
    (0, 64, "dimensions"), (float("nan"), 48, "dimensions"), (8192, 4320, "dimensions"),
    (4096, 4096, "dimensions"), (3840, 2160, "budget"),
])
def test_source_preflight_precedes_first_decode_even_for_tiny_previews(monkeypatch, width, height, error):
    cap = Capture(width, height)
    monkeypatch.setattr(cv2, "VideoCapture", lambda *_: cap)
    result = process_video_pipeline(b"fake", max_dimension=16, memory_budget_bytes=4 * 2**20)
    assert result.status == ExecutionStatus.FAILED and error in result.error_message
    assert cap.grabs == cap.retrieves == 0 and cap.released


def test_one_frame_processing_scratch_is_checked_before_decode(monkeypatch):
    # Both 1080p BGR images and the decode reserve fit 64 MiB; the full-size
    # floating-point working arrays required for grading do not.
    cap = Capture(1920, 1080)
    monkeypatch.setattr(cv2, "VideoCapture", lambda *_: cap)
    result = process_video_pipeline(b"fake", max_dimension=None, memory_budget_bytes=64 * 2**20)
    assert result.status == ExecutionStatus.FAILED and "budget" in result.error_message
    assert cap.grabs == cap.retrieves == 0 and cap.released


def test_changed_frame_layout_is_not_analyzed(monkeypatch):
    cap = Capture(8, 8)  # retrieve returns 16x16
    monkeypatch.setattr(cv2, "VideoCapture", lambda *_: cap)
    result = process_video_pipeline(b"fake")
    assert result.status == ExecutionStatus.FAILED and "frame layout" in result.error_message
    assert cap.retrieves == 1 and cap.released and not result.transformed_frames


def test_dimension_change_on_skipped_frame_stops_capture(monkeypatch):
    class VariableSize(Capture):
        def grab(self):
            ok = super().grab()
            if self.grabs == 2:
                self.width = 8192  # only metadata, never allocate this frame
            return ok

    cap = VariableSize(16, 16)
    monkeypatch.setattr(cv2, "VideoCapture", lambda *_: cap)
    result = process_video_pipeline(b"fake", sample_every_n_frames=8)
    assert result.status == ExecutionStatus.FAILED and "dimensions changed" in result.error_message
    assert cap.grabs == 2 and cap.retrieves == 1 and cap.released


def test_stream_iterator_limit_does_not_scan_the_next_stride(monkeypatch):
    cap = Capture(16, 16, readable=1000)
    monkeypatch.setattr(cv2, "VideoCapture", lambda *_: cap)
    assert len(list(iter_video_frames("fake.avi", stride=1000, max_frames=1))) == 1
    assert cap.grabs == cap.retrieves == 1 and cap.released


@pytest.mark.parametrize("reported,limit,status,reason", [
    (5, 5, ExecutionStatus.PARTIAL, "early_end_of_stream"),
    (0, 1, ExecutionStatus.PARTIAL, "max_keyframes"),
    (0, 2, ExecutionStatus.SUCCESS, "end_of_stream"),
    (1, 5, ExecutionStatus.SUCCESS, "end_of_stream"),
])
def test_sampling_does_not_trust_reported_counts(monkeypatch, reported, limit, status, reason):
    cap = Capture(16, 16, reported=reported)
    monkeypatch.setattr(cv2, "VideoCapture", lambda *_: cap)
    result = process_video_pipeline(b"fake", max_keyframes=limit)
    assert result.status == result.module_result.status == status
    assert result.module_result.metrics["sampling_stop_reason"] == reason
    assert cap.retrieves == len(result.transformed_frames) == min(limit, 2)
    assert cap.released


def test_pipeline_budgets_both_frame_sets_and_work_arrays(clip):
    budget = 4 * 2**20
    assert extract_keyframes(clip, memory_budget_bytes=budget)["keyframe_count"] == 24
    upload = ChunkedUpload(clip.read_bytes())
    result = process_video_pipeline(upload, memory_budget_bytes=budget, apply_grading=True)
    assert result.status == result.module_result.status == ExecutionStatus.PARTIAL
    m = result.module_result.metrics
    n = len(result.transformed_frames)
    assert 0 < n < 24 and m["keyframe_count"] == n
    assert m["sampling_stop_reason"] == "memory_budget" and not m["sampling_complete"]
    assert "working memory budget" in result.module_result.issues[0]
    assert m["retained_original_bytes"] == m["retained_output_bytes"] == n * 160 * 96 * 3
    assert m["source_buffer_bytes"] == clip.stat().st_size
    assert m["source_buffer_bytes"] + 2 * m["retained_original_bytes"] < m["estimated_peak_bytes"]
    assert m["estimated_peak_bytes"] <= m["memory_budget_bytes"] == budget and m["within_memory_budget"]
    assert len(result.module_result.artifacts["gain_history"]) == n
    assert m["sharp_frames"] + m["motion_blur_frames"] + m["defocus_blur_frames"] == n
    assert sum(m["stage_times_ms"].values()) == pytest.approx(result.execution_time_ms)


def test_exact_budget_boundary_is_inclusive(clip):
    budget = process_video_pipeline(clip, max_keyframes=2).module_result.metrics["estimated_peak_bytes"]
    exact = process_video_pipeline(clip, memory_budget_bytes=budget)
    below = process_video_pipeline(clip, memory_budget_bytes=budget - 1)
    assert len(exact.transformed_frames) == 2 and len(below.transformed_frames) == 1
    assert exact.module_result.metrics["estimated_peak_bytes"] == budget
    assert below.module_result.metrics["estimated_peak_bytes"] <= budget - 1
    assert exact.status == below.status == ExecutionStatus.PARTIAL


@pytest.mark.parametrize(("reported", "limit", "expected", "basis", "ratio"), [
    (0, 10, 6, "observed_eof", 0.5), (1, 10, 6, "observed_eof", 0.5),
    (8, 1, 8, "container_estimate", 1 / 8), (0, 1, None, "unknown", None),
    (1, 1, None, "unknown", None), (8, 10, 8, "container_estimate", 3 / 8),
])
def test_coverage_counts_analyzed_frames_not_stride_or_lookahead(monkeypatch, reported, limit, expected, basis, ratio):
    cap = Capture(16, 16, reported=reported, readable=6)
    monkeypatch.setattr(cv2, "VideoCapture", lambda *_: cap)
    result = process_video_pipeline(b"clip", sample_every_n_frames=2, max_keyframes=limit)
    m = result.module_result.metrics
    assert (m["coverage_total_frames"], m["coverage_basis"], m["coverage_ratio"]) == (expected, basis, ratio)
    assert m["sampled_frames"] == m["keyframe_count"]
    assert m["total_frames"] == expected
    assert result.metadata["sampled_frames"] == m["keyframe_count"]
    assert result.metadata["total_frames"] == expected
    assert m["keyframe_count"] == cap.retrieves and m["frames_scanned"] > cap.retrieves
    assert m["sampling_complete"] == (basis == "observed_eof")
    assert ("unknown" in m["coverage_summary"]) == (ratio is None)


def test_neural_intermediates_are_not_retained_as_a_third_sequence(clip, monkeypatch):
    import weakref
    from modules.image import neural_restoration

    previous = []
    def restore(frame, **_):
        assert not previous or previous[-1]() is None
        output = frame.copy()
        previous.append(weakref.ref(output))
        return {"neural_applied": True, "image_bgr": output, "runtime": "test"}

    monkeypatch.setattr(neural_restoration, "run_neural_restoration", restore)
    result = process_video_pipeline(clip, processing_tier="tier2", sample_every_n_frames=4)
    assert result.status == ExecutionStatus.SUCCESS, result.error_message
    m = result.module_result.metrics
    assert m["neural_frames_enhanced"] == len(previous) == 6 and all(ref() is None for ref in previous)
    assert 0 < m["neural_workspace_bytes"] < m["estimated_peak_bytes"] <= m["memory_budget_bytes"]

    previous.clear()
    result = process_video_pipeline(clip, processing_tier="tier2", memory_budget_bytes=4 * 2**20, sample_every_n_frames=4)
    m = result.module_result.metrics
    assert not previous and not m["neural_applied"] and m["neural_fallback_reason"] == "neural_workspace_exceeds_budget"
    assert m["estimated_peak_bytes"] <= m["memory_budget_bytes"] == 4 * 2**20


def test_large_publication_is_not_buffered_for_playback_or_download(tmp_path, monkeypatch):
    from modules.video.artifacts import file_signature

    monkeypatch.setenv("STORAGE_BASE_DIR", str(tmp_path))
    out = tmp_path / "out"
    out.mkdir()
    path = out / "video_processed_1080p.mp4"
    path.write_bytes(b"published")
    monkeypatch.setattr(tab_video.st, "session_state", {"video_output_path": path})
    monkeypatch.setattr(tab_video.st, "video", lambda *a, **k: pytest.fail("Oversized file opened as a player"))
    warnings = []
    monkeypatch.setattr(tab_video.st, "warning", warnings.append)
    tab_video.render_video_download_panel({"memory_budget_bytes": 10, "retained_output_bytes": 2})
    assert warnings and "published" in warnings[0] and "budget" in warnings[0]
    with pytest.raises(ValueError, match="budget"):
        tab_video._download_bytes(path, file_signature(path.stat()), 8)
    assert path.read_bytes() == b"published"


def test_download_is_deferred_and_contains_exactly_the_selected_outputs(monkeypatch, tmp_path, clip):
    monkeypatch.setenv("STORAGE_BASE_DIR", str(tmp_path / "storage"))
    result = process_video_pipeline(clip, max_keyframes=3, sample_every_n_frames=2)
    video, archive_path = publish_video_artifacts(clip, result, clip.name)
    buttons = {}

    class Column:
        def download_button(self, label, *, data, **kwargs):
            buttons[kwargs["key"]] = data

    monkeypatch.setattr(tab_video.st, "session_state", {
        "video_output_path": video, "video_zip_path": archive_path,
        "video_artifact_signatures": result.metadata["video_artifact_signatures"],
    })
    monkeypatch.setattr(tab_video.st, "video", lambda *args, **kwargs: None)
    monkeypatch.setattr(tab_video.st, "columns", lambda n: [Column() for _ in range(n)])
    tab_video.render_video_download_panel()
    download = buttons["dl_video_zip_in_tab"]
    assert callable(download)
    with zipfile.ZipFile(io.BytesIO(download())) as archive:
        names = [f"frames/frame_{i:04d}.png" for i in (0, 2, 4)]
        assert archive.namelist() == ["video_telemetry_manifest.json", *names]
        manifest = json.loads(archive.read("video_telemetry_manifest.json"))
        assert manifest["status"] == "partial" and manifest["metrics"]["coverage_ratio"] == 3 / 24
        for name, expected in zip(names, result.transformed_frames, strict=True):
            image = cv2.imdecode(np.frombuffer(archive.read(name), np.uint8), cv2.IMREAD_COLOR)
            np.testing.assert_array_equal(image, expected)

    captions = []
    monkeypatch.setattr(tab_video.st, "caption", captions.append)
    buttons.clear()
    tab_video.render_video_download_panel(result.module_result.metrics)
    assert any("Analyzed 3 of 24" in c for c in captions)
    assert "dl_video_mp4_in_tab" in buttons and "dl_video_zip_in_tab" in buttons


def test_ui_warns_on_partial_sampling_and_drops_stale_result(monkeypatch, tmp_path, clip):
    from functools import partial

    monkeypatch.setenv("STORAGE_BASE_DIR", str(tmp_path / "storage"))
    monkeypatch.setenv("VIDEO_MEMORY_BUDGET_MIB", "224")
    monkeypatch.setenv("VIDEO_CUDA_MEMORY_BUDGET_MIB", "224")
    monkeypatch.setattr(main_layout.ModelRegistry, "resolve_tier", lambda _: main_layout.ExecutionTier.CLASSICAL_FALLBACK)
    # Guard: classical-tier UI must never import torch or load neural weights.
    monkeypatch.setattr("modules.video.pipeline_video.release_cuda_workspace", lambda: None)
    monkeypatch.setattr("core.lineage.detect_hardware_tier", lambda: "cpu")
    monkeypatch.setattr(
        "modules.video.pipeline_video.get_cached_hardware_context",
        lambda: {
            "is_gpu": False,
            "device": "cpu",
            "device_name": "CPU Host",
            "vram_total_mb": None,
            "execution_provider": "CPUExecutionProvider",
        },
    )
    monkeypatch.setattr(main_layout, "get_video_max_keyframes", lambda: 120)
    monkeypatch.setattr("modules.video.keyframe_extractor.get_video_max_keyframes", lambda: 120)
    monkeypatch.setattr(main_layout, "process_video_pipeline", partial(process_video_pipeline, max_keyframes=1))
    app = AppTest.from_string(
        "import streamlit as st\nfrom ui.tabs_video.main_layout import render_video_app\n"
        "render_video_app(st.session_state.clip)",
        default_timeout=15,
    )
    stream = ChunkedUpload(clip.read_bytes())
    app.session_state["clip"] = {"source": stream, "filename": clip.name, "upload_id": "original"}
    app.run()
    assert not stream.requests and not app.exception
    app.button(key="video_run_pipeline").click().run()
    assert not app.exception and any("Partial sampling" in w.value for w in app.warning)
    assert any("Analyzed 1 of 24" in c.value and "container estimate" in c.value for c in app.caption)
    assert len(app.tabs) == 4
    app.session_state["clip"] = {"bytes": b"corrupt", "filename": clip.name}
    app.run()
    assert not app.tabs and "video_transform_result" not in app.session_state
    app.button(key="video_run_pipeline").click().run()
    assert not app.exception and app.error and not app.tabs


# --- .env-configurable budget tests ---


def test_env_memory_budget_override(monkeypatch):
    monkeypatch.setenv("VIDEO_MEMORY_BUDGET_MIB", "512")
    assert get_video_memory_budget_bytes() == 512 * 1024 * 1024


def test_env_max_upload_override(monkeypatch):
    monkeypatch.setenv("VIDEO_MAX_UPLOAD_MIB", "100")
    assert get_video_max_upload_bytes() == 100 * 1024 * 1024


def test_env_max_keyframes_override(monkeypatch, clip):
    monkeypatch.setenv("VIDEO_MAX_KEYFRAMES", "5")
    result = extract_keyframes(clip, sample_every_n_frames=1)
    assert result["keyframe_count"] <= 5


def test_malformed_env_falls_back_to_default(monkeypatch):
    monkeypatch.setenv("VIDEO_MEMORY_BUDGET_MIB", "garbage")
    assert get_video_memory_budget_bytes() == 224 * 1024 * 1024
    monkeypatch.setenv("VIDEO_MAX_UPLOAD_MIB", "garbage")
    assert get_video_max_upload_bytes() == 200 * 1024 * 1024


def test_negative_env_clamps_to_safe_min(monkeypatch):
    monkeypatch.setenv("VIDEO_MEMORY_BUDGET_MIB", "-100")
    assert get_video_memory_budget_bytes() == 64 * 1024 * 1024
    monkeypatch.setenv("VIDEO_MAX_UPLOAD_MIB", "-50")
    assert get_video_max_upload_bytes() == 64 * 1024 * 1024


def test_env_over_clamps_to_safe_max(monkeypatch):
    monkeypatch.setenv("VIDEO_MEMORY_BUDGET_MIB", "99999")
    assert get_video_memory_budget_bytes() == 8192 * 1024 * 1024


def test_prefer_gpu_defaults_to_true(monkeypatch):
    monkeypatch.delenv("PREFER_GPU", raising=False)
    assert prefer_gpu() is True


def test_prefer_gpu_false(monkeypatch):
    monkeypatch.setenv("PREFER_GPU", "false")
    assert prefer_gpu() is False


# --- GPU-primary routing tests ---


def _fake_hardware_ctx(is_gpu: bool) -> dict:
    return {
        "is_gpu": is_gpu,
        "device": "cuda" if is_gpu else "cpu",
        "pytorch_device": "cuda" if is_gpu else "cpu",
        "device_name": "Test GPU" if is_gpu else "CPU Host",
        "vram_total_mb": 6144 if is_gpu else None,
        "execution_provider": "CUDAExecutionProvider" if is_gpu else "CPUExecutionProvider",
        "providers": (["CUDAExecutionProvider", "CPUExecutionProvider"] if is_gpu
                      else ["CPUExecutionProvider"]),
        "torch_available": is_gpu,
        "onnxruntime_available": True,
        "autocast_context": nullcontext,
    }


def test_gpu_primary_device_used_when_cuda_available(monkeypatch, clip):
    monkeypatch.setattr(
        "modules.video.pipeline_video.get_cached_hardware_context",
        lambda: _fake_hardware_ctx(True),
    )
    monkeypatch.setenv("PREFER_GPU", "true")
    monkeypatch.setenv("VIDEO_MEMORY_BUDGET_MIB", "224")
    monkeypatch.setenv("VIDEO_CUDA_MEMORY_BUDGET_MIB", "224")
    result = process_video_pipeline(clip, processing_tier="tier1")
    assert result.module_result.metrics["device_used"] == "cuda"
    assert result.module_result.metrics["budget_mib"] == 224.0


def test_cpu_fallback_when_cuda_unavailable(monkeypatch, clip):
    monkeypatch.setattr(
        "modules.video.pipeline_video.get_cached_hardware_context",
        lambda: _fake_hardware_ctx(False),
    )
    monkeypatch.setenv("PREFER_GPU", "true")
    result = process_video_pipeline(clip, processing_tier="tier1")
    assert result.module_result.metrics["device_used"] == "cpu"


def test_prefer_gpu_false_uses_cpu_even_when_cuda_available(monkeypatch, clip):
    monkeypatch.setattr(
        "modules.video.pipeline_video.get_cached_hardware_context",
        lambda: _fake_hardware_ctx(True),
    )
    monkeypatch.setenv("PREFER_GPU", "false")
    result = process_video_pipeline(clip, processing_tier="tier1")
    assert result.module_result.metrics["device_used"] == "cpu"


def test_env_budget_flows_through_to_pipeline_metrics(monkeypatch, clip):
    monkeypatch.setenv("VIDEO_MEMORY_BUDGET_MIB", "300")
    result = process_video_pipeline(clip, processing_tier="tier1")
    m = result.module_result.metrics
    assert m["budget_mib"] == 300.0
    assert m["memory_budget_bytes"] == 300 * 1024 * 1024


def test_explicit_low_budget_triggers_neural_workspace_exceeds_budget(clip):
    result = process_video_pipeline(clip, processing_tier="tier2",
                                      memory_budget_bytes=4 * 2**20, sample_every_n_frames=4)
    m = result.module_result.metrics
    assert not m["neural_applied"]
    assert m["neural_fallback_reason"] == "neural_workspace_exceeds_budget"
    assert m["estimated_peak_bytes"] <= m["memory_budget_bytes"] == 4 * 2**20


def test_explicit_high_budget_enables_neural(clip, monkeypatch):
    from modules.image import neural_restoration

    def model_status(model_name, *, execution_context=None):
        return {
            "model_name": model_name,
            "weights_available": True,
            "integrity_valid": True,
            "runtime_available": True,
            "ready": True,
            "providers": ["CPUExecutionProvider"],
            "device": "cpu",
            "device_name": "CPU Host",
            "execution_provider": "CPUExecutionProvider",
            "task": "denoise_deblur",
            "native_scale": 1,
        }

    def restore(frame, **_):
        output = frame.copy()
        return {"neural_applied": True, "image_bgr": output, "runtime": "test"}

    monkeypatch.setattr(neural_restoration, "get_neural_model_status", model_status)
    monkeypatch.setattr(neural_restoration, "run_neural_restoration", restore)
    monkeypatch.setattr(
        neural_restoration, "check_neural_weights", lambda *a, **k: True, raising=False
    )
    monkeypatch.setattr(
        "modules.video.pipeline_video.get_neural_model_status", model_status, raising=False
    )
    monkeypatch.setattr(
        "modules.video.pipeline_video.run_neural_restoration", restore, raising=False
    )
    monkeypatch.setattr(
        "modules.video.pipeline_video.check_neural_weights",
        lambda *a, **k: True,
        raising=False,
    )
    monkeypatch.setattr(
        "modules.video.pipeline_video.get_cached_hardware_context",
        lambda: _fake_hardware_ctx(False),
    )
    for env_var in (
        "VIDEO_MEMORY_BUDGET_MIB",
        "VIDEO_MAX_UPLOAD_MIB",
        "VIDEO_MAX_KEYFRAMES",
        "VIDEO_CUDA_MEMORY_BUDGET_MIB",
        "AUTODATA_IMAGE_MODEL_DIR",
        "AUTODATA_ORT_PRELOAD_DLLS",
    ):
        monkeypatch.delenv(env_var, raising=False)
    monkeypatch.setenv("PREFER_GPU", "false")
    result = process_video_pipeline(clip, processing_tier="tier2",
                                      memory_budget_bytes=512 * 2**20, sample_every_n_frames=4)
    m = result.module_result.metrics
    assert m["neural_applied"], f"fallback={m.get('neural_fallback_reason')}"
    assert m["neural_fallback_reason"] is None, f"fallback={m.get('neural_fallback_reason')}"
