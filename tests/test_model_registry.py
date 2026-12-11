"""Targeted unit tests for dual-path ModelRegistry resolution and ORT isolation."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from core.model_registry import ExecutionTier, ModelMeta, ModelRegistry
from utils.setup_voice_models import MODEL_NAME


def _isolated_registry(monkeypatch, home_dir: Path, work_dir: Path) -> None:
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home_dir))
    monkeypatch.chdir(work_dir)
    monkeypatch.setenv("AUTODATA_IMAGE_MODEL_DIR", str(work_dir / "empty_vision"))
    monkeypatch.setenv("AUTODATA_VOICE_MODEL_DIR", str(work_dir / "empty_voice"))


def test_dual_path_resolution_checks_storage_and_all_os_caches(tmp_path: Path, monkeypatch):
    work_dir = tmp_path / "workspace"
    home_dir = tmp_path / "home"
    (work_dir / "empty_vision").mkdir(parents=True)
    (work_dir / "empty_voice").mkdir(parents=True)
    home_dir.mkdir(parents=True)
    _isolated_registry(monkeypatch, home_dir, work_dir)

    # Local zero-byte files must not promote to SOTA_NEURAL
    zero_file = work_dir / "storage/models/vision/nafnet.onnx"
    zero_file.parent.mkdir(parents=True, exist_ok=True)
    zero_file.write_bytes(b"")

    assert set(ModelRegistry.list_by_modality("voice")) == {MODEL_NAME.lower()}
    assert ModelRegistry.get_meta(MODEL_NAME).required_pkg == "clearvoice"
    assert ModelRegistry.resolve_tier(MODEL_NAME) is ExecutionTier.UNAVAILABLE
    assert ModelRegistry.resolve_tier("nafnet") is ExecutionTier.CLASSICAL_FALLBACK

    # Non-empty local storage weights promote cleanly
    (work_dir / "storage/models/vision/restormer.onnx").parent.mkdir(parents=True, exist_ok=True)
    (work_dir / "storage/models/vision/restormer.onnx").write_bytes(b"restormer-weights")
    assert ModelRegistry.resolve_tier("restormer") is ExecutionTier.SOTA_NEURAL

    # A vision model in the OS user cache still wins over an empty local placeholder.
    cache_file = home_dir / ".cache" / "autodata_hub" / "vision" / "nafnet.onnx"
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_bytes(b"valid-cached-weight-bytes")
    assert ModelRegistry.resolve_weight_path("nafnet") == cache_file
    assert ModelRegistry.resolve_tier("nafnet") is ExecutionTier.SOTA_NEURAL


def test_empty_os_cache_directory_stays_classical_fallback(tmp_path: Path, monkeypatch):
    meta = ModelMeta(
        name="custom_test",
        modality="vision",
        local_path=tmp_path / "missing.onnx",
        user_cache_dir=tmp_path / "cache_with_zero_byte",
        pkg_name="onnxruntime",
        description="Zero-byte cache test",
    )
    meta.user_cache_dir.mkdir(parents=True)
    (meta.user_cache_dir / "placeholder.onnx").write_bytes(b"")
    monkeypatch.setitem(ModelRegistry.REGISTRY, "custom_test", meta)

    assert ModelRegistry.resolve_weight_path("custom_test") is None
    assert ModelRegistry.resolve_tier("custom_test") is ExecutionTier.CLASSICAL_FALLBACK


def test_onnxruntime_and_onnxruntime_gpu_are_never_mixed(monkeypatch):
    report = ModelRegistry.check_onnxruntime_isolation()
    assert report["isolated"] is True
    assert report["conflict"] is False
    assert not {"onnxruntime", "onnxruntime-gpu"}.issubset(report["installed_packages"])

    root = Path(__file__).resolve().parents[1]
    cpu_reqs = (root / "requirements-cpu.txt").read_text(encoding="utf-8")
    gpu_reqs = (root / "requirements-gpu.txt").read_text(encoding="utf-8")
    assert "onnxruntime==" in cpu_reqs and "onnxruntime-gpu" not in cpu_reqs
    assert "onnxruntime-gpu" in gpu_reqs and "\nonnxruntime==" not in gpu_reqs

    # Synthetic mixed install detection
    import importlib.metadata as importlib_metadata

    monkeypatch.setattr(
        importlib_metadata,
        "distributions",
        lambda: [
            SimpleNamespace(metadata={"Name": "onnxruntime"}),
            SimpleNamespace(metadata={"Name": "onnxruntime-gpu"}),
        ],
    )
    conflict_report = ModelRegistry.check_onnxruntime_isolation()
    assert conflict_report["isolated"] is False
    assert conflict_report["conflict"] is True
