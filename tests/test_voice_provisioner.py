"""Unit tests for voice model provisioner (utils/setup_voice_models.py).

All network access is mocked; tests run against isolated tmp_path directories.
No real downloads occur.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys

import pytest

from utils.setup_voice_models import (
    DEEPFILTERNET3_RELEASE_URL,
    MP_SENET_CONFIG_URL,
    MP_SENET_WEIGHTS_URL,
    MIN_WEIGHT_BYTES,
    ONNX_MAGIC,
    _download_with_retries,
    _find_deepfilternet_cache,
    _validate_onnx,
    _validate_safetensors,
    provision_voice_models,
)


class _FakeResponse:
    """Minimal urlopen-compatible fake response."""

    def __init__(self, payload: bytes, status: int = 200):
        self._payload = BytesIO(payload)
        self.status = status

    def read(self, n: int = -1) -> bytes:
        return self._payload.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _make_onnx_payload(size: int = MIN_WEIGHT_BYTES + 1000) -> bytes:
    return ONNX_MAGIC + b"\x00" * (size - len(ONNX_MAGIC))


def _make_safetensors_payload(size: int = MIN_WEIGHT_BYTES + 1000) -> bytes:
    header_len = 40
    header = header_len.to_bytes(8, "little") + b'{"tensors": {}}'
    return header + b"\x00" * (size - len(header))


def _monkeypatch_urlopen(monkeypatch, payload_map: dict[str, bytes]) -> None:
    """Replace urllib.request.urlopen with a fake keyed by URL."""

    def fake_urlopen(request, timeout=120):
        url = request.full_url if hasattr(request, "full_url") else str(request)
        if url in payload_map:
            return _FakeResponse(payload_map[url])
        raise FileNotFoundError(f"no mock for URL: {url}")

    import utils.setup_voice_models as svm

    monkeypatch.setattr(svm, "urlopen", fake_urlopen)


def test_validate_onnx_accepts_valid_rejects_empty(tmp_path: Path):
    valid = tmp_path / "valid.onnx"
    valid.write_bytes(_make_onnx_payload())
    assert _validate_onnx(valid) is True

    empty = tmp_path / "empty.onnx"
    empty.write_bytes(b"")
    assert _validate_onnx(empty) is False

    bad_magic = tmp_path / "bad.onnx"
    bad_magic.write_bytes(b"\x00\x00\x00\x00\x00\x00" + b"\x00" * 1000)
    assert _validate_onnx(bad_magic) is False


def test_validate_safetensors_accepts_valid_rejects_empty(tmp_path: Path):
    valid = tmp_path / "valid.safetensors"
    valid.write_bytes(_make_safetensors_payload())
    assert _validate_safetensors(valid) is True

    empty = tmp_path / "empty.safetensors"
    empty.write_bytes(b"")
    assert _validate_safetensors(empty) is False

    small = tmp_path / "small.safetensors"
    small.write_bytes(b"\x00\x00\x00\x00")
    assert _validate_safetensors(small) is False


def test_provision_voice_models_fresh_downloads_both_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Fresh device: empty cache -> downloads valid ONNX + safetensors."""
    target_dir = tmp_path / "voice"
    _monkeypatch_urlopen(
        monkeypatch,
        {
            DEEPFILTERNET3_RELEASE_URL: _make_onnx_payload(),
            MP_SENET_WEIGHTS_URL: _make_safetensors_payload(),
            MP_SENET_CONFIG_URL: b'{"sample_rate": 16000}',
        },
    )

    results = provision_voice_models(target_dir, force=False)

    df = results["deepfilternet3"]
    assert df["status"] == "[DOWNLOADED]"
    assert Path(df["file"]).is_file()
    assert _validate_onnx(Path(df["file"]))

    mp = results["mp_senet"]
    assert mp["status"] == "[DOWNLOADED]"
    assert Path(mp["file"]).is_file()
    assert _validate_safetensors(Path(mp["file"]))

    # No leftover temp files
    tmp_files = list(target_dir.glob("*.tmp"))
    assert tmp_files == []


def test_provision_voice_models_skips_existing_valid_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Existing valid weights are skipped unless force=True."""
    target_dir = tmp_path / "voice"
    target_dir.mkdir(parents=True)

    df_dest = target_dir / "deepfilternet3.onnx"
    df_dest.write_bytes(_make_onnx_payload())
    mp_dest = target_dir / "mp_senet.safetensors"
    mp_dest.write_bytes(_make_safetensors_payload())

    # No URL mocks — if provisioner tries to download, the test fails.
    results = provision_voice_models(target_dir, force=False)

    assert results["deepfilternet3"]["status"] == "[CACHED]"
    assert results["mp_senet"]["status"] == "[CACHED]"

    # force=True re-downloads
    _monkeypatch_urlopen(
        monkeypatch,
        {
            DEEPFILTERNET3_RELEASE_URL: _make_onnx_payload(),
            MP_SENET_WEIGHTS_URL: _make_safetensors_payload(),
            MP_SENET_CONFIG_URL: b'{"sample_rate": 16000}',
        },
    )
    results_forced = provision_voice_models(target_dir, force=True)
    assert results_forced["deepfilternet3"]["status"] == "[DOWNLOADED]"
    assert results_forced["mp_senet"]["status"] == "[DOWNLOADED]"


def test_provision_voice_models_corrupt_download_rejected_and_cleaned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Corrupt/zero-byte download is rejected; no partial files left behind."""
    target_dir = tmp_path / "voice"
    _monkeypatch_urlopen(
        monkeypatch,
        {
            DEEPFILTERNET3_RELEASE_URL: b"",  # zero-byte ONNX
            MP_SENET_WEIGHTS_URL: _make_safetensors_payload(),
            MP_SENET_CONFIG_URL: b'{"sample_rate": 16000}',
        },
    )

    results = provision_voice_models(target_dir, force=False)

    assert results["deepfilternet3"]["status"].startswith("[FAILED")
    assert not (target_dir / "deepfilternet3.onnx").exists()
    assert not list(target_dir.glob("*.tmp")), "temp file must be cleaned up"


def test_provision_voice_models_network_error_structured_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Offline/network error -> structured failure, no crash, Tier-1 fallback preserved."""
    target_dir = tmp_path / "voice"

    def boom(_request, timeout=120):
        raise OSError("network unreachable")

    import utils.setup_voice_models as svm

    monkeypatch.setattr(svm, "urlopen", boom)

    results = provision_voice_models(target_dir, force=False)

    assert results["deepfilternet3"]["status"].startswith("[FAILED")
    assert results["mp_senet"]["status"].startswith("[FAILED")
    # No files written on failure
    assert not (target_dir / "deepfilternet3.onnx").exists()
    assert not (target_dir / "mp_senet.safetensors").exists()


def test_find_deepfilternet_cache_recursive_search(tmp_path: Path, monkeypatch):
    """Cache lookup recurses into ~/.cache/deepfilternet subdirectories."""
    cache_root = tmp_path / "home" / ".cache" / "deepfilternet"
    nested = cache_root / "DeepFilterNet3" / "subdir"
    nested.mkdir(parents=True)
    weight = nested / "dfnet3.onnx"
    weight.write_bytes(_make_onnx_payload())

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "home"))
    found = _find_deepfilternet_cache()
    assert found == weight


def test_download_with_retries_atomic_replace_on_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Download uses temp file + os.replace; no .tmp left on success."""
    destination = tmp_path / "model.onnx"
    _monkeypatch_urlopen(
        monkeypatch,
        {DEEPFILTERNET3_RELEASE_URL: _make_onnx_payload()},
    )

    status = _download_with_retries(DEEPFILTERNET3_RELEASE_URL, destination)
    assert status == "downloaded"
    assert destination.is_file()
    assert _validate_onnx(destination)
    assert not list(tmp_path.glob("*.tmp"))


def test_download_with_retries_cleans_temp_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Failed download removes the temp file."""
    destination = tmp_path / "model.onnx"

    def boom(_request, timeout=120):
        raise OSError("network error")

    import utils.setup_voice_models as svm

    monkeypatch.setattr(svm, "urlopen", boom)

    with pytest.raises(RuntimeError):
        _download_with_retries(DEEPFILTERNET3_RELEASE_URL, destination, max_retries=2)

    assert not destination.exists()
    assert not list(tmp_path.glob("*.tmp"))


def test_ensure_voice_weights_denoiser(monkeypatch, tmp_path):
    """denoiser_sota.ensure_voice_weights reports missing when no weights."""
    from modules.voice.denoiser_sota import ensure_voice_weights

    monkeypatch.delenv("AUTODATA_VOICE_MODEL_DIR", raising=False)
    monkeypatch.delenv("AUTODATA_VOICE_MODELS_DIR", raising=False)
    monkeypatch.delenv("AUTODATA_DFNET3_MODEL", raising=False)

    # Point storage at empty tmp dir
    import core.model_registry as reg
    orig_registry = dict(reg.ModelRegistry.REGISTRY)
    reg.ModelRegistry.REGISTRY["deepfilternet3"] = reg.ModelMeta(
        name="DeepFilterNet3",
        modality="voice",
        local_path=tmp_path / "voice" / "deepfilternet3.onnx",
        user_cache_dir=tmp_path / "cache" / "deepfilternet",
        pkg_name="df",
        description="ERB Complex Speech Denoising",
    )
    try:
        result = ensure_voice_weights(auto_download=False)
        assert result["weights_available"] is False
        assert result["status"] == "weights_missing"
        assert result["download_command"] == "python -m utils.setup_voice_models"
    finally:
        reg.ModelRegistry.REGISTRY.clear()
        reg.ModelRegistry.REGISTRY.update(orig_registry)


def test_ensure_voice_weights_bandwidth(monkeypatch, tmp_path):
    """bandwidth_extension.ensure_voice_weights reports missing when no weights."""
    from modules.voice.bandwidth_extension import ensure_voice_weights

    monkeypatch.delenv("AUTODATA_VOICE_MODEL_DIR", raising=False)
    monkeypatch.delenv("AUTODATA_VOICE_MODELS_DIR", raising=False)
    monkeypatch.setenv("AUTODATA_VOICE_MODEL_DIR", str(tmp_path / "empty_voice"))

    result = ensure_voice_weights(auto_download=False)
    assert result["weights_available"] is False
    assert result["status"] == "weights_missing"
    assert result["download_command"] == "python -m utils.setup_voice_models"


def test_model_registry_voice_paths_resolved(monkeypatch, tmp_path):
    """ModelRegistry resolves storage/models/voice and ~/.cache/deepfilternet."""
    from core.model_registry import ExecutionTier, ModelRegistry

    home = tmp_path / "home"
    work = tmp_path / "workspace"
    (work / "storage" / "models" / "voice").mkdir(parents=True)
    home.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.chdir(work)

    # Empty storage + empty cache -> classical fallback
    assert ModelRegistry.resolve_tier("deepfilternet3") is ExecutionTier.CLASSICAL_FALLBACK
    assert ModelRegistry.resolve_tier("mp_senet") is ExecutionTier.CLASSICAL_FALLBACK

    # Non-empty local storage weight -> SOTA_NEURAL
    df_file = work / "storage" / "models" / "voice" / "deepfilternet3.onnx"
    df_file.write_bytes(_make_onnx_payload())
    assert ModelRegistry.resolve_tier("deepfilternet3") is ExecutionTier.SOTA_NEURAL

    # Cache hit for mp_senet
    cache_file = home / ".cache" / "torch" / "hub" / "checkpoints" / "mp_senet.safetensors"
    cache_file.parent.mkdir(parents=True)
    cache_file.write_bytes(_make_safetensors_payload())
    assert ModelRegistry.resolve_weight_path("mp_senet") == cache_file
    assert ModelRegistry.resolve_tier("mp_senet") is ExecutionTier.SOTA_NEURAL


def test_no_onnxruntime_conflict_in_requirements(monkeypatch, tmp_path):
    """requirements-cpu.txt has onnxruntime but not onnxruntime-gpu, and vice versa."""
    root = Path(__file__).resolve().parents[1]
    cpu_reqs = (root / "requirements-cpu.txt").read_text(encoding="utf-8")
    gpu_reqs = (root / "requirements-gpu.txt").read_text(encoding="utf-8")
    assert "onnxruntime==" in cpu_reqs
    assert "onnxruntime-gpu" not in cpu_reqs
    assert "onnxruntime-gpu" in gpu_reqs
    assert "\nonnxruntime==" not in gpu_reqs
    # Voice download deps declared in both profiles
    for reqs in (cpu_reqs, gpu_reqs):
        assert "deepfilternet==" in reqs
        assert "huggingface_hub>=" in reqs
        assert "requests>=" in reqs
