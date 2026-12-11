"""Offline tests for the exact ClearVoice worker layout and trusted asset boundary."""

from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path
import sys

import pytest

from core.model_registry import ExecutionTier, ModelRegistry
from utils import setup_models, setup_voice_models as voice


@pytest.fixture
def release(monkeypatch, tmp_path):
    payload = b"small test checkpoint, not model weights"
    marker = (voice.CHECKPOINT + "\n").encode("ascii")
    files = {voice.CHECKPOINT: payload, voice.SELECTOR: marker}
    monkeypatch.setitem(voice.MODEL_FILES, voice.CHECKPOINT, (len(payload), hashlib.sha256(payload).hexdigest()))
    monkeypatch.setattr(voice, "DEFAULT_MODEL_DIR", tmp_path / "workspace")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "home"))
    monkeypatch.delenv("AUTODATA_VOICE_MODEL_DIR", raising=False)
    monkeypatch.delenv("AUTODATA_VOICE_MODELS_DIR", raising=False)
    calls = []

    def fetch(request, timeout):
        name = request.full_url.rsplit("/", 1)[-1]
        assert request.full_url == f"https://huggingface.co/{voice.REPOSITORY}/resolve/{voice.REVISION}/{name}"
        calls.append(name)
        return BytesIO(files[name])

    monkeypatch.setattr(voice, "urlopen", fetch)
    return files, calls


def test_manifest_matches_publisher_release():
    assert voice.REPOSITORY == "alibabasglab/MossFormer2_SE_48K"
    assert voice.REVISION == "eff8c97925c8bec812af707814b3e5d777fd4503"
    assert voice.MODEL_FILES["last_best_checkpoint.pt"] == (
        221_552_019, "03692b9f773bbd6bb43b9c5a41f96b1e28affd66e13796b7bec66ad3d8b227c6",
    )
    marker = b"last_best_checkpoint.pt\n"
    assert voice.MODEL_FILES["last_best_checkpoint"] == (len(marker), hashlib.sha256(marker).hexdigest())


def test_project_setup_runtime_and_registry_share_one_verified_layout(release, monkeypatch, tmp_path):
    files, calls = release
    root = tmp_path / "voice"
    monkeypatch.setenv("AUTODATA_VOICE_MODEL_DIR", str(root))
    with pytest.raises(RuntimeError, match="python -m utils.setup_voice_models"):
        voice.require_voice_checkpoint()
    assert not root.exists() and calls == []

    weight = voice.provision_voice_models()
    assert weight == root / "checkpoints" / "MossFormer2_SE_48K" / "last_best_checkpoint.pt"
    assert weight.read_bytes() == files[voice.CHECKPOINT]
    assert weight.with_name(voice.SELECTOR).read_bytes() == b"last_best_checkpoint.pt\n"
    assert weight.parents[2] == root  # Worker cwd; ClearVoice resolves checkpoints/ relative to it.
    assert voice.require_voice_checkpoint() == weight
    assert ModelRegistry.resolve_weight_path(voice.MODEL_NAME) == weight
    assert ModelRegistry.resolve_tier(voice.MODEL_NAME) is ExecutionTier.SOTA_NEURAL
    assert voice.provision_voice_models() == weight
    assert calls == [voice.CHECKPOINT, voice.SELECTOR]

    # A marker alone, another non-empty .pt, or a fallback reachable elsewhere cannot pass.
    weight.rename(weight.with_name("other.pt"))
    assert ModelRegistry.resolve_tier(voice.MODEL_NAME) is ExecutionTier.UNAVAILABLE
    assert ModelRegistry.resolve_weight_path(voice.MODEL_NAME) is None
    assert calls == [voice.CHECKPOINT, voice.SELECTOR]


def test_default_cache_is_exact_and_overrides_do_not_search_elsewhere(release, monkeypatch, tmp_path):
    _, calls = release
    user_root = Path.home() / voice.USER_CACHE_DIR
    cached = voice.provision_voice_models(user_root)
    assert voice.require_voice_checkpoint() == cached
    assert ModelRegistry.resolve_weight_path(voice.MODEL_NAME.lower()) == cached

    root = tmp_path / "explicit"
    monkeypatch.setenv("AUTODATA_VOICE_MODEL_DIR", str(root))
    with pytest.raises(RuntimeError, match="Missing"):
        voice.require_voice_checkpoint()
    assert not root.exists()
    assert voice.require_voice_checkpoint(user_root) == cached
    assert len(calls) == 2


@pytest.mark.parametrize("bad_file", ["last_best_checkpoint.pt", "last_best_checkpoint"])
def test_same_size_corruption_is_rejected_by_runtime_and_registry(release, tmp_path, monkeypatch, bad_file):
    _, calls = release
    monkeypatch.setenv("AUTODATA_VOICE_MODEL_DIR", str(tmp_path))
    weight = voice.provision_voice_models()
    path = weight.with_name(bad_file)
    data = path.read_bytes()
    path.write_bytes(bytes([data[0] ^ 1]) + data[1:])
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        voice.require_voice_checkpoint()
    assert ModelRegistry.resolve_tier(voice.MODEL_NAME) is ExecutionTier.UNAVAILABLE
    assert len(calls) == 2


@pytest.mark.parametrize("failure", ["truncated", "corrupt", "oversize", "offline"])
def test_failed_download_never_overwrites_stored_files(release, tmp_path, monkeypatch, failure):
    files, _ = release
    weight = voice.provision_voice_models(tmp_path)
    other = weight.parent / "user-owned.pt"
    other.write_bytes(b"untouched")
    if failure == "offline":
        def fetch(*args, **kwargs):
            raise OSError("network unavailable")
        monkeypatch.setattr(voice, "urlopen", fetch)
    else:
        correct = files[voice.CHECKPOINT]
        files[voice.CHECKPOINT] = {"truncated": b"", "corrupt": b"x" * len(correct), "oversize": correct + b"x"}[failure]
    with pytest.raises(RuntimeError, match="Failed to provision"):
        voice.provision_voice_models(tmp_path, force=True)
    assert voice.require_voice_checkpoint(tmp_path) == weight
    assert other.read_bytes() == b"untouched"
    assert not list(weight.parent.glob("*.tmp"))


def test_cli_and_common_check_use_same_directory_without_downloading(release, monkeypatch, tmp_path, capsys):
    _, calls = release
    root = tmp_path / "explicit"
    monkeypatch.setenv("AUTODATA_VOICE_MODEL_DIR", str(root))
    args = ["setup_voice_models", "--model", "MossFormer2_SE_48K", "--model-dir", str(root)]
    monkeypatch.setattr(sys, "argv", [*args, "--check"])
    assert voice.main() == 1
    assert "Missing" in capsys.readouterr().err
    monkeypatch.setattr(sys, "argv", ["setup_models", "--voice", "--check"])
    assert setup_models.main() == 1 and calls == [] and not root.exists()
    monkeypatch.setattr(sys, "argv", args)
    assert voice.main() == 0
    monkeypatch.setattr(sys, "argv", [*args, "--check"])
    assert voice.main() == 0
    monkeypatch.setattr(sys, "argv", ["setup_models", "--voice", "--check"])
    assert setup_models.main() == 0
    assert "[VERIFIED] MossFormer2_SE_48K" in capsys.readouterr().out
    assert calls == [voice.CHECKPOINT, voice.SELECTOR]


def test_profiles_declare_the_published_runtime_and_paired_torch_builds():
    root = Path(__file__).resolve().parents[1]
    for profile, build in (("cpu", "cpu"), ("gpu", "cu130")):
        reqs = (root / f"requirements-{profile}.txt").read_text(encoding="utf-8")
        for requirement in ("clearvoice==0.1.2", f"torch==2.10.0+{build}", f"torchaudio==2.10.0+{build}", f"torchvision==0.25.0+{build}"):
            assert requirement in reqs
