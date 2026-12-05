"""Unified Multi-Modality Model Provisioner for AutoData-Hub."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


DEEPFILTERNET3_ONNX_URL = (
    "https://huggingface.co/archgod94/tellcue-models/resolve/main/deepfilternet3.onnx"
)
MP_SENET_WEIGHTS_URL = (
    "https://huggingface.co/JacobLinCool/MP-SENet-VB/resolve/main/model.safetensors"
)
MP_SENET_CONFIG_URL = (
    "https://huggingface.co/JacobLinCool/MP-SENet-VB/resolve/main/config.json"
)


def setup_voice_weights() -> None:
    """Provision DeepFilterNet3 & MP-SENet weights into storage/models/voice/."""
    print("🎙️ [Voice Engine] Provisioning DeepFilterNet3 & MP-SENet weights...")
    target_dir = Path("storage/models/voice")
    target_dir.mkdir(parents=True, exist_ok=True)
    dest = target_dir / "deepfilternet3.onnx"

    if dest.is_file() and dest.stat().st_size > 100_000:
        print(f"  ✅ Verified existing DeepFilterNet3 ONNX -> {dest}")
    else:
        candidates = [
            _PROJECT_ROOT / "models" / "voice" / "deepfilternet3.onnx",
            Path.home() / ".cache" / "deepfilternet" / "deepfilternet3.onnx",
        ]
        found = next((p for p in candidates if p.is_file() and p.stat().st_size > 100_000), None)
        if found is not None:
            shutil.copy(found, dest)
            print(f"  ✅ Synced existing DeepFilterNet3 ONNX -> {dest}")
        else:
            try:
                from urllib.request import Request, urlopen

                req = Request(
                    DEEPFILTERNET3_ONNX_URL,
                    headers={"User-Agent": "AutoData-Hub-Model-Setup/1.0"},
                )
                with urlopen(req, timeout=120) as resp, dest.open("wb") as out:
                    shutil.copyfileobj(resp, out, length=1024 * 1024)
                print(f"  ✅ Downloaded DeepFilterNet3 ONNX -> {dest}")
            except Exception as exc:
                dest.unlink(missing_ok=True)
                print(
                    f"  ⚠️ Could not download DeepFilterNet3 ONNX ({exc}); "
                    "Voice Engine will use Tier-1 STFT Spectral Gating fallback."
                )

    mpsenet_file = target_dir / "mp_senet.safetensors"
    # Remove old stub onnx if present (26 bytes = placeholder)
    old_stub = target_dir / "mp_senet.onnx"
    if old_stub.is_file() and old_stub.stat().st_size < 1000:
        old_stub.unlink()
        print(f"  🗑️  Removed stub mp_senet.onnx")

    if mpsenet_file.is_file() and mpsenet_file.stat().st_size > 100_000:
        print(f"  ✅ Verified existing MP-SENet safetensors -> {mpsenet_file}")
    else:
        try:
            from urllib.request import Request, urlopen

            # Also fetch config.json alongside weights
            config_file = target_dir / "mp_senet_config.json"
            if not config_file.exists():
                req_cfg = Request(
                    MP_SENET_CONFIG_URL,
                    headers={"User-Agent": "AutoData-Hub-Model-Setup/1.0"},
                )
                with urlopen(req_cfg, timeout=30) as resp, config_file.open("wb") as out:
                    shutil.copyfileobj(resp, out)
                print(f"  ✅ Downloaded MP-SENet config -> {config_file}")

            req = Request(
                MP_SENET_WEIGHTS_URL,
                headers={"User-Agent": "AutoData-Hub-Model-Setup/1.0"},
            )
            tmp_file = mpsenet_file.with_suffix(".tmp")
            with urlopen(req, timeout=180) as resp, tmp_file.open("wb") as out:
                shutil.copyfileobj(resp, out, length=1024 * 1024)
            tmp_file.rename(mpsenet_file)
            print(f"  ✅ Downloaded MP-SENet safetensors -> {mpsenet_file}")
        except Exception as exc:
            if 'tmp_file' in dir() and tmp_file.exists():
                tmp_file.unlink(missing_ok=True)
            print(
                f"  ⚠️ Could not download MP-SENet weights ({exc}); "
                "Bandwidth Extension will use Tier-1 harmonic fallback."
            )


def setup_vision_weights() -> None:
    """Provision NAFNet, Restormer, & DarkIR weights."""
    print("🖼️ [Vision Engine] Provisioning NAFNet, Restormer, & DarkIR weights...")
    try:
        from utils.setup_vision_models import download_all_vision_models

        download_all_vision_models()
    except Exception as exc:
        print(f"  ⚠️ Vision model provisioner notice: {exc}")


# Backward-compatible aliases
provision_voice = setup_voice_weights
provision_vision = setup_vision_weights


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AutoData-Hub Unified Model Provisioner")
    parser.add_argument("--all", action="store_true", help="Provision all voice and vision weights")
    parser.add_argument("--voice", action="store_true", help="Provision voice weights only")
    parser.add_argument("--vision", action="store_true", help="Provision vision weights only")

    args = parser.parse_args()

    if args.all or (not args.voice and not args.vision):
        setup_voice_weights()
        setup_vision_weights()
    else:
        if args.voice:
            setup_voice_weights()
        if args.vision:
            setup_vision_weights()
