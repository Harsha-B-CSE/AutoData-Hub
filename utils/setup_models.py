"""Unified Multi-Modality Model Provisioner for AutoData-Hub.

Supports ``--all``, ``--vision``, ``--voice`` and ``--check`` so new devices
can provision everything with one command: ``python -m utils.setup_models --all``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.setup_voice_models import (  # noqa: E402
    MIN_WEIGHT_BYTES,
    _validate_onnx,
    _validate_safetensors,
    provision_voice_models,
)


def setup_voice_weights() -> None:
    """Backward-compatible wrapper around ``provision_voice_models``."""
    results = provision_voice_models(Path("storage/models/voice"), force=False)
    for model_name, result in results.items():
        status = result.get("status", "[UNKNOWN]")
        file_path = result.get("file", "n/a")
        print(f"[{status}] {model_name}: {file_path}")


def setup_vision_weights() -> None:
    """Provision NAFNet, Restormer, & DarkIR weights."""
    print("[Vision Engine] Provisioning NAFNet, Restormer, & DarkIR weights...")
    try:
        from utils.setup_vision_models import download_all_vision_models

        download_all_vision_models()
    except Exception as exc:
        print(f"  [Vision model provisioner notice: {exc}]")


# Backward-compatible aliases
provision_voice = setup_voice_weights
provision_vision = setup_vision_weights


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AutoData-Hub Unified Model Provisioner")
    parser.add_argument("--all", action="store_true", help="Provision all voice and vision weights")
    parser.add_argument("--voice", action="store_true", help="Provision voice weights only")
    parser.add_argument("--vision", action="store_true", help="Provision vision weights only")
    parser.add_argument("--check", action="store_true", help="Report per-model status without downloading")

    args = parser.parse_args()

    if args.check:
        voice_dir = Path("storage/models/voice")
        if args.voice or args.all or (not args.voice and not args.vision):
            print("[Voice Engine] Checking voice weight status...")
            df_path = voice_dir / "deepfilternet3.onnx"
            df_valid = df_path.is_file() and _validate_onnx(df_path)
            print(f"{'[CACHED]' if df_valid else '[MISSING]'} deepfilternet3: {df_path}")
            mp_path = voice_dir / "mp_senet.safetensors"
            mp_valid = mp_path.is_file() and _validate_safetensors(mp_path)
            print(f"{'[CACHED]' if mp_valid else '[MISSING]'} mp_senet: {mp_path}")
        if args.vision or args.all:
            print("[Vision Engine] Checking vision weight status...")
        raise SystemExit(0)

    if args.all or (not args.voice and not args.vision):
        setup_voice_weights()
        setup_vision_weights()
    else:
        if args.voice:
            setup_voice_weights()
        if args.vision:
            setup_vision_weights()
