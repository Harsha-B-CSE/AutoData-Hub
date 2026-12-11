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

from utils import setup_vision_models as vision  # noqa: E402
from utils import setup_voice_models as voice  # noqa: E402


def setup_voice_weights(check: bool = False) -> None:
    path = voice.require_voice_checkpoint() if check else voice.provision_voice_models()
    print(f"[VERIFIED] {voice.MODEL_NAME}: {path}")


def setup_vision_weights(check: bool = False) -> None:
    if not check:
        for result in vision.download_all_vision_models():
            print(f"[{result['status']}] {result['model']}: {result['file']}")
        return

    model_dir = _PROJECT_ROOT / "models" / "image_restoration"
    unavailable = []
    for name in vision.DEFAULT_MODEL_IDS:
        for entry in vision.MODEL_FILES[name]:
            path = model_dir / entry["filename"]
            if not path.is_file() or vision.sha256_file(path) != entry["sha256"]:
                unavailable.append(str(path))
            else:
                print(f"[VERIFIED] {name}: {path}")
    if unavailable:
        raise RuntimeError(f"Missing or invalid vision assets: {', '.join(unavailable)}")


# Backward-compatible aliases
provision_voice = setup_voice_weights
provision_vision = setup_vision_weights


def main() -> int:
    parser = argparse.ArgumentParser(description="AutoData-Hub Unified Model Provisioner")
    parser.add_argument("--all", action="store_true", help="Provision all voice and vision weights")
    parser.add_argument("--voice", action="store_true", help="Provision voice weights only")
    parser.add_argument("--vision", action="store_true", help="Provision vision weights only")
    parser.add_argument("--check", action="store_true", help="Report per-model status without downloading")

    args = parser.parse_args()

    all_models = args.all or not (args.voice or args.vision)
    result = 0
    for selected, setup in ((all_models or args.voice, setup_voice_weights), (all_models or args.vision, setup_vision_weights)):
        if selected:
            try:
                setup(check=args.check)
            except (OSError, RuntimeError) as exc:
                print(f"[FAILED] {exc}", file=sys.stderr)
                result = 1
    return result


if __name__ == "__main__":
    raise SystemExit(main())
