"""Provision the pinned ClearVoice checkpoint, or verify it locally without fetching."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import sys
import tempfile
from urllib.request import Request, urlopen


MODEL_NAME = "MossFormer2_SE_48K"
REPOSITORY = f"alibabasglab/{MODEL_NAME}"
REVISION = "eff8c97925c8bec812af707814b3e5d777fd4503"
CHECKPOINT = "last_best_checkpoint.pt"
SELECTOR = "last_best_checkpoint"
# Published LFS object and the exact upstream selector ("last_best_checkpoint.pt\n").
MODEL_FILES = {
    CHECKPOINT: (221_552_019, "03692b9f773bbd6bb43b9c5a41f96b1e28affd66e13796b7bec66ad3d8b227c6"),
    SELECTOR: (24, "315744c841441f8831cb2f896e06102b4d864776bf272febaa30c639c903e1c0"),
}
CHECKPOINT_DIR = Path("checkpoints") / MODEL_NAME  # Relative to the isolated ClearVoice worker cwd.
DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[1] / "storage" / "models" / "voice"
USER_CACHE_DIR = Path(".cache") / "autodata_hub" / "voice"
SETUP_COMMAND = "python -m utils.setup_voice_models"


def _configured_root(model_dir: str | Path | None) -> Path | None:
    value = model_dir or os.getenv("AUTODATA_VOICE_MODEL_DIR") or os.getenv("AUTODATA_VOICE_MODELS_DIR")
    return Path(value).expanduser().resolve() if value else None


def _verify_file(path: Path) -> None:
    size, digest = MODEL_FILES[path.name]
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}")
    if path.stat().st_size != size:
        raise ValueError(f"Wrong size for {path}: expected {size} bytes")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for {path}")


def require_voice_checkpoint(model_dir: str | Path | None = None) -> Path:
    """Return a verified .pt path in ClearVoice's cwd layout; never download or create files."""
    configured = _configured_root(model_dir)
    roots = (configured,) if configured else (DEFAULT_MODEL_DIR, Path.home() / USER_CACHE_DIR)
    errors = []
    for root in roots:
        directory = root / CHECKPOINT_DIR
        try:
            # Never follow a path from an untrusted selector or accept a marker alone.
            _verify_file(directory / SELECTOR)
            _verify_file(directory / CHECKPOINT)
            return directory / CHECKPOINT
        except (OSError, ValueError) as exc:
            errors.append(str(exc))
    raise RuntimeError(f"{MODEL_NAME} unavailable: {'; '.join(errors)}. Run `{SETUP_COMMAND}`.")


def provision_voice_models(model_dir: str | Path | None = None, force: bool = False) -> Path:
    """Download only the official revision, validate before replacement, and return the .pt path."""
    root = _configured_root(model_dir) or DEFAULT_MODEL_DIR
    directory = root / CHECKPOINT_DIR
    directory.mkdir(parents=True, exist_ok=True)
    for filename, (size, expected_hash) in MODEL_FILES.items():
        destination = directory / filename
        if not force:
            try:
                _verify_file(destination)
                continue
            except (FileNotFoundError, ValueError):
                pass

        url = f"https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/{filename}"
        request = Request(url, headers={"User-Agent": "AutoData-Hub-Model-Setup/1.0"})
        temporary_path = None
        try:
            digest = hashlib.sha256()
            written = 0
            with tempfile.NamedTemporaryFile(dir=directory, prefix=f"{filename}.", suffix=".tmp", delete=False) as out:
                temporary_path = Path(out.name)
                with urlopen(request, timeout=120) as response:
                    while chunk := response.read(1024 * 1024):
                        written += len(chunk)
                        if written > size:
                            raise ValueError(f"Download exceeds the pinned size for {filename}")
                        out.write(chunk)
                        digest.update(chunk)
            if written != size or digest.hexdigest() != expected_hash:
                raise ValueError(f"Size or SHA-256 mismatch for {filename}")
            temporary_path.replace(destination)
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"Failed to provision {MODEL_NAME} from {url}: {exc}") from exc
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
    return directory / CHECKPOINT


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=str.lower, choices=["all", MODEL_NAME.lower()], default="all")
    parser.add_argument("--model-dir", type=Path, help="Root for checkpoints/ (default: AUTODATA_VOICE_MODEL_DIR or storage/models/voice).")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Validate locally without downloading; exit 1 if unavailable.")
    mode.add_argument("--force", action="store_true", help="Re-download even valid files.")
    args = parser.parse_args()
    try:
        path = require_voice_checkpoint(args.model_dir) if args.check else provision_voice_models(args.model_dir, args.force)
    except (OSError, RuntimeError) as exc:
        print(f"[FAILED] {exc}", file=sys.stderr)
        return 1
    print(f"[VERIFIED] {MODEL_NAME}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
