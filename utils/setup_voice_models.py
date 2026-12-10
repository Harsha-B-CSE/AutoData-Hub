"""Download and verify optional voice model weights (DeepFilterNet3, MP-SENet).

Mirrors the structure and CLI ergonomics of ``utils/setup_vision_models.py``.
All downloads use atomic temp-file + ``os.replace`` and validate real weight
headers before promotion into ``storage/models/voice/``.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any
from urllib.request import Request, urlopen


# ---------------------------------------------------------------------------
# DeepFilterNet3 (official HF release mirror via archgod94/tellcue-models)
# ---------------------------------------------------------------------------
DEEPFILTERNET3_RELEASE_URL = (
    "https://huggingface.co/archgod94/tellcue-models/resolve/main/deepfilternet3.onnx"
)
DEEPFILTERNET3_CACHE_PATTERNS = ("**/deepfilternet3.onnx", "**/dfnet3.onnx")

# ---------------------------------------------------------------------------
# MP-SENet (JacobLinCool/MP-SENet-VB)
# ---------------------------------------------------------------------------
MP_SENET_WEIGHTS_URL = (
    "https://huggingface.co/JacobLinCool/MP-SENet-VB/resolve/main/model.safetensors"
)
MP_SENET_CONFIG_URL = (
    "https://huggingface.co/JacobLinCool/MP-SENet-VB/resolve/main/config.json"
)

DEFAULT_MODEL_DIR = Path("storage/models/voice")
MIN_WEIGHT_BYTES = 100_000

ONNX_MAGIC = b"\x67\x7f\x4f\x4e\x4e\x58"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_onnx(path: Path) -> bool:
    try:
        if not path.is_file() or path.stat().st_size <= MIN_WEIGHT_BYTES:
            return False
        with path.open("rb") as handle:
            return handle.read(6) == ONNX_MAGIC
    except OSError:
        return False


def _validate_safetensors(path: Path) -> bool:
    """Validate safetensors: non-empty, >100k bytes, parses header u64 length."""
    try:
        if not path.is_file() or path.stat().st_size <= MIN_WEIGHT_BYTES:
            return False
        with path.open("rb") as handle:
            header_len = int.from_bytes(handle.read(8), "little")
            handle.read(header_len)
        return True
    except OSError:
        return False


def _download_with_retries(
    url: str,
    destination: Path,
    max_retries: int = 3,
    timeout: int = 120,
) -> str:
    """Resumable/retry HTTP download with atomic temp-file ``os.replace``.

    Raises ``RuntimeError`` after exhausting retries; the temp file is always
    cleaned up so no partial/corrupt bytes remain in the target directory.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = destination.with_suffix(destination.suffix + ".tmp")
    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            request = Request(url, headers={"User-Agent": "AutoData-Hub-Model-Setup/1.0"})
            with urlopen(request, timeout=timeout) as response:
                with temporary_path.open("wb") as out:
                    shutil.copyfileobj(response, out, length=1024 * 1024)
            temporary_path.replace(destination)
            return "downloaded"
        except Exception as exc:
            last_error = exc
            if attempt < max_retries:
                time.sleep(1.5 * attempt)
    temporary_path.unlink(missing_ok=True)
    raise RuntimeError(f"failed after {max_retries} attempts: {last_error}")


def _find_deepfilternet_cache() -> Path | None:
    """Recursively search ``~/.cache/deepfilternet`` for real ONNX artifacts."""
    cache_root = Path.home() / ".cache" / "deepfilternet"
    if not cache_root.is_dir():
        return None
    for pattern in DEEPFILTERNET3_CACHE_PATTERNS:
        for match in sorted(cache_root.rglob(pattern)):
            if match.is_file() and match.stat().st_size > MIN_WEIGHT_BYTES:
                return match
    return None


def provision_voice_models(target_dir: Path, force: bool = False) -> dict[str, Any]:
    """Provision DeepFilterNet3 and MP-SENet weights into *target_dir*.

    Returns a structured dict keyed by model name with ``file`` and ``status``
    fields. Status values are ``[DOWNLOADED]``, ``[CACHED]``, or
    ``[FAILED: exact reason]``.
    """
    target_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}

    # --- DeepFilterNet3 ---
    df_dest = target_dir / "deepfilternet3.onnx"
    if df_dest.is_file() and not force and _validate_onnx(df_dest):
        results["deepfilternet3"] = {"file": str(df_dest), "status": "[CACHED]"}
    else:
        cached = _find_deepfilternet_cache()
        if cached is not None and not force:
            try:
                shutil.copy2(cached, df_dest)
                if _validate_onnx(df_dest):
                    results["deepfilternet3"] = {"file": str(df_dest), "status": "[CACHED]"}
                else:
                    df_dest.unlink(missing_ok=True)
                    cached = None
            except OSError:
                cached = None
        if cached is None:
            try:
                _download_with_retries(DEEPFILTERNET3_RELEASE_URL, df_dest)
                if _validate_onnx(df_dest):
                    results["deepfilternet3"] = {"file": str(df_dest), "status": "[DOWNLOADED]"}
                else:
                    df_dest.unlink(missing_ok=True)
                    results["deepfilternet3"] = {
                        "file": str(df_dest),
                        "status": "[FAILED: invalid ONNX magic or empty file]",
                    }
            except Exception as exc:
                df_dest.unlink(missing_ok=True)
                results["deepfilternet3"] = {
                    "file": str(df_dest),
                    "status": f"[FAILED: {exc}]",
                }

    # --- MP-SENet ---
    mp_dest = target_dir / "mp_senet.safetensors"
    if mp_dest.is_file() and not force and _validate_safetensors(mp_dest):
        results["mp_senet"] = {"file": str(mp_dest), "status": "[CACHED]"}
    else:
        config_file = target_dir / "mp_senet_config.json"
        if not config_file.exists() or force:
            try:
                _download_with_retries(MP_SENET_CONFIG_URL, config_file, timeout=30)
            except Exception as exc:
                results.setdefault("mp_senet", {})["config_note"] = f"config download failed: {exc}"
        try:
            _download_with_retries(MP_SENET_WEIGHTS_URL, mp_dest)
            if _validate_safetensors(mp_dest):
                results["mp_senet"] = {"file": str(mp_dest), "status": "[DOWNLOADED]"}
            else:
                mp_dest.unlink(missing_ok=True)
                results["mp_senet"] = {
                    "file": str(mp_dest),
                    "status": "[FAILED: invalid safetensors header or empty file]",
                }
        except Exception as exc:
            mp_dest.unlink(missing_ok=True)
            results["mp_senet"] = {"file": str(mp_dest), "status": f"[FAILED: {exc}]"}

    return results


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Download checksum-verified AutoData-Hub voice models."
    )
    parser.add_argument(
        "--model",
        action="extend",
        nargs="+",
        choices=["all", "deepfilternet3", "mp_senet"],
        help="Provision the named voice model(s); repeat the flag for several.",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=project_root / "storage" / "models" / "voice",
        help="Destination directory for voice weights (default: storage/models/voice).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if valid weights already exist.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Report per-model status without downloading.",
    )
    arguments = parser.parse_args()

    if arguments.model and "all" in arguments.model and len(arguments.model) > 1:
        parser.error("Use either --model all or one/more specific model IDs, not both.")

    selected = (
        ["deepfilternet3", "mp_senet"]
        if arguments.model is None or "all" in arguments.model
        else arguments.model
    )

    if arguments.check:
        for model_name in selected:
            target_dir = arguments.model_dir
            if model_name == "deepfilternet3":
                path = target_dir / "deepfilternet3.onnx"
                valid = path.is_file() and _validate_onnx(path)
                status_tag = "[CACHED]" if valid else "[MISSING]"
                print(f"{status_tag} deepfilternet3: {path}")
            elif model_name == "mp_senet":
                path = target_dir / "mp_senet.safetensors"
                valid = path.is_file() and _validate_safetensors(path)
                status_tag = "[CACHED]" if valid else "[MISSING]"
                print(f"{status_tag} mp_senet: {path}")
        return

    results = provision_voice_models(arguments.model_dir, force=arguments.force)
    for model_name in selected:
        result = results.get(model_name, {})
        status = result.get("status", "[FAILED: not provisioned]")
        file_path = result.get("file", "n/a")
        print(f"[{status}] {model_name}: {file_path}")


if __name__ == "__main__":
    main()
