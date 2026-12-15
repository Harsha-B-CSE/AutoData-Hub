"""One offline ClearVoice engine. The model and its CUDA allocator live in a worker."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading

import numpy as np


MODEL_NAME = "MossFormer2_SE_48K"
SAMPLE_RATE = 48_000
CHUNK_SAMPLES = 15 * SAMPLE_RATE
OVERLAP_SAMPLES = SAMPLE_RATE // 2
_SMALL_GPU = 4 * 1024**3
# Leave room below 2.2 GB for the CUDA context and non-PyTorch allocations.
_ALLOCATOR_LIMIT = 1_600_000_000
_WORKER_LOCK = threading.Lock()
# Host-process references to a cached engine/model. Inference itself runs in a
# private worker, but tests and desktop integrations may stash a reference here.
_MODEL_CACHE: dict[str, object] = {}


def release_cached_model() -> None:
    """Drop cached MossFormer2 references so a modality switch can reclaim VRAM."""
    _MODEL_CACHE.clear()


# Backwards-friendly alias for callers that spell the action differently.
clear_model_cache = release_cached_model


class VoiceEnhancementError(RuntimeError):
    """The requested model could not produce a verified enhanced waveform."""


def resolve_execution_device() -> dict:
    import torch

    if torch.cuda.is_available():
        index = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(index)
        return {"device": "cuda", "device_name": props.name, "vram_total_bytes": props.total_memory}
    return {"device": "cpu", "device_name": "CPU", "vram_total_bytes": 0}


def _chunk_size(context: dict) -> int:
    if context["device"] == "cuda" and context["vram_total_bytes"] <= _SMALL_GPU:
        return min(4 * SAMPLE_RATE, CHUNK_SAMPLES)
    return CHUNK_SAMPLES


def _safe_load_model(device: str):
    """Load MossFormer2 model with graceful CUDA DLL load failure handling."""
    import torch
    from clearvoice import ClearVoice

    # 0.1.2 otherwise attempts an implicit Hub download and can return an
    # uninitialized model. The parent verifies the digest before starting us.
    directory = Path("checkpoints") / MODEL_NAME
    marker = directory / "last_best_checkpoint"
    weight = directory / "last_best_checkpoint.pt"
    if marker.read_text(encoding="ascii").strip() != weight.name or not weight.is_file():
        raise VoiceEnhancementError(f"{MODEL_NAME} checkpoint is unavailable.")

    try:
        engine = ClearVoice(task="speech_enhancement", model_names=[MODEL_NAME])
    except (OSError, RuntimeError, MemoryError) as exc:
        # Handle WinError 1455 (paging file too small) and other CUDA DLL load failures
        exc_str = str(exc).lower()
        if "winerror 1455" in exc_str or "paging file" in exc_str or "cublas" in exc_str:
            import gc
            gc.collect()
            if device == "cuda":
                # Retry on CPU
                torch.cuda.empty_cache()
                engine = ClearVoice(task="speech_enhancement", model_names=[MODEL_NAME])
                device = "cpu"  # Update device to reflect actual placement
            else:
                raise
        else:
            raise

    network = engine.models[0]
    if network.name != MODEL_NAME or next(network.model.parameters()).device.type != device:
        raise VoiceEnhancementError(f"{MODEL_NAME} did not initialize on {device}.")
    if not marker.is_file() or not weight.is_file():
        raise VoiceEnhancementError(f"{MODEL_NAME} checkpoint disappeared during loading.")

    def infer(chunk: np.ndarray) -> np.ndarray:
        # Array mode takes a normalized (batch, time) NumPy array. Complete the
        # last 384-sample hop so the model's 1920-sample analysis window covers it.
        length = len(chunk)
        padded = max(SAMPLE_RATE // 2, length)
        padded += -padded % 384
        batch = np.pad(chunk, (0, padded - length))[None, :]
        with torch.inference_mode():
            result = engine(batch)
        if not isinstance(result, np.ndarray) or result.shape != batch.shape:
            raise VoiceEnhancementError(f"{MODEL_NAME} returned an invalid batch shape.")
        return result[0, :length]

    return infer


def _load_model(device: str):
    """Backwards-compatible wrapper that delegates to _safe_load_model."""
    return _safe_load_model(device)


def _enhance_chunks(audio: np.ndarray) -> tuple[np.ndarray, dict]:
    if audio.ndim not in (1, 2) or not audio.size or not np.isfinite(audio).all():
        raise VoiceEnhancementError("Expected non-empty, finite 48 kHz audio.")
    samples = audio[:, None] if audio.ndim == 1 else audio
    try:
        info = resolve_execution_device()
        cuda = info["device"] == "cuda"
        if cuda:
            import torch

            # ClearVoice selects a device in its constructor. Enforce the cap
            # before allocation, including on another visible 4 GB adapter.
            for index in range(torch.cuda.device_count()):
                total = torch.cuda.get_device_properties(index).total_memory
                if total <= _SMALL_GPU:
                    torch.cuda.set_per_process_memory_fraction(_ALLOCATOR_LIMIT / total, index)
            torch.backends.cudnn.benchmark = False
        model = _load_model(info["device"])
        if cuda:
            info = resolve_execution_device()
    except (OSError, RuntimeError, MemoryError) as exc:
        # Handle WinError 1455 (paging file too small) and other CUDA DLL load failures
        exc_str = str(exc).lower()
        if "winerror 1455" in exc_str or "paging file" in exc_str or "cublas" in exc_str:
            import gc
            gc.collect()
            # Fall back to CPU
            info = {"device": "cpu", "device_name": "CPU", "vram_total_bytes": 0}
            model = _load_model("cpu")
            cuda = False
        else:
            raise VoiceEnhancementError(f"Cannot load {MODEL_NAME}: {exc}") from exc
    except Exception as exc:
        raise VoiceEnhancementError(f"Cannot load {MODEL_NAME}: {exc}") from exc

    width = _chunk_size(info)
    overlap = OVERLAP_SAMPLES
    fade = np.linspace(0, 1, overlap, dtype=np.float32)
    output = np.empty(samples.shape, dtype=np.float32)
    calls = 0
    for channel in range(samples.shape[1]):
        start = 0
        while True:
            end = min(start + width, len(samples))
            chunk = np.ascontiguousarray(samples[start:end, channel], dtype=np.float32)
            try:
                part = np.asarray(model(chunk))
            except Exception as exc:
                if not (cuda and isinstance(exc, torch.cuda.OutOfMemoryError) and len(chunk) > SAMPLE_RATE):
                    raise VoiceEnhancementError(f"{MODEL_NAME} inference failed at frame {start}: {exc}") from exc
            else:
                if (part.shape != chunk.shape or part.dtype.kind != "f" or not np.isfinite(part).all()):
                    raise VoiceEnhancementError(f"{MODEL_NAME} returned invalid audio at frame {start}.")
                n = overlap if start else 0
                if n:
                    output[start:start + n, channel] *= 1 - fade
                    output[start:start + n, channel] += part[:n] * fade
                output[start + n:end, channel] = part[n:]
                calls += 1
                if end == len(samples):
                    break
                start = end - overlap
                continue
            # Retry the same window on the same GPU, outside the exception's
            # lifetime. Never substitute a different processor or partial output.
            width = max(SAMPLE_RATE, len(chunk) // 2)
            torch.cuda.empty_cache()

    info.update(model=MODEL_NAME, backend="clearvoice", chunk_samples=width,
                overlap_samples=overlap, chunks_processed=calls,
                cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved() if cuda else 0,
                cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated() if cuda else 0)
    return (output[:, 0] if audio.ndim == 1 else output), info


def enhance_waveform(audio_48k: np.ndarray) -> tuple[np.ndarray, dict]:
    """Enhance mono or frames-by-channels audio; no downloads or DSP fallback."""
    from utils.setup_voice_models import require_voice_checkpoint

    try:
        checkpoint = require_voice_checkpoint()
        python = Path(os.environ.get("AUTODATA_VOICE_PYTHON") or sys.executable)
        if not python.is_absolute() or not python.is_file():
            raise ValueError("AUTODATA_VOICE_PYTHON must identify an absolute Python executable.")
        # A private worker isolates ClearVoice's relative checkpoint path, device
        # selection, warning filters and allocator limits from other modalities.
        with _WORKER_LOCK, tempfile.TemporaryDirectory(prefix="autodata-speech-") as scratch:
            work = Path(scratch)
            np.save(work / "input.npy", audio_48k, allow_pickle=False)
            run = subprocess.run(
                [str(python), "-I", "-B", str(Path(__file__).resolve()), str(work)],
                cwd=checkpoint.parents[2], env={**os.environ, "HF_HUB_OFFLINE": "1"},
                capture_output=True, text=True, errors="replace", timeout=7200,
            )
            if run.returncode:
                detail = run.stderr.strip().splitlines()
                raise VoiceEnhancementError(detail[-1] if detail else f"Worker exited with code {run.returncode}.")
            output = np.load(work / "output.npy", allow_pickle=False)
            info = json.loads((work / "metrics.json").read_text(encoding="utf-8"))
        return output, info
    except Exception as exc:
        raise VoiceEnhancementError(f"{MODEL_NAME} enhancement failed: {exc}") from exc


if __name__ == "__main__":
    work = Path(sys.argv[1])
    audio = np.load(work / "input.npy", mmap_mode="r", allow_pickle=False)
    enhanced, metrics = _enhance_chunks(audio)
    np.save(work / "output.npy", enhanced, allow_pickle=False)
    (work / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
