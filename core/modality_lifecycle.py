"""Cross-modality RAM/VRAM lifecycle management.

Only one processing modality is active at a time.  Switching away from a
modality releases the heavy in-memory arrays it produced while keeping
lightweight metadata, exported file paths, and user configuration intact.
"""

from __future__ import annotations

import gc
from typing import MutableMapping


VALID_MODALITIES = ("tabular", "image", "voice", "video")

# Heavy buffers owned by each modality. Datasets, paths, metrics, and user
# configuration keys are intentionally absent because they must survive a
# modality switch.
MODALITY_BUFFER_KEYS: dict[str, tuple[str, ...]] = {
    "tabular": ("imputed_df", "anomaly_df", "cleaned_df"),
    "image": (
        "image_restored_bgr",
        "image_original_bgr",
        "image_batch_buffers",
    ),
    "voice": ("voice_enhanced_audio", "voice_raw_audio"),
    "video": ("video_custom_preview_frame",),
}


def release_cuda_workspace() -> None:
    """Return unused host memory and CUDA arenas to the OS.

    PyTorch and ONNX Runtime keep allocator arenas alive after inference.
    Collecting garbage first lets those arenas be released in one pass so the
    next modality does not start with a starved GPU.  Safe when torch or CUDA
    is unavailable.
    """
    gc.collect()
    try:
        import torch  # type: ignore
    except Exception:
        return
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def switch_active_modality(
    new_modality: str,
    session_state: MutableMapping,
) -> dict:
    """Activate *new_modality* and release inactive modalities' heavy buffers.

    Parameters
    ----------
    new_modality : str
        One of ``"tabular"``, ``"image"``, ``"voice"``, or ``"video"``.
    session_state : MutableMapping
        Streamlit ``session_state`` or any dict-like state object.

    Returns
    -------
    dict
        ``{"previous_modality", "active_modality", "released_keys"}``.
    """
    if new_modality not in VALID_MODALITIES:
        raise ValueError(
            f"Unsupported modality {new_modality!r}. "
            f"Expected one of {VALID_MODALITIES}."
        )

    previous_modality = session_state.get("active_modality")
    released_keys: list[str] = []
    released_voice_model = False

    if previous_modality != new_modality:
        for modality, keys in MODALITY_BUFFER_KEYS.items():
            if modality == new_modality:
                continue
            for key in keys:
                if key in session_state:
                    try:
                        del session_state[key]
                    except (KeyError, TypeError):
                        session_state.pop(key, None)
                    released_keys.append(key)

        if previous_modality == "voice":
            # Clear any host-side ClearVoice reference before reclaiming arenas.
            try:
                from modules.voice.enhancer_sota import release_cached_model

                release_cached_model()
                released_voice_model = True
            except Exception:
                released_voice_model = False

        release_cuda_workspace()

    session_state["active_modality"] = new_modality

    return {
        "previous_modality": previous_modality,
        "active_modality": new_modality,
        "released_keys": released_keys,
        "released_voice_model": released_voice_model,
    }
