"""Dual-Path Cache & Unified Model Registry for AutoData-Hub.

Acts as the single source of truth for neural assets across workspace storage
(``storage/models/<modality>/``) and OS user environment caches (``~/.cache/``),
enforcing deterministic graceful degradation to classical fallback tiers.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import os
from pathlib import Path
from typing import Dict


class ExecutionTier(Enum):
    """Execution tier resolved for a requested neural model key."""

    SOTA_NEURAL = "sota_neural"
    CLASSICAL_FALLBACK = "classical_fallback"


@dataclass(frozen=True)
class ModelMeta:
    """Metadata describing a registered neural model asset."""

    name: str
    modality: str  # "voice", "vision", "video"
    local_path: Path
    user_cache_dir: Path
    pkg_name: str
    description: str

    @property
    def weight_path(self) -> Path:
        """Backward-compatible alias for ``local_path``."""
        return self.local_path

    @property
    def required_pkg(self) -> str:
        """Backward-compatible alias for ``pkg_name``."""
        return self.pkg_name


class ModelRegistry:
    """Single source of truth for neural model weights and dual-path tier lookup."""

    BASE_DIR = Path("storage/models")
    USER_HOME = Path.home() / ".cache"

    REGISTRY: Dict[str, ModelMeta] = {
        # Voice Engines
        "deepfilternet3": ModelMeta(
            name="DeepFilterNet3",
            modality="voice",
            local_path=BASE_DIR / "voice" / "deepfilternet3.onnx",
            user_cache_dir=USER_HOME / "deepfilternet",
            pkg_name="df",
            description="ERB Complex Speech Denoising",
        ),
        "mp_senet": ModelMeta(
            name="MP-SENet",
            modality="voice",
            local_path=BASE_DIR / "voice" / "mp_senet.safetensors",
            user_cache_dir=USER_HOME / "torch" / "hub" / "checkpoints",
            pkg_name="safetensors",
            description="Phase-Aligned 48kHz Bandwidth Extension",
        ),
        # Computer Vision Engines
        "nafnet": ModelMeta(
            name="NAFNet",
            modality="vision",
            local_path=BASE_DIR / "vision" / "nafnet.onnx",
            user_cache_dir=USER_HOME / "autodata_hub" / "vision",
            pkg_name="onnxruntime",
            description="Nonlinear Activation-Free Image Restoration",
        ),
        "restormer": ModelMeta(
            name="Restormer",
            modality="vision",
            local_path=BASE_DIR / "vision" / "restormer.onnx",
            user_cache_dir=USER_HOME / "autodata_hub" / "vision",
            pkg_name="onnxruntime",
            description="Efficient Transformer for High-Res Deblurring/Denoising",
        ),
        "darkir": ModelMeta(
            name="DarkIR",
            modality="vision",
            local_path=BASE_DIR / "vision" / "darkir.onnx",
            user_cache_dir=USER_HOME / "autodata_hub" / "vision",
            pkg_name="onnxruntime",
            description="Fourier-Spatial Low-Light & Motion Restoration",
        ),
        "real-esrgan": ModelMeta(
            name="Real-ESRGAN",
            modality="video",
            local_path=BASE_DIR / "vision" / "real_esrgan_x4.onnx",
            user_cache_dir=USER_HOME / "autodata_hub" / "vision",
            pkg_name="onnxruntime",
            description="4x Super-Resolution Upscaling",
        ),
    }

    # Alias for callers referencing ModelRegistry.MODELS
    MODELS: Dict[str, ModelMeta] = REGISTRY

    @classmethod
    def resolve_tier(cls, model_key: str) -> ExecutionTier:
        """Dual-Path Lookup Strategy.

        1. Checks project workspace storage (``storage/models/<modality>/``)
        2. Checks OS environment cache directory (``~/.cache/``)
        Returns ``ExecutionTier.SOTA_NEURAL`` if weights exist in either location,
        otherwise gracefully returns ``ExecutionTier.CLASSICAL_FALLBACK``.
        """
        meta = cls.REGISTRY.get(str(model_key).lower())
        if not meta:
            return ExecutionTier.CLASSICAL_FALLBACK

        # Path 1: Local Project Workspace Storage
        if meta.local_path.exists() and meta.local_path.stat().st_size > 0:
            return ExecutionTier.SOTA_NEURAL

        # Path 2: Runtime modality directories (models/image_restoration or models/voice)
        project_root = Path(__file__).resolve().parents[1]
        if meta.modality in ("vision", "video"):
            env_dir = os.getenv("AUTODATA_IMAGE_MODEL_DIR")
            runtime_dir = (
                Path(env_dir).expanduser().resolve()
                if env_dir
                else project_root / "models" / "image_restoration"
            )
            vision_candidates = [meta.local_path.name]
            if str(model_key).lower() == "darkir":
                vision_candidates.append("DarkIR_384.pt")
            for filename in vision_candidates:
                candidate = runtime_dir / filename
                if candidate.is_file() and candidate.stat().st_size > 0:
                    return ExecutionTier.SOTA_NEURAL
        elif meta.modality == "voice":
            env_dir = os.getenv("AUTODATA_VOICE_MODEL_DIR") or os.getenv("AUTODATA_VOICE_MODELS_DIR")
            runtime_dir = (
                Path(env_dir).expanduser().resolve()
                if env_dir
                else project_root / "models" / "voice"
            )
            candidate = runtime_dir / meta.local_path.name
            if candidate.is_file() and candidate.stat().st_size > 0:
                return ExecutionTier.SOTA_NEURAL

        # Path 3: OS User Environment Cache
        if meta.user_cache_dir.exists():
            cached_files = list(meta.user_cache_dir.glob("*"))
            if any(f.stat().st_size > 0 for f in cached_files if f.is_file()):
                return ExecutionTier.SOTA_NEURAL

        return ExecutionTier.CLASSICAL_FALLBACK

    @classmethod
    def get_meta(cls, model_key: str) -> ModelMeta | None:
        """Return registered ModelMeta for *model_key*, or None if unknown."""
        return cls.REGISTRY.get(str(model_key).lower())

    @classmethod
    def list_by_modality(cls, modality: str) -> Dict[str, ModelMeta]:
        """Return all registered models matching *modality*."""
        target = str(modality).lower()
        return {k: v for k, v in cls.REGISTRY.items() if v.modality == target}
