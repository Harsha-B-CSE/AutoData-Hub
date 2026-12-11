"""Dual-Path Cache & Unified Model Registry for AutoData-Hub.

Acts as the single source of truth for neural assets across workspace storage
(``storage/models/<modality>/``) and OS user environment caches (``~/.cache/``),
reporting unavailable voice assets separately from classical image/video fallback.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import importlib.metadata as importlib_metadata
import os
from pathlib import Path
from typing import Any, Dict, Optional

from utils import setup_voice_models as voice_models


_INITIAL_HOME = Path.home()
_INITIAL_USER_CACHE = _INITIAL_HOME / ".cache"


class ExecutionTier(Enum):
    """Execution tier resolved for a requested neural model key."""

    SOTA_NEURAL = "sota_neural"
    CLASSICAL_FALLBACK = "classical_fallback"
    UNAVAILABLE = "unavailable"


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
        voice_models.MODEL_NAME.lower(): ModelMeta(
            name=voice_models.MODEL_NAME,
            modality="voice",
            local_path=BASE_DIR / "voice" / voice_models.CHECKPOINT_DIR / voice_models.CHECKPOINT,
            user_cache_dir=Path.home() / voice_models.USER_CACHE_DIR / voice_models.CHECKPOINT_DIR,
            pkg_name="clearvoice",
            description="Full-band 48 kHz speech enhancement; requires a verified checkpoint",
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
    def _resolve_user_cache_dir(cls, meta: ModelMeta) -> Path:
        """Resolve *meta.user_cache_dir*, honoring dynamic Path.home() overrides."""
        current_home = Path.home()
        if current_home != _INITIAL_HOME:
            try:
                rel = meta.user_cache_dir.relative_to(_INITIAL_USER_CACHE)
                return current_home / ".cache" / rel
            except ValueError:
                pass
        return meta.user_cache_dir

    @classmethod
    def resolve_weight_path(cls, model_key: str) -> Optional[Path]:
        """Resolve a non-empty weight file via workspace storage or OS caches."""
        meta = cls.REGISTRY.get(str(model_key).lower())
        if not meta:
            return None

        if meta.modality == "voice":
            try:
                return voice_models.require_voice_checkpoint()
            except RuntimeError:
                return None

        project_root = Path(__file__).resolve().parents[1]

        # Path 1: Local Project Workspace Storage (`storage/models/<modality>/...`)
        local_candidates = [meta.local_path]
        if not meta.local_path.is_absolute() and not cls.BASE_DIR.exists():
            local_candidates.append(project_root / meta.local_path)
        for candidate in local_candidates:
            try:
                if candidate.is_file() and candidate.stat().st_size > 0:
                    return candidate
            except OSError:
                continue

        # Path 2: Runtime modality directories (`models/...` or explicit env overrides)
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
                try:
                    if candidate.is_file() and candidate.stat().st_size > 0:
                        return candidate
                except OSError:
                    continue

        # Path 3: OS User Environment Cache (`~/.cache/...`)
        cache_dir = cls._resolve_user_cache_dir(meta)
        try:
            if cache_dir.is_dir():
                for cached in sorted(cache_dir.rglob("*")):
                    if cached.is_file() and cached.stat().st_size > 0:
                        return cached
        except OSError:
            return None

        return None

    @classmethod
    def resolve_tier(cls, model_key: str) -> ExecutionTier:
        """Report asset readiness, not proof of inference. Voice has no fallback engine."""
        if cls.resolve_weight_path(model_key) is not None:
            return ExecutionTier.SOTA_NEURAL
        meta = cls.get_meta(model_key)
        if meta is not None and meta.modality == "voice":
            return ExecutionTier.UNAVAILABLE
        return ExecutionTier.CLASSICAL_FALLBACK

    @classmethod
    def check_onnxruntime_isolation(cls) -> Dict[str, Any]:
        """Verify ``onnxruntime`` and ``onnxruntime-gpu`` are never mixed."""
        installed: list[str] = []
        try:
            for dist in importlib_metadata.distributions():
                name = str(dist.metadata.get("Name", "")).strip().lower()
                if name in {"onnxruntime", "onnxruntime-gpu"} and name not in installed:
                    installed.append(name)
        except Exception:
            pass
        installed.sort()
        conflict = {"onnxruntime", "onnxruntime-gpu"}.issubset(installed)
        return {
            "isolated": not conflict,
            "conflict": conflict,
            "installed_packages": installed,
        }

    @classmethod
    def get_meta(cls, model_key: str) -> ModelMeta | None:
        """Return registered ModelMeta for *model_key*, or None if unknown."""
        return cls.REGISTRY.get(str(model_key).lower())

    @classmethod
    def list_by_modality(cls, modality: str) -> Dict[str, ModelMeta]:
        """Return all registered models matching *modality*."""
        target = str(modality).lower()
        return {k: v for k, v in cls.REGISTRY.items() if v.modality == target}
