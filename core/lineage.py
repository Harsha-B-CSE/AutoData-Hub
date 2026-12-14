"""
AutoData-Hub Unified Pipeline Lineage (Phase 1).

Defines :class:`PipelineManifest`, a single JSON-serializable lineage record
shared by every modality (tabular / image / voice / video). A manifest binds
one run to its deterministic input hash, engine version, hardware tier,
sanitized parameters, before-vs-after quality delta, and a clean runnable
Python snippet that reproduces the exact call.

Headless-CI safe: no GPU / torch import is required at module load; hardware
detection lazily probes torch inside a guard and degrades to ``"cpu"``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import datetime
from enum import Enum
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import pandas as pd


ENGINE_VERSION = "1.0.0"
VALID_MODALITIES = frozenset({"tabular", "image", "voice", "video"})


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def detect_hardware_tier() -> str:
    """Return the active CPU/GPU profile string without requiring GPU deps."""
    try:
        import torch

        if torch.cuda.is_available():
            return "gpu:cuda"
    except Exception:
        pass
    return "cpu"


def _sanitize_value(value: Any) -> Any:
    """Recursively convert ``value`` to a JSON-serializable primitive."""
    if value is None:
        return None
    if isinstance(value, Enum):
        return _sanitize_value(value.value)
    if isinstance(value, (str, bool)):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        float_value = float(value)
        return float_value if math.isfinite(float_value) else None
    if isinstance(value, np.ndarray):
        return [_sanitize_value(item) for item in value.tolist()]
    if isinstance(value, (pd.Timestamp, datetime.datetime, datetime.date)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _sanitize_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_value(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return [_sanitize_value(item) for item in sorted(value, key=repr)]
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def sanitize_parameters(parameters: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Return a sanitized, JSON-serializable copy of run ``parameters``."""
    if not parameters:
        return {}
    sanitized = _sanitize_value(dict(parameters))
    return dict(sanitized) if isinstance(sanitized, dict) else {}


def compute_dataframe_sha256(df: pd.DataFrame) -> str:
    """Deterministic SHA-256 hash of a DataFrame's content.

    Binds column names/order, dtypes, shape, and per-cell pandas hashes
    (index-inclusive), so identical inputs always yield identical digests
    and any content change changes the digest.
    """
    if df is None:
        return hashlib.sha256(b"None").hexdigest()
    digest = hashlib.sha256()
    digest.update(json.dumps([str(column) for column in df.columns]).encode("utf-8"))
    digest.update(json.dumps([str(df[column].dtype) for column in df.columns]).encode("utf-8"))
    digest.update(str(tuple(df.shape)).encode("utf-8"))
    try:
        cell_hashes = pd.util.hash_pandas_object(df, index=True).to_numpy(dtype=np.uint64)
        digest.update(cell_hashes.tobytes())
    except Exception:
        digest.update(df.to_csv(index=True).encode("utf-8", errors="replace"))
    return digest.hexdigest()


# Aliases for callers that prefer shorter / artifact-oriented names.
hash_dataframe = compute_dataframe_sha256
dataframe_sha256 = compute_dataframe_sha256


def compute_artifact_sha256(data: Union[bytes, bytearray, memoryview]) -> str:
    """SHA-256 hex digest of a raw bytes artifact."""
    return hashlib.sha256(bytes(data)).hexdigest()


hash_artifact = compute_artifact_sha256


@dataclass
class PipelineManifest:
    """Unified, reproducible lineage record for one pipeline run."""

    modality: str = "tabular"
    input_sha256: str = ""
    engine_version: str = ENGINE_VERSION
    hardware_tier: str = field(default_factory=detect_hardware_tier)
    parameters: Dict[str, Any] = field(default_factory=dict)
    quality_delta: Dict[str, Any] = field(default_factory=dict)
    reproducible_snippet: str = ""
    created_at_utc: str = field(default_factory=_utc_now_iso)

    def __post_init__(self) -> None:
        modality = str(self.modality).strip().lower()
        if modality not in VALID_MODALITIES:
            raise ValueError(
                f"Invalid modality {self.modality!r}; expected one of {sorted(VALID_MODALITIES)}."
            )
        self.modality = modality
        self.input_sha256 = str(self.input_sha256 or "")
        self.engine_version = str(self.engine_version or ENGINE_VERSION)
        self.hardware_tier = str(self.hardware_tier or detect_hardware_tier())
        self.parameters = sanitize_parameters(self.parameters)
        self.quality_delta = sanitize_parameters(self.quality_delta)
        self.reproducible_snippet = str(self.reproducible_snippet or "")
        if not self.created_at_utc:
            self.created_at_utc = _utc_now_iso()

    # -- construction helpers -------------------------------------------------

    @classmethod
    def for_dataframe(
        cls,
        df: pd.DataFrame,
        *,
        modality: str = "tabular",
        engine_version: Optional[str] = None,
        hardware_tier: Optional[str] = None,
        parameters: Optional[Dict[str, Any]] = None,
        quality_delta: Optional[Dict[str, Any]] = None,
        reproducible_snippet: str = "",
    ) -> "PipelineManifest":
        """Build a manifest whose ``input_sha256`` hashes ``df`` deterministically."""
        return cls(
            modality=modality,
            input_sha256=compute_dataframe_sha256(df),
            engine_version=engine_version or ENGINE_VERSION,
            hardware_tier=hardware_tier or detect_hardware_tier(),
            parameters=dict(parameters or {}),
            quality_delta=dict(quality_delta or {}),
            reproducible_snippet=reproducible_snippet,
        )

    @classmethod
    def for_artifact(
        cls,
        data: Union[bytes, bytearray, memoryview],
        *,
        modality: str = "tabular",
        engine_version: Optional[str] = None,
        hardware_tier: Optional[str] = None,
        parameters: Optional[Dict[str, Any]] = None,
        quality_delta: Optional[Dict[str, Any]] = None,
        reproducible_snippet: str = "",
    ) -> "PipelineManifest":
        """Build a manifest whose ``input_sha256`` hashes raw artifact bytes."""
        return cls(
            modality=modality,
            input_sha256=compute_artifact_sha256(data),
            engine_version=engine_version or ENGINE_VERSION,
            hardware_tier=hardware_tier or detect_hardware_tier(),
            parameters=dict(parameters or {}),
            quality_delta=dict(quality_delta or {}),
            reproducible_snippet=reproducible_snippet,
        )

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PipelineManifest":
        """Rebuild a manifest from :meth:`to_dict` output (round-trip safe)."""
        payload = dict(data or {})
        known = {
            "modality",
            "input_sha256",
            "engine_version",
            "hardware_tier",
            "parameters",
            "quality_delta",
            "reproducible_snippet",
            "created_at_utc",
        }
        return cls(**{key: payload[key] for key in known if key in payload})

    # -- serialization --------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """JSON-serializable dict view of this manifest."""
        return {
            "modality": self.modality,
            "input_sha256": self.input_sha256,
            "engine_version": self.engine_version,
            "hardware_tier": self.hardware_tier,
            "parameters": sanitize_parameters(self.parameters),
            "quality_delta": sanitize_parameters(self.quality_delta),
            "reproducible_snippet": self.reproducible_snippet,
            "created_at_utc": self.created_at_utc,
        }

    def to_json(self, *, indent: int = 2) -> str:
        """Serialize this manifest to a deterministic JSON string."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True, allow_nan=False)

    def save_manifest(
        self,
        output_dir: Union[str, Path],
        filename: str = "pipeline_manifest.json",
    ) -> Path:
        """Write this manifest as JSON under ``output_dir``; return the path."""
        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / filename
        path.write_text(self.to_json() + "\n", encoding="utf-8")
        return path
