"""Hardware and execution-provider resolution for vision workloads."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import nullcontext
from functools import lru_cache, wraps
import os
from pathlib import Path
import sys
import threading
import types
from typing import Any, Callable, Dict


def _bounded_resource_cache(maxsize: int) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Serialize cold starts as well as eviction; native sessions are expensive to duplicate."""
    def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        cached = lru_cache(maxsize=maxsize)(fn)
        lock = threading.RLock()

        @wraps(fn)
        def _wrapper(*args: Any, **kwargs: Any) -> Any:
            with lock:
                return cached(*args, **kwargs)

        def clear() -> None:
            with lock:
                cached.cache_clear()

        _wrapper.clear = clear  # type: ignore[attr-defined]
        _wrapper.cache_clear = clear  # type: ignore[attr-defined]
        return _wrapper

    return _decorator


class _HardwareSnapshot(Mapping[str, Any]):
    """Shared read-only discovery metadata; provider lists belong to the reader."""

    def __init__(self, fields: Dict[str, Any]) -> None:
        self._fields = types.MappingProxyType({
            key: tuple(value) if isinstance(value, list) else value
            for key, value in fields.items()
        })

    def __getitem__(self, key: str) -> Any:
        value = self._fields[key]
        return list(value) if isinstance(value, tuple) else value

    def __iter__(self) -> Iterator[str]:
        return iter(self._fields)

    def __len__(self) -> int:
        return len(self._fields)


def _is_real_or_unloaded_module(module_name: str) -> bool:
    """Return True unless sys.modules holds a non-module test double."""
    loaded = sys.modules.get(module_name)
    return loaded is None or isinstance(loaded, types.ModuleType)


def _cpu_thread_budget() -> int:
    """Bound PyTorch and ONNX intra-op CPU threads to avoid worker starvation."""
    return max(1, min((os.cpu_count() or 1) - 1, 4))


def _disabled_autocast() -> Any:
    return nullcontext()


def _cuda_autocast() -> Any:
    import torch  # type: ignore

    if hasattr(torch, "autocast"):
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return torch.cuda.amp.autocast(dtype=torch.float16)


# CUDA must sort before every other execution provider.
_PROVIDER_PRIORITY = {"CUDAExecutionProvider": 0, "CPUExecutionProvider": 1}


def _prioritize_providers(providers: Any) -> tuple[str, ...]:
    """Deduplicate providers and force the GPU ahead of the CPU fallback."""
    unique = list(dict.fromkeys(str(provider) for provider in providers))
    return tuple(sorted(unique, key=lambda name: _PROVIDER_PRIORITY.get(name, 99)))


def _freeze_provider_options(provider_options: Any, providers: Any) -> Any:
    """Convert provider options to a hashable cache key (or None)."""
    if provider_options is None:
        return None
    if isinstance(provider_options, Mapping):
        items = [(str(name), dict(opts or {})) for name, opts in provider_options.items()]
    else:
        items = [
            (str(name), dict(opts or {}))
            for name, opts in zip(providers, provider_options)
        ]
    frozen = []
    for provider, opts in items:
        entries = []
        for key, value in sorted(opts.items(), key=lambda item: str(item[0])):
            try:
                hash(value)
                entries.append((str(key), type(value).__name__, value))
            except TypeError:
                entries.append((str(key), "repr", repr(value)))
        frozen.append((provider, tuple(entries)))
    return tuple(sorted(frozen))


def _thaw_provider_options(provider_options: Any) -> Dict[str, Dict[str, Any]]:
    """Rebuild a provider->options mapping from caller input or a frozen key."""
    if provider_options is None:
        return {}
    if (
        isinstance(provider_options, tuple)
        and provider_options
        and isinstance(provider_options[0], tuple)
        and len(provider_options[0]) == 2
        and isinstance(provider_options[0][1], tuple)
    ):
        return {
            str(provider): {
                str(key): value for key, _type_name, value in entries
            }
            for provider, entries in provider_options
        }
    if isinstance(provider_options, Mapping):
        return {
            str(name): dict(opts or {})
            for name, opts in provider_options.items()
        }
    return {}


def _force_ort_preload() -> bool:
    return os.getenv("AUTODATA_ORT_PRELOAD_DLLS", "").strip().lower() in {"1", "true", "yes", "on"}


def _enable_cudnn_benchmark(torch_module: Any) -> None:
    """Let cuDNN pick the fastest convolution algorithm for fixed input shapes."""
    try:
        torch_module.backends.cudnn.benchmark = True
    except Exception:
        pass


def _probe_vision_execution_context() -> Dict[str, Any]:
    """Discover candidate devices. Only a model session can confirm its providers."""
    cpu_threads = _cpu_thread_budget()
    torch_module = None
    torch_error = None
    torch_cuda_available = False
    device_name = "CPU Host"
    vram_total_mb = None
    try:
        # Import torch before onnxruntime so Windows CUDA/cuDNN DLL paths match.
        import torch  # type: ignore

        torch_module = torch
        if hasattr(torch, "set_num_threads"):
            try:
                torch.set_num_threads(cpu_threads)
            except Exception as exc:
                torch_error = f"{type(exc).__name__}: {exc}"
        torch_cuda_available = bool(torch.cuda.is_available())
        if torch_cuda_available:
            _enable_cudnn_benchmark(torch)
            try:
                properties = torch.cuda.get_device_properties(0)
                device_name = str(properties.name)
                vram_total_mb = round(properties.total_memory / 1_000_000)
            except Exception:
                try:
                    device_name = str(torch.cuda.get_device_name(0))
                except Exception:
                    device_name = "CUDA GPU"
    except Exception as exc:
        torch_error = f"{type(exc).__name__}: {exc}"

    available_providers: list[str] = []
    onnxruntime_error = None
    cuda_providers_loaded = False
    onnx_cuda_available = False
    preload_dlls_skipped = None
    try:
        import onnxruntime as ort  # type: ignore

        available_providers = list(ort.get_available_providers())
        if "CUDAExecutionProvider" in available_providers:
            if hasattr(ort, "preload_dlls"):
                if torch_cuda_available and not _force_ort_preload():
                    # A CUDA-enabled torch already maps its own CUDA/cuDNN DLLs.
                    # Preloading a second copy from site-packages can instead load
                    # mismatched versions and break ONNX Runtime initialization.
                    preload_dlls_skipped = "torch_cuda_initialized"
                    cuda_providers_loaded = True
                else:
                    ort.preload_dlls()
                    # ORT can still reject CUDA when a particular session is constructed.
                    cuda_providers_loaded = True
            onnx_cuda_available = True
    except Exception as exc:
        onnxruntime_error = f"{type(exc).__name__}: {exc}"

    providers = []
    if onnx_cuda_available:
        providers.append("CUDAExecutionProvider")
    if "CPUExecutionProvider" in available_providers:
        providers.append("CPUExecutionProvider")
    providers = list(_prioritize_providers(providers))

    cuda_available = torch_cuda_available or onnx_cuda_available
    if onnx_cuda_available and not torch_cuda_available:
        device_name = "ONNX Runtime CUDA GPU"
    if cuda_available:
        source = (
            "ONNX CUDA provider advertised" if onnx_cuda_available else "PyTorch CUDA only"
        )
        memory = (
            f"{vram_total_mb:,} MB total VRAM" if vram_total_mb is not None
            else "VRAM not reported"
        )
        status_badge = f"{source}: {device_name} ({memory})"
    else:
        engine = "ONNX CPU" if providers else "OpenCV fallback"
        status_badge = f"CPU Host Mode | {engine} | Neural CPU thread cap: {cpu_threads}"
    return {
        "device": "cuda" if cuda_available else "cpu",
        "is_gpu": cuda_available,
        "pytorch_device": "cuda" if torch_cuda_available else "cpu",
        "device_name": device_name,
        "status_badge": status_badge,
        "vram_total_mb": vram_total_mb,
        "num_threads": cpu_threads,
        "cpu_threads": cpu_threads,
        "cuda_available": cuda_available,
        "torch_cuda_available": torch_cuda_available,
        "onnx_cuda_available": onnx_cuda_available,
        "cuda_providers_loaded": cuda_providers_loaded,
        "preload_dlls_skipped": preload_dlls_skipped,
        "autocast_enabled": torch_cuda_available,
        "autocast_dtype": "float16" if torch_cuda_available else None,
        "autocast_context": _cuda_autocast if torch_cuda_available else _disabled_autocast,
        "providers": providers,
        "available_providers": available_providers,
        "execution_provider": providers[0] if providers else "unavailable",
        "torch_available": torch_module is not None,
        "torch_error": torch_error,
        "onnxruntime_available": bool(providers),
        "onnxruntime_error": onnxruntime_error,
    }


@_bounded_resource_cache(maxsize=1)
def get_cached_hardware_context() -> Mapping[str, Any]:
    """Probe once across sessions without sharing mutable discovery results."""
    return _HardwareSnapshot(_probe_vision_execution_context())


def get_vision_execution_context() -> Dict[str, Any]:
    """Resolve PyTorch and ONNX Runtime acceleration without hard failures."""
    if (
        _is_real_or_unloaded_module("torch")
        and _is_real_or_unloaded_module("onnxruntime")
    ):
        return dict(get_cached_hardware_context())
    return _probe_vision_execution_context()


def _create_onnx_session(
    model_path: str,
    providers: tuple[str, ...],
    provider_options: Any = None,
) -> Any:
    import onnxruntime as ort  # type: ignore

    providers = _prioritize_providers(providers)
    options = ort.SessionOptions()
    options.intra_op_num_threads = _cpu_thread_budget()
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    # Variable-size 720p/4x runs otherwise leave large host arenas committed
    # after every model call. Grow exactly as requested and do not retain pools.
    try:
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
        options.arena_extend_strategy = ort.ArenaExtendStrategy.kSameAsRequested
    except Exception:
        pass
    # CUDA provider options to cap arena growth and prevent BFCArena OOM
    default_cuda_options = {
        "arena_extend_strategy": "kSameAsRequested",
        "gpu_mem_limit": 2_500_000_000,  # ~2.5 GB limit
        "cudnn_conv_algo_search": "EXHAUSTIVE",
        "do_copy_in_default_stream": True,
    }
    supplied_options = _thaw_provider_options(provider_options)
    has_supplied_options = bool(supplied_options)
    if isinstance(provider_options, (list, tuple)) and not isinstance(
        provider_options, tuple
    ):
        supplied_options = {
            str(name): dict(opts or {})
            for name, opts in zip(providers, provider_options)
        }
        has_supplied_options = bool(supplied_options)
    # Build provider_options paired with providers so lengths always match.
    if has_supplied_options:
        provider_options_aligned = [
            dict(supplied_options.get(provider, {})) for provider in providers
        ]
    else:
        provider_options_aligned = [
            default_cuda_options if provider == "CUDAExecutionProvider" else {}
            for provider in providers
        ]
    try:
        return ort.InferenceSession(
            model_path,
            sess_options=options,
            providers=list(providers),
            provider_options=provider_options_aligned,
        )
    except TypeError:
        return ort.InferenceSession(
            str(model_path), sess_options=options, providers=list(providers)
        )
    except Exception as exc:
        option_rejection = any(
            marker in str(exc).lower()
            for marker in (
                "provider option",
                "provider_options",
                "gpu_mem_limit",
                "arena_extend",
                "cudnn",
                "invalid option",
                "unknown option",
            )
        )
        if has_supplied_options and option_rejection:
            try:
                return ort.InferenceSession(
                    str(model_path), sess_options=options, providers=list(providers)
                )
            except Exception:
                pass
        if not {"CUDAExecutionProvider", "CPUExecutionProvider"}.issubset(providers):
            raise
        # Some ORT builds raise at CUDA initialization rather than falling back.
        return ort.InferenceSession(
            model_path, sess_options=options, providers=["CPUExecutionProvider"],
            provider_options=[{}],
        )


@_bounded_resource_cache(maxsize=2)
def _cached_onnx_session(
    model_path: str,
    file_versions: tuple[tuple[str, int, int], ...],
    providers: tuple[str, ...],
    provider_options_key: Any = None,
) -> Any:
    """Cache ONNX InferenceSession instances to prevent WDDM context thrashing."""
    del file_versions
    return _create_onnx_session(model_path, providers, provider_options_key)


def get_vision_inference_session(
    model_path: str | os.PathLike[str],
    providers: list[str] | tuple[str, ...],
    *,
    external_data: str | os.PathLike[str] | None = None,
    provider_options: Any = None,
) -> Any:
    """Reuse a session until its provider order, graph, or external weights change."""
    resolved = Path(model_path).resolve()
    # Normalize before hashing so a CPU-first request cannot evict the GPU session.
    provider_tuple = _prioritize_providers(providers)
    files = [resolved]
    if external_data is not None:
        files.append((resolved.parent / external_data).resolve())
    versions = []
    for path in files:
        stat = path.stat()
        versions.append((str(path), stat.st_mtime_ns, stat.st_size))
    frozen_options = _freeze_provider_options(provider_options, provider_tuple)
    return _cached_onnx_session(str(resolved), tuple(versions), provider_tuple, frozen_options)


def vision_autocast_context(
    execution_context: Mapping[str, Any] | None = None,
) -> Any:
    """Return FP16 CUDA autocast context when active, otherwise nullcontext."""
    context = (
        get_vision_execution_context() if execution_context is None else execution_context
    )
    if context.get("pytorch_device") == "cuda":
        factory = context.get("autocast_context")
        if callable(factory):
            return factory()
        try:
            return _cuda_autocast()
        except Exception:
            return nullcontext()
    return nullcontext()


def run_pytorch_vision_forward(
    model_or_fn: Callable[..., Any],
    *args: Any,
    execution_context: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> Any:
    """Execute a PyTorch vision forward pass inside FP16 autocast when CUDA is active."""
    with vision_autocast_context(execution_context):
        return model_or_fn(*args, **kwargs)


def clear_vision_cache() -> None:
    """Clear cached hardware context and ONNX sessions."""
    get_cached_hardware_context.clear()
    _cached_onnx_session.clear()


def release_vision_memory(execution_context: Mapping[str, Any] | None = None) -> None:
    """Drop cached sessions and unused CUDA host/device pools under pressure.

    Safe to call after a ``MemoryError``: it never raises. ONNX sessions are
    recreated lazily, and hardware discovery remains cached.
    """
    try:
        _cached_onnx_session.clear()
    except Exception:
        pass
    try:
        import torch  # type: ignore

        if hasattr(torch, "cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except Exception:
        pass
    import gc

    gc.collect()


def move_torch_tensor_to_vision_device(
    tensor: Any,
    execution_context: Mapping[str, Any] | None = None,
) -> Any:
    """Move a tensor with the non-blocking CUDA contract used by vision models."""
    context = (
        get_vision_execution_context() if execution_context is None else execution_context
    )
    if context.get("pytorch_device") == "cuda":
        return tensor.to(device="cuda", non_blocking=True)
    return tensor.to(device="cpu")
