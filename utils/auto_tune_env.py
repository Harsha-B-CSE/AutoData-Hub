"""Hardware-aware .env auto-tuner for AutoData-Hub video budgets.

Detects system RAM and GPU VRAM, computes safe video budget defaults, and
atomically upserts them into ``.env`` without clobbering existing keys or
comments.  Safe to run on any host; degrades gracefully when torch/psutil are
unavailable or CUDA is absent.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import sys
import tempfile
from typing import Any


def detect_system_ram_gb() -> tuple[float, str]:
    """Return total system RAM in GiB and a detection source tag.

    Tries, in order: ``psutil.virtual_memory().total``, Windows
    ``GlobalMemoryStatusEx`` via ctypes, POSIX
    ``os.sysconf("SC_PHYS_PAGES")``, then a constant 8 GiB fallback.
    Never raises.
    """
    try:
        import psutil  # type: ignore

        total_bytes = psutil.virtual_memory().total
        if total_bytes and total_bytes > 0:
            return (total_bytes / (1024.0 ** 3), "psutil")
    except Exception:
        pass

    try:
        if os.name == "nt":

            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = _MEMORYSTATUSEX()
            status.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return (status.ullTotalPhys / (1024.0 ** 3), "windows_global_memory_status_ex")
    except Exception:
        pass

    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages and page_size and pages > 0 and page_size > 0:
            return ((pages * page_size) / (1024.0 ** 3), "posix_sysconf")
    except Exception:
        pass

    return (8.0, "default_fallback_8gb")


def detect_gpu_vram_gb(device_index: int = 0) -> tuple[float, str]:
    """Return GPU VRAM in GiB and a detection source tag.

    Requires torch with CUDA available.  Returns
    ``(0.0, "cuda_unavailable")`` cleanly when torch or CUDA is absent.
    Never raises.
    """
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(device_index)
            total_memory = getattr(props, "total_memory", 0)
            if total_memory and total_memory > 0:
                return (total_memory / (1024.0 ** 3), "torch_cuda")
    except Exception:
        pass
    return (0.0, "cuda_unavailable")


def compute_video_env_budget(ram_gb: float, vram_gb: float = 0.0) -> dict[str, Any]:
    """Compute safe video budget defaults from RAM and VRAM.

    Returns a dict with the five tunable keys as strings/ints suitable for
    writing into ``.env``.
    """
    ram = max(0.0, float(ram_gb))
    vram = max(0.0, float(vram_gb))

    ram_budget_mib = max(64, min(2048, int(1024 * 0.075 * max(0.0, ram - 5.0))))
    cuda_budget_mib = (
        0
        if vram <= 0.0
        else max(256, min(4096, int(1024 * 0.20 * max(0.0, vram - 2.0))))
    )
    return {
        "PREFER_GPU": "true" if vram > 0.0 else "false",
        "VIDEO_MEMORY_BUDGET_MIB": str(ram_budget_mib),
        "VIDEO_CUDA_MEMORY_BUDGET_MIB": str(cuda_budget_mib),
        "VIDEO_MAX_UPLOAD_MIB": str(max(64, min(1024, int(0.75 * ram_budget_mib)))),
        "VIDEO_MAX_KEYFRAMES": str(max(60, min(480, int(ram_budget_mib / 3.2)))),
    }


def _parse_env_file(text: str) -> dict[str, list[str]]:
    """Parse ``.env`` into an ordered dict of key -> [raw lines].

    Blank lines and comments are stored under their own ``__blank__`` /
    ``__comment__`` pseudo-keys so they can be preserved in place.
    """
    entries: dict[str, list[str]] = {}
    for raw_line in text.splitlines():
        line = raw_line.rstrip("\n")
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            entries.setdefault("__comment__", []).append(line)
            continue
        if "=" in line:
            key, _ = line.split("=", 1)
            key = key.strip()
            entries.setdefault(key, []).append(line)
        else:
            entries.setdefault("__comment__", []).append(line)
    return entries


def upsert_env_file(
    env_path: Path, updates: dict, template_path: Path | None = None
) -> dict[str, str]:
    """Atomically upsert *updates* into *env_path*.

    Existing keys are updated in place; new keys are appended.  Comments and
    unrelated keys are preserved.  If *env_path* does not exist, it is seeded
    from *template_path* (or left empty if no template).  Writes via
    ``NamedTemporaryFile`` + ``os.replace`` for atomicity.  Returns the
    effective key -> value map after upsert.
    """
    env_path = Path(env_path)
    template_path = Path(template_path) if template_path else None

    if env_path.exists():
        text = env_path.read_text(encoding="utf-8")
    elif template_path is not None and template_path.exists():
        text = template_path.read_text(encoding="utf-8")
    else:
        text = ""

    entries = _parse_env_file(text)

    # Apply updates: update the first occurrence of each key in place.
    applied: dict[str, str] = {}
    ordered_keys = [k for k in entries.keys() if k not in ("__comment__",)]
    new_keys: list[str] = []
    for key, value in updates.items():
        value_str = str(value)
        if key in entries and key != "__comment__":
            entries[key] = [f"{key}={value_str}"]
        else:
            new_keys.append(key)
        applied[key] = value_str

    # Rebuild the file: existing keys first (in original order), then new keys.
    lines: list[str] = []
    for key in ordered_keys:
        if key == "__comment__":
            lines.extend(entries[key])
        else:
            lines.extend(entries[key])
    for key in new_keys:
        lines.append(f"{key}={applied[key]}")

    content = "\n".join(lines)
    if content and not content.endswith("\n"):
        content += "\n"

    env_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=env_path.name + ".", suffix=".tmp", dir=str(env_path.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
        os.replace(tmp_path, env_path)
    finally:
        tmp_path.unlink(missing_ok=True)

    return applied


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint: ``python -m utils.auto_tune_env [--env-file PATH] [--template PATH] [--dry-run]``."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Auto-tune AutoData-Hub .env video budgets from detected hardware."
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=Path(".env"),
        help="Path to the .env file to tune (default: .env).",
    )
    parser.add_argument(
        "--template",
        type=Path,
        default=Path(".env.example"),
        help="Template used to seed a missing .env (default: .env.example).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute and print the budget without writing .env.",
    )
    arguments = parser.parse_args(argv)

    ram_gb, ram_source = detect_system_ram_gb()
    vram_gb, vram_source = detect_gpu_vram_gb()
    budget = compute_video_env_budget(ram_gb, vram_gb)

    print(f"Detected system RAM: {ram_gb:.1f} GiB ({ram_source})")
    print(f"Detected GPU VRAM:   {vram_gb:.1f} GiB ({vram_source})")
    print("Computed video budget:")
    for key, value in budget.items():
        print(f"  {key}={value}")

    if arguments.dry_run:
        print("Dry run: .env was not modified.")
        return 0

    applied = upsert_env_file(arguments.env_file, budget, arguments.template)
    print(f"Updated {arguments.env_file}:")
    for key, value in applied.items():
        print(f"  {key}={value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
