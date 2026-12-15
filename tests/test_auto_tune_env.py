"""Unit tests for utils.auto_tune_env hardware detection and .env tuning."""

from __future__ import annotations

from pathlib import Path

import pytest

from utils.auto_tune_env import (
    compute_video_env_budget,
    detect_gpu_vram_gb,
    detect_system_ram_gb,
    upsert_env_file,
)


# --- detect_system_ram_gb ---


def test_detect_system_ram_gb_returns_positive_with_source():
    ram_gb, source = detect_system_ram_gb()
    assert isinstance(ram_gb, float)
    assert ram_gb > 0.0
    assert isinstance(source, str)
    assert source in {
        "psutil",
        "windows_global_memory_status_ex",
        "posix_sysconf",
        "default_fallback_8gb",
    }


# --- detect_gpu_vram_gb ---


def test_detect_gpu_vram_gb_returns_tuple():
    vram_gb, source = detect_gpu_vram_gb()
    assert isinstance(vram_gb, float)
    assert vram_gb >= 0.0
    assert isinstance(source, str)


def test_detect_gpu_vram_gb_zero_when_cuda_unavailable(monkeypatch):
    """Mock torch to report CUDA unavailable -> (0.0, 'cuda_unavailable')."""

    class _FakeTorch:
        @staticmethod
        def cuda():
            class _Cuda:
                @staticmethod
                def is_available():
                    return False

            return _Cuda()

    import sys

    previous_torch = sys.modules.get("torch")
    sys.modules["torch"] = _FakeTorch()
    try:
        vram_gb, source = detect_gpu_vram_gb()
        assert vram_gb == 0.0
        assert source == "cuda_unavailable"
    finally:
        if previous_torch is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = previous_torch


# --- compute_video_env_budget ---


@pytest.mark.parametrize(
    "ram_gb,vram_gb,expected",
    [
        (
            8.0,
            0.0,
            {
                "PREFER_GPU": "false",
                "VIDEO_MEMORY_BUDGET_MIB": "230",
                "VIDEO_CUDA_MEMORY_BUDGET_MIB": "0",
                "VIDEO_MAX_UPLOAD_MIB": "172",
                "VIDEO_MAX_KEYFRAMES": "71",
            },
        ),
        (
            16.0,
            12.0,
            {
                "PREFER_GPU": "true",
                "VIDEO_MEMORY_BUDGET_MIB": "844",
                "VIDEO_CUDA_MEMORY_BUDGET_MIB": "2048",
                "VIDEO_MAX_UPLOAD_MIB": "633",
                "VIDEO_MAX_KEYFRAMES": "263",
            },
        ),
        (
            32.0,
            24.0,
            {
                "PREFER_GPU": "true",
                "VIDEO_MEMORY_BUDGET_MIB": "2048",
                "VIDEO_CUDA_MEMORY_BUDGET_MIB": "4096",
                "VIDEO_MAX_UPLOAD_MIB": "1024",
                "VIDEO_MAX_KEYFRAMES": "480",
            },
        ),
        (
            4.0,
            0.0,
            {
                "PREFER_GPU": "false",
                "VIDEO_MEMORY_BUDGET_MIB": "64",
                "VIDEO_CUDA_MEMORY_BUDGET_MIB": "0",
                "VIDEO_MAX_UPLOAD_MIB": "64",
                "VIDEO_MAX_KEYFRAMES": "60",
            },
        ),
    ],
)
def test_compute_video_env_budget_formulas(ram_gb, vram_gb, expected):
    result = compute_video_env_budget(ram_gb, vram_gb)
    assert result == expected


def test_compute_video_env_budget_default_vram_zero():
    result = compute_video_env_budget(8.0)
    assert result["VIDEO_CUDA_MEMORY_BUDGET_MIB"] == "0"
    assert result["PREFER_GPU"] == "false"


# --- upsert_env_file ---


def test_upsert_env_file_preserves_unrelated_keys_and_secrets(tmp_path):
    env_path = tmp_path / ".env"
    env_path.write_text(
        "ENVIRONMENT=development\n"
        "# A secret that must survive\n"
        "AUTODATA_API_TOKEN=super-secret-value\n"
        "STORAGE_BASE_DIR=./storage\n"
        "EXISTING_KEY=keep-me\n"
    )

    updates = {
        "VIDEO_MEMORY_BUDGET_MIB": "512",
        "PREFER_GPU": "true",
    }

    applied = upsert_env_file(env_path, updates)

    text = env_path.read_text(encoding="utf-8")
    assert "AUTODATA_API_TOKEN=super-secret-value" in text
    assert "STORAGE_BASE_DIR=./storage" in text
    assert "EXISTING_KEY=keep-me" in text
    assert "VIDEO_MEMORY_BUDGET_MIB=512" in text
    assert "PREFER_GPU=true" in text
    assert applied["VIDEO_MEMORY_BUDGET_MIB"] == "512"
    assert applied["PREFER_GPU"] == "true"


def test_upsert_env_file_seeds_from_template_when_missing(tmp_path):
    template_path = tmp_path / ".env.example"
    template_path.write_text(
        "# Template comment\n"
        "STORAGE_BASE_DIR=./storage\n"
        "PREFER_GPU=true\n"
    )
    env_path = tmp_path / ".env"  # does not exist

    updates = {"VIDEO_MEMORY_BUDGET_MIB": "256"}
    applied = upsert_env_file(env_path, updates, template_path=template_path)

    assert env_path.exists()
    text = env_path.read_text(encoding="utf-8")
    assert "STORAGE_BASE_DIR=./storage" in text
    assert "VIDEO_MEMORY_BUDGET_MIB=256" in text
    assert applied["VIDEO_MEMORY_BUDGET_MIB"] == "256"


def test_upsert_env_file_atomic_no_temp_left(tmp_path):
    env_path = tmp_path / ".env"
    env_path.write_text("EXISTING=keep\n")
    before = list(tmp_path.iterdir())
    upsert_env_file(env_path, {"NEW_KEY": "new_val"})
    after = list(tmp_path.iterdir())
    assert before == after  # no leftover .tmp files
    text = env_path.read_text(encoding="utf-8")
    assert "EXISTING=keep" in text
    assert "NEW_KEY=new_val" in text
