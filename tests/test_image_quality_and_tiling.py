import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import hashlib
import json
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from modules.image.adaptive import adaptive_enhance_image
from modules.image.neural_restoration import (
    _accumulate_hann_tile,
    _restore_with_session,
    hann_blend_mask,
)
from modules.image.pipeline_image import (
    build_image_lineage_manifest,
    run_image_pipeline,
)
from modules.image.profiler import assess_image_quality


def _synthetic_variants(seed: int = 0, n: int = 256):
    """Deterministic clean/blurry/noisy/dark variants (shared RNG draw order)."""
    rng = np.random.RandomState(seed)
    base = np.zeros((n, n, 3), dtype=np.uint8)
    for i in range(n):
        base[i, :, :] = int(40 + 160 * i / (n - 1))
    cv2.circle(base, (n // 2, n // 2), 40, (230, 230, 230), -1)
    cv2.rectangle(base, (20, 20), (70, 70), (30, 30, 30), -1)
    cv2.rectangle(base, (n - 70, n - 70), (n - 20, n - 20), (240, 240, 240), -1)

    blurred = cv2.GaussianBlur(base, (9, 9), 2.5)
    noisy = np.clip(
        base.astype(np.float32) + rng.normal(0, 18, base.shape), 0, 255
    ).astype(np.uint8)
    blur_noisy = np.clip(
        blurred.astype(np.float32) + rng.normal(0, 18, base.shape), 0, 255
    ).astype(np.uint8)
    dark = (base.astype(np.float32) * 0.22).astype(np.uint8)
    dark_noisy = np.clip(
        base.astype(np.float32) * 0.22 + rng.normal(0, 12, base.shape), 0, 255
    ).astype(np.uint8)
    bright = np.clip(base.astype(np.float32) * 1.3 + 40, 0, 255).astype(np.uint8)
    return {
        "clean": base,
        "blurry": blurred,
        "noisy": noisy,
        "blur_noisy": blur_noisy,
        "dark": dark,
        "dark_noisy": dark_noisy,
        "bright": bright,
    }


def test_assess_image_quality_classifies_synthetics():
    variants = _synthetic_variants()
    profiles = {name: assess_image_quality(img) for name, img in variants.items()}

    required = {
        "blur_score",
        "is_blurry",
        "noise_sigma",
        "is_noisy",
        "exposure_status",
        "mean_luma",
        "dynamic_range_p95_p5",
        "recommended_stage_order",
    }
    for profile in profiles.values():
        assert required.issubset(profile.keys())

    clean = profiles["clean"]
    assert clean["is_noisy"] is False
    assert clean["is_blurry"] is False
    assert clean["exposure_status"] == "balanced"
    assert clean["recommended_stage_order"] == ["color_grade", "micro_sharpen"]
    assert clean["dynamic_range_p95_p5"] > 100.0

    blurry = profiles["blurry"]
    assert blurry["is_blurry"] is True
    assert blurry["blur_score"] < clean["blur_score"]

    noisy = profiles["noisy"]
    assert noisy["is_noisy"] is True
    assert noisy["noise_sigma"] > 5.0
    order = noisy["recommended_stage_order"]
    assert order.index("denoise") < order.index("sharpen")

    blur_noisy = profiles["blur_noisy"]
    assert blur_noisy["is_noisy"] is True
    assert blur_noisy["is_blurry"] is True
    assert blur_noisy["recommended_stage_order"] == [
        "denoise",
        "neural_restore",
        "sharpen",
        "color_grade",
    ]

    dark = profiles["dark"]
    assert dark["exposure_status"] == "underexposed"
    assert dark["mean_luma"] < 75.0

    dark_noisy = profiles["dark_noisy"]
    assert dark_noisy["exposure_status"] == "underexposed"
    assert dark_noisy["is_noisy"] is True
    assert dark_noisy["recommended_stage_order"] == [
        "neural_restore",
        "denoise",
        "clahe_tone",
        "sharpen",
    ]
    assert dark_noisy["clahe_clip_limit"] <= 2.0

    assert profiles["bright"]["exposure_status"] == "overexposed"

    # Deterministic: repeated assessment of the same pixels is identical.
    assert assess_image_quality(variants["clean"]) == clean


def test_assess_image_quality_is_fast_on_1080p():
    rng = np.random.RandomState(0)
    gradient = np.tile(np.linspace(40, 200, 1920), (1080, 1))[:, :, None].repeat(3, 2)
    noisy_1080p = np.clip(
        gradient.astype(np.float32) + rng.normal(0, 10, (1080, 1920, 3)), 0, 255
    ).astype(np.uint8)

    assess_image_quality(noisy_1080p)  # warm-up
    timings = []
    for _ in range(3):
        started = time.perf_counter()
        profile = assess_image_quality(noisy_1080p)
        timings.append((time.perf_counter() - started) * 1000.0)
    assert profile["is_noisy"] is True
    assert float(np.median(timings)) < 50.0


def test_hann_blend_mask_shape_floor_and_symmetry():
    mask = hann_blend_mask(64, 48)
    assert mask.shape == (64, 48)
    assert mask.dtype == np.float32
    assert float(mask.min()) >= 1e-4 - 1e-9  # float32(1e-4) representation
    assert float(mask[0, 0]) == pytest.approx(1e-4, abs=1e-9)
    assert float(mask[32, 24]) > 0.99
    np.testing.assert_allclose(mask, mask[::-1, ::-1], atol=1e-6)


def _max_seam_step(blended: np.ndarray, ideal: np.ndarray) -> float:
    error = blended.astype(np.float64) - ideal.astype(np.float64)
    steps = [np.abs(np.diff(error, axis=0)).max(initial=0.0),
             np.abs(np.diff(error, axis=1)).max(initial=0.0)]
    return float(max(steps))


def test_hann_overlap_blending_is_seamless_on_gradient_and_uniform():
    for fill in ("gradient", "uniform"):
        height = width = 96
        if fill == "gradient":
            yy, xx = np.meshgrid(
                np.linspace(0, 0.5, height), np.linspace(0, 0.5, width), indexing="ij"
            )
            ideal = np.repeat((xx + yy)[:, :, None], 3, axis=2).astype(np.float32)
        else:
            ideal = np.full((height, width, 3), 0.37, dtype=np.float32)

        tile = 64
        overlap = 16
        stride = tile - 2 * overlap
        accumulator = np.zeros_like(ideal)
        weights = np.zeros((height, width, 1), dtype=np.float32)
        mask = hann_blend_mask(tile, tile)
        positions = list(range(0, height - tile + 1, stride))
        if positions[-1] != height - tile:
            positions.append(height - tile)
        for y in positions:
            for x in positions:
                _accumulate_hann_tile(
                    accumulator, weights, ideal[y:y + tile, x:x + tile], x, y, mask
                )
        np.maximum(weights, 1e-4, out=weights)
        blended = accumulator / weights
        assert _max_seam_step(blended, ideal) < 1e-3
        assert float(np.abs(blended - ideal).max()) < 1e-5


class _IdentitySession:
    """Fake ONNX session: fixed 16x16 input, identity 1x graph."""

    def get_inputs(self):
        return [SimpleNamespace(name="x", shape=[1, 3, 16, 16], type="tensor(float)")]

    def get_outputs(self):
        return [SimpleNamespace(name="y")]

    def run(self, _outputs, feeds):
        return [feeds["x"]]

    def get_providers(self):
        return ["CPUExecutionProvider"]


def test_restore_with_session_hann_blending_preserves_gradient(monkeypatch):
    from modules.image import neural_restoration as nr

    model = "RealPLKSR (4x, MIT)"
    monkeypatch.setitem(
        nr.MODEL_REGISTRY,
        model,
        {
            **nr.MODEL_REGISTRY[model],
            "sha256": None,
            "tile_overlap": 4,
            "native_scale": 1,
        },
    )
    yy, xx = np.meshgrid(np.arange(40), np.arange(40), indexing="ij")
    source = np.repeat(((xx * 3 + yy * 2) % 256)[:, :, None], 3, axis=2).astype(np.uint8)

    restored, info = _restore_with_session(_IdentitySession(), source, 1, model)
    assert info["tiled"] is True
    assert info["tile_blending"] == "hann_2d"
    assert restored.shape == source.shape
    assert int(np.abs(restored.astype(int) - source.astype(int)).max()) <= 1
    seam = _max_seam_step(
        restored.astype(np.float32) / 255.0, source.astype(np.float32) / 255.0
    )
    assert seam < 1e-3


def test_adaptive_enhance_image_wires_iqa_auto_route():
    variants = _synthetic_variants(n=128)
    noisy_blurry = variants["blur_noisy"]

    _processed, audit = adaptive_enhance_image(noisy_blurry, preset="balanced")
    assert audit["auto_route"] is True
    assert audit["iqa_profile"]["is_noisy"] is True
    assert audit["iqa_profile"]["is_blurry"] is True
    assert audit["recommended_stage_order"] == [
        "denoise",
        "neural_restore",
        "sharpen",
        "color_grade",
    ]
    executed = audit["executed_stage_order"]
    assert "denoise" in executed
    if "sharpen" in executed:
        assert executed.index("denoise") < executed.index("sharpen")


def test_run_image_pipeline_auto_route_reorders_and_records_metadata():
    variants = _synthetic_variants(n=96)
    clean_out, clean_meta = run_image_pipeline(variants["clean"], auto_route=True)
    assert clean_out.shape == variants["clean"].shape
    assert clean_meta["iqa_profile"]["exposure_status"] == "balanced"
    assert clean_meta["executed_stage_order"] == ["color_grade", "micro_sharpen"]
    assert clean_meta["executed_stage_order"] == clean_meta["recommended_stage_order"]

    _out, blur_noisy_meta = run_image_pipeline(variants["blur_noisy"], auto_route=True)
    executed = blur_noisy_meta["executed_stage_order"]
    assert executed.index("denoise") < executed.index("sharpen")
    assert blur_noisy_meta["iqa_profile"]["is_noisy"] is True


def test_image_lineage_manifest_generation():
    variants = _synthetic_variants(n=128)
    raw = variants["blur_noisy"]
    processed = cv2.medianBlur(raw, 3)
    iqa = assess_image_quality(raw)
    metadata = {
        "iqa_profile": iqa,
        "executed_stage_order": list(iqa["recommended_stage_order"]),
    }

    manifest = build_image_lineage_manifest(raw, processed, metadata)
    payload = manifest.to_dict()
    assert payload["modality"] == "image"
    assert payload["input_sha256"] == hashlib.sha256(raw.tobytes()).hexdigest()
    assert len(payload["input_sha256"]) == 64
    assert payload["parameters"]["iqa_profile"]["is_noisy"] is True
    assert payload["parameters"]["executed_stage_order"] == list(
        iqa["recommended_stage_order"]
    )

    after = assess_image_quality(processed)
    quality = payload["quality_delta"]
    assert quality["sharpness_delta"] == pytest.approx(
        after["blur_score"] - iqa["blur_score"], abs=1e-6
    )
    assert quality["dynamic_range_delta"] == pytest.approx(
        after["dynamic_range_p95_p5"] - iqa["dynamic_range_p95_p5"], abs=1e-6
    )
    assert "run_image_pipeline" in payload["reproducible_snippet"]

    assert json.loads(manifest.to_json()) == payload

    # Deterministic input hashing for identical rasters.
    twin = build_image_lineage_manifest(raw.copy(), processed, metadata)
    assert twin.input_sha256 == manifest.input_sha256


def test_make_ui_proxy_image_contract_preserved():
    from ui.tabs_image.common import make_ui_proxy_image

    source = np.zeros((2048, 1024, 3), dtype=np.uint8)
    proxy = make_ui_proxy_image(source)
    assert max(proxy.shape[:2]) <= 1024
    assert proxy.shape[0] == 1024 and proxy.shape[1] == 512
