"""Memory-pressure handling and allocation behavior of neural restoration."""

from types import SimpleNamespace

import numpy as np
import pytest

from modules.image import neural_restoration as nr


MODEL = "RealPLKSR (4x, MIT)"
CPU = "CPUExecutionProvider"


class FakeSession:
    def __init__(self, *, scale: int = 4, tile: int = 2, fail: Exception | None = None):
        self.scale = scale
        self.tile = tile
        self.fail = fail

    def get_inputs(self):
        return [
            SimpleNamespace(
                name="x", shape=[1, 3, self.tile, self.tile], type="tensor(float)"
            )
        ]

    def get_outputs(self):
        return [SimpleNamespace(name="y")]

    def run(self, _outputs, feeds):
        if self.fail is not None:
            raise self.fail
        tensor = feeds["x"]
        return [np.repeat(np.repeat(tensor, self.scale, axis=2), self.scale, axis=3)]

    def get_providers(self):
        return [CPU]


def _ready_status(model_name, execution_context=None):
    return {
        "model_path": "model.onnx",
        "device": "cpu",
        "device_name": "CPU Host",
        "fallback_only": False,
        "weights_available": True,
        "integrity_valid": True,
        "runtime_available": True,
        "providers": [CPU],
    }


def _install(monkeypatch, session):
    monkeypatch.setattr(nr, "get_neural_model_status", _ready_status)
    monkeypatch.setattr(nr, "get_vision_inference_session", lambda *a, **k: session)
    monkeypatch.setitem(
        nr.MODEL_REGISTRY,
        MODEL,
        {
            **nr.MODEL_REGISTRY[MODEL],
            "sha256": None,
            "tile_overlap": 0,
            "native_scale": 4,
        },
    )


def test_session_memory_error_falls_back_instead_of_crashing(monkeypatch):
    _install(monkeypatch, FakeSession(fail=MemoryError("simulated allocation failure")))
    source = np.full((24, 32, 3), 90, dtype=np.uint8)

    result = nr.run_neural_restoration(source, MODEL, scale_factor=2, device="cpu")

    assert result["status"] == "fallback"
    assert result["fallback_reason"] == "out_of_memory"
    assert result["neural_applied"] is False
    assert result["image_bgr"].shape == (48, 64, 3)


def test_budget_refusal_is_surfaced_not_downgraded(monkeypatch):
    _install(monkeypatch, FakeSession())

    def refuse(*_args, **_kwargs):
        raise nr.ImageMemoryError("simulated budget refusal")

    monkeypatch.setattr(nr, "_restore_with_session", refuse)
    with pytest.raises(nr.ImageMemoryError, match="budget refusal"):
        nr.run_neural_restoration(
            np.zeros((8, 8, 3), dtype=np.uint8), MODEL, scale_factor=4, device="cpu"
        )


def test_raster_budget_compares_request_to_free_memory(monkeypatch):
    monkeypatch.setattr(nr, "_available_host_bytes", lambda: 1_000)
    with pytest.raises(nr.ImageMemoryError, match="available"):
        nr._check_raster_budget((100, 100, 3))

    monkeypatch.setattr(nr, "_available_host_bytes", lambda: 10**12)
    nr._check_raster_budget((100, 100, 3))

    # Unknown free memory must not reject legitimate work.
    monkeypatch.setattr(nr, "_available_host_bytes", lambda: None)
    nr._check_raster_budget((10**6, 10**6, 3))


def test_opencv_fallback_does_not_alias_or_mutate_the_source():
    source = np.random.default_rng(1).integers(0, 256, (18, 24, 3), dtype=np.uint8)
    before = source.copy()

    output = nr._opencv_fallback(source, MODEL, scale_factor=2)

    assert output is not source
    np.testing.assert_array_equal(source, before)
    assert output.shape == (36, 48, 3) and output.dtype == np.uint8


def test_tiled_in_place_accumulation_preserves_pixels(monkeypatch):
    _install(monkeypatch, FakeSession(scale=4, tile=2))
    source = np.random.default_rng(7).integers(0, 256, (3, 3, 3), dtype=np.uint8)

    restored, info = nr._restore_with_session(FakeSession(scale=4, tile=2), source, 4, MODEL)

    assert info["tiled"] is True and info["graph_scale"] == 4
    assert restored.shape == (12, 12, 3)
    # BGR->RGB->graph->RGB->BGR round trip at 4x must not shift a pixel.
    assert np.abs(restored.astype(int) - np.repeat(np.repeat(source, 4, 0), 4, 1)).max() <= 1


def test_color_grading_in_place_math_does_not_mutate_source():
    from modules.image.color_engine import apply_color_grading

    source = np.random.default_rng(11).integers(0, 256, (40, 60, 3), dtype=np.uint8)
    before = source.copy()
    graded = apply_color_grading(
        source, lift=0.05, gamma=1.2, gain=1.1, saturation=1.1
    )
    np.testing.assert_array_equal(source, before)
    assert graded.shape == source.shape and graded.dtype == np.uint8


def test_gaussian_noise_is_chunked_and_preserves_input():
    from modules.image.augmentor import add_gaussian_noise

    # Wider than the strip budget, so the noise is generated in multiple blocks.
    image = np.full((1_000, 1_024, 3), 120, dtype=np.uint8)
    before = image.copy()
    noisy = add_gaussian_noise(image, sigma=8.0)

    np.testing.assert_array_equal(image, before)
    assert noisy.shape == image.shape and noisy.dtype == np.uint8
    assert np.any(noisy != image)
