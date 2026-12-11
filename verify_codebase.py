"""Automated peer-review codebase verification script for AutoData-Hub."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _check_directory_integrity() -> None:
    required_dirs = [
        "core",
        "modules/tabular",
        "modules/health_audit",
        "modules/privacy",
        "modules/imputation",
        "modules/anomaly",
        "modules/script_gen",
        "modules/image",
        "modules/voice",
        "modules/video",
        "ui/tabs",
        "ui/tabs_image",
        "ui/tabs_voice",
        "ui/tabs_video",
        "backend",
        "tests",
    ]
    for rel in required_dirs:
        target = ROOT / rel
        assert target.is_dir(), f"Missing required directory: {rel}"

    for rel_file in [
        "app.py",
        "ui/utils_ux.py",
        "modules/image/gpu_manager.py",
        "modules/image/color_engine.py",
        "modules/voice/enhancer_sota.py",
        "utils/setup_voice_models.py",
        "modules/video/keyframe_extractor.py",
        "modules/video/scene_detector.py",
        "modules/video/temporal_blur.py",
        "modules/video/color_engine_video.py",
        "modules/video/pipeline_video.py",
    ]:
        assert (ROOT / rel_file).is_file(), f"Missing required file: {rel_file}"


def _check_math_and_baselines() -> None:
    from modules.anomaly.calibrator import calibrate_ensemble_scores
    from modules.health_audit.auditor import EPSILON, audit_dataset_health
    from modules.image.color_engine import (
        COLOR_GRADING_PRESETS,
        apply_auto_white_balance,
        apply_color_grading,
    )
    from modules.image.neural_restoration import MODEL_REGISTRY
    from modules.video.scene_detector import (
        DEFAULT_SCENE_CUT_THRESHOLD,
        detect_scenes,
    )
    from modules.voice.audio_metrics import compute_sisdr

    # 1. CleanML Q-score epsilon & empty dataframe safety
    assert EPSILON == 1e-9
    empty_res = audit_dataset_health(pd.DataFrame())
    zero_col_res = audit_dataset_health(pd.DataFrame(index=pd.RangeIndex(3)))
    assert np.isfinite(empty_res.metrics["quality_score"])
    assert np.isfinite(zero_col_res.metrics["quality_score"])

    # 2. Quantile / consensus anomaly calibration (V >= 2/3)
    scores = np.column_stack([np.linspace(0, 1, 20), np.linspace(0, 1, 20), np.linspace(0, 1, 20)])
    flags, probs, _ = calibrate_ensemble_scores(
        scores, threshold_mode="fixed_quantile", contamination=0.1, min_vote_ratio=0.66
    )
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert flags[-1] == 1 and flags[0] == 0

    # 3. SI-SDR zero-mean & epsilon floor
    indices = np.arange(1600, dtype=np.float32)
    tone = np.sin(2.0 * np.pi * 440.0 * indices / 16000.0).astype(np.float32)
    assert compute_sisdr(tone, tone + 0.25) > 100.0
    assert compute_sisdr(np.zeros(1600, dtype=np.float32), np.zeros(1600, dtype=np.float32)) == 0.0

    # 4. HSV histogram correlation threshold < 0.65
    assert DEFAULT_SCENE_CUT_THRESHOLD == 0.65
    f_red = np.full((32, 32, 3), (10, 20, 220), dtype=np.uint8)
    f_blue = np.full((32, 32, 3), (220, 20, 10), dtype=np.uint8)
    scene_res = detect_scenes([f_red, f_red, f_blue])
    assert scene_res["scene_cut_indices"] == [2]

    # 5. Vision registry & Color engine presets
    for expected in ("NAFNet", "Restormer", "Real-ESRGAN", "DarkIR"):
        assert any(expected in key for key in MODEL_REGISTRY), f"Missing {expected} in MODEL_REGISTRY"
    assert set(COLOR_GRADING_PRESETS) == {
        "Custom",
        "🎬 Teal & Orange",
        "📻 Vintage Film",
        "❄️ Cold Cyberpunk",
    }
    balanced = apply_auto_white_balance(f_red, method="gray_world")
    graded = apply_color_grading(balanced, preset="🎬 Teal & Orange")
    assert graded.shape == f_red.shape


def _check_framework_boundary() -> None:
    presentation = ("streamlit", "streamlit_webrtc", "fastapi", "ui", "backend.api")
    for pkg_root in (ROOT / "core", ROOT / "modules"):
        for py_file in pkg_root.rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                    names = [node.module, *(f"{node.module}.{alias.name}" for alias in node.names)]
                else:
                    continue
                for name in names:
                    assert not any(name == p or name.startswith(p + ".") for p in presentation), (
                        f"Framework leakage: {py_file.relative_to(ROOT)}:{node.lineno} imports {name}"
                    )


def _check_hardware_and_ux_headers() -> None:
    import modules.image.gpu_manager as gpu_manager
    import ui.utils_ux as utils_ux

    gpu_src = inspect.getsource(gpu_manager)
    assert "_bounded_resource_cache" in gpu_src
    assert "get_cached_hardware_context" in gpu_src
    assert "torch.cuda.is_available()" in gpu_src
    assert "get_available_providers()" in gpu_src
    assert "torch.set_num_threads" in gpu_src
    assert "torch.cuda.amp.autocast" in gpu_src

    assert callable(utils_ux.render_tab_guidance_header)

    tab_files = [
        "ui/tabs/tab_audit.py",
        "ui/tabs/tab_privacy.py",
        "ui/tabs/tab_impute.py",
        "ui/tabs/tab_anomaly.py",
        "ui/tabs/tab_export.py",
        "ui/tabs_image/tab_sharpness.py",
        "ui/tabs_image/tab_restoration.py",
        "ui/tabs_image/tab_color_grading.py",
        "ui/tabs_image/tab_export.py",
        "ui/tabs_voice/tab_telemetry.py",
        "ui/tabs_voice/tab_neural_enhancer.py",
        "ui/tabs_voice/main_layout.py",
        "ui/tabs_voice/tab_voice_export.py",
        "ui/tabs_video/tab_video_overview.py",
        "ui/tabs_video/tab_video_quality.py",
        "ui/tabs_video/tab_video_color.py",
        "ui/tabs_video/tab_video_export.py",
    ]
    for rel in tab_files:
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "render_tab_guidance_header(" in text, f"UX header missing in {rel}"


def _check_storage_path_traversal_guards() -> None:
    import tempfile

    from core.dataset_manager import DatasetManager, _resolve_safe_child

    assert callable(_resolve_safe_child)
    with tempfile.TemporaryDirectory() as tmp:
        mgr = DatasetManager(scratch_dir=Path(tmp) / "scratch", output_dir=Path(tmp) / "out")
        sample_df = pd.DataFrame({"x": [1, 2]})
        mgr.create_version(sample_df, version_id="v0_raw")
        for bad_name in ("../escape.txt", "../../secret.csv", "/abs/path.txt", "a\\..\\b.txt"):
            for fn in (
                lambda name=bad_name: mgr.get_scratch_file(name),
                lambda name=bad_name: mgr.save_scratch_file(name, b"data"),
                lambda name=bad_name: mgr.save_deliverable_dataset(sample_df, file_name=name, format="csv"),
                lambda name=bad_name: mgr.save_deliverable_code("x = 1\n", file_name=name),
                lambda name=bad_name: mgr.save_deliverable_report(b"%PDF-1.4", file_name=name),
            ):
                try:
                    fn()
                except ValueError:
                    pass
                else:
                    raise AssertionError(f"Expected ValueError for traversal filename: {bad_name!r}")


def _check_model_registry_and_fallbacks() -> None:
    import os
    import tempfile
    from unittest.mock import patch

    from core.model_registry import ExecutionTier, ModelMeta, ModelRegistry
    from modules.image.neural_restoration import run_neural_restoration
    from modules.voice.enhancer_sota import MODEL_NAME, SAMPLE_RATE, VoiceEnhancementError, enhance_waveform
    from utils.setup_voice_models import MODEL_NAME as PROVISIONED_MODEL

    iso = ModelRegistry.check_onnxruntime_isolation()
    assert iso["isolated"] is True and iso["conflict"] is False, (
        f"Mixed ORT packages detected: {iso['installed_packages']}"
    )

    cache_root = Path.home() / ".cache"
    for key, meta in ModelRegistry.REGISTRY.items():
        assert meta.local_path.as_posix().startswith("storage/models/"), (
            f"Unexpected local_path root for {key}: {meta.local_path}"
        )
        assert cache_root in meta.user_cache_dir.parents or meta.user_cache_dir == cache_root, (
            f"Unexpected user_cache_dir root for {key}: {meta.user_cache_dir}"
        )
        tier = ModelRegistry.resolve_tier(key)
        assert isinstance(tier, ExecutionTier)

    assert ModelRegistry.resolve_tier("unknown") is ExecutionTier.CLASSICAL_FALLBACK
    assert (ROOT / "utils/setup_models.py").is_file()
    assert MODEL_NAME == PROVISIONED_MODEL == "MossFormer2_SE_48K" and SAMPLE_RATE == 48_000
    assert set(ModelRegistry.list_by_modality("voice")) == {MODEL_NAME.lower()}
    assert ModelRegistry.get_meta(MODEL_NAME).pkg_name == "clearvoice"

    # Verify dual-path lookup + non-zero file size guard cleanly
    with tempfile.TemporaryDirectory() as tmp_reg:
        tmp_path = Path(tmp_reg)
        probe_local = tmp_path / "storage" / "models" / "vision" / "probe.onnx"
        probe_cache = tmp_path / "cache"
        probe_local.parent.mkdir(parents=True)
        probe_cache.mkdir(parents=True)
        probe_local.write_bytes(b"")  # 0-byte local must NOT count
        (probe_cache / "empty.onnx").write_bytes(b"")  # 0-byte cache must NOT count

        ModelRegistry.REGISTRY["_verify_dual_probe"] = ModelMeta(
            name="_verify_dual_probe",
            modality="vision",
            local_path=probe_local,
            user_cache_dir=probe_cache,
            pkg_name="onnxruntime",
            description="Dual-path verification probe",
        )
        try:
            assert ModelRegistry.resolve_tier("_verify_dual_probe") is ExecutionTier.CLASSICAL_FALLBACK
            (probe_cache / "valid.onnx").write_bytes(b"weights")
            assert ModelRegistry.resolve_tier("_verify_dual_probe") is ExecutionTier.SOTA_NEURAL
            assert ModelRegistry.resolve_weight_path("_verify_dual_probe") == probe_cache / "valid.onnx"
        finally:
            ModelRegistry.REGISTRY.pop("_verify_dual_probe", None)

    # Vision may fall back; the speech engine must never claim a successful enhancement.
    with tempfile.TemporaryDirectory() as tmp:
        prev_img_dir = os.environ.get("AUTODATA_IMAGE_MODEL_DIR")
        os.environ["AUTODATA_IMAGE_MODEL_DIR"] = tmp
        try:
            img = np.full((32, 32, 3), 100, dtype=np.uint8)
            vis_res = run_neural_restoration(img, model_name="NAFNet (Fast Denoise/Deblur)", scale_factor=1, device="cpu")
            assert vis_res["status"] == "fallback"
            assert vis_res["image_bgr"].shape == img.shape
        finally:
            if prev_img_dir is None:
                os.environ.pop("AUTODATA_IMAGE_MODEL_DIR", None)
            else:
                os.environ["AUTODATA_IMAGE_MODEL_DIR"] = prev_img_dir

        with patch.dict(os.environ, AUTODATA_VOICE_MODEL_DIR=tmp):
            assert ModelRegistry.resolve_tier(MODEL_NAME) is ExecutionTier.UNAVAILABLE
            try:
                enhance_waveform(np.zeros(4800, dtype=np.float32))
            except VoiceEnhancementError as exc:
                assert MODEL_NAME in str(exc) and "utils.setup_voice_models" in str(exc)
            else:
                raise AssertionError("Missing ClearVoice weights must prevent enhancement")


def main() -> None:
    _check_directory_integrity()
    _check_framework_boundary()
    _check_storage_path_traversal_guards()
    _check_math_and_baselines()
    _check_hardware_and_ux_headers()
    _check_model_registry_and_fallbacks()
    print("ALL VERIFICATION CHECKS PASSED (architecture, math baselines, GPU caching, UX headers, model registry).")


if __name__ == "__main__":
    main()
