"""OOM resilience tests for Image, Voice, and Video modalities."""

from __future__ import annotations

import numpy as np
import pytest
from unittest.mock import patch, MagicMock, PropertyMock

import cv2


class TestONNXRuntimeProviderOptions:
    """Tests for ONNX Runtime provider_options length matching."""

    def test_create_onnx_session_provider_options_length_matches_providers(self):
        """_create_onnx_session should build provider_options with same length as providers."""
        from modules.image.gpu_manager import _create_onnx_session

        # Mock onnxruntime to capture the arguments passed to InferenceSession
        mock_session = MagicMock()
        mock_session.get_providers.return_value = ["CUDAExecutionProvider", "CPUExecutionProvider"]

        with patch("onnxruntime.InferenceSession", return_value=mock_session) as mock_ort, \
             patch("onnxruntime.get_available_providers", return_value=["CUDAExecutionProvider", "CPUExecutionProvider"]), \
             patch("onnxruntime.SessionOptions"), \
             patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.get_device_properties"):

            # Create a dummy model file
            import tempfile
            from pathlib import Path
            with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
                f.write(b"dummy")
                model_path = f.name

            try:
                # Call with both CUDA and CPU providers
                providers = ("CUDAExecutionProvider", "CPUExecutionProvider")
                _create_onnx_session(model_path, providers)

                # Verify InferenceSession was called with matching provider_options length
                call_args = mock_ort.call_args
                assert call_args is not None
                providers_passed = call_args.kwargs["providers"]
                provider_options_passed = call_args.kwargs["provider_options"]

                assert len(providers_passed) == len(provider_options_passed), (
                    f"providers length ({len(providers_passed)}) != provider_options length "
                    f"({len(provider_options_passed)})"
                )
                assert providers_passed == ["CUDAExecutionProvider", "CPUExecutionProvider"]
                assert provider_options_passed[0] != {}  # CUDA options should be non-empty
                assert provider_options_passed[1] == {}  # CPU options should be empty dict
            finally:
                Path(model_path).unlink(missing_ok=True)

    def test_create_onnx_session_cpu_only_provider_options(self):
        """_create_onnx_session with CPU-only providers should handle provider_options correctly."""
        from modules.image.gpu_manager import _create_onnx_session

        mock_session = MagicMock()
        mock_session.get_providers.return_value = ["CPUExecutionProvider"]

        with patch("onnxruntime.InferenceSession", return_value=mock_session) as mock_ort, \
             patch("onnxruntime.get_available_providers", return_value=["CPUExecutionProvider"]), \
             patch("onnxruntime.SessionOptions"), \
             patch("torch.cuda.is_available", return_value=False):

            import tempfile
            from pathlib import Path
            with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
                f.write(b"dummy")
                model_path = f.name

            try:
                providers = ("CPUExecutionProvider",)
                _create_onnx_session(model_path, providers)

                call_args = mock_ort.call_args
                assert call_args is not None
                providers_passed = call_args.kwargs["providers"]
                provider_options_passed = call_args.kwargs["provider_options"]

                assert len(providers_passed) == len(provider_options_passed)
                assert providers_passed == ["CPUExecutionProvider"]
                assert provider_options_passed == [{}]
            finally:
                Path(model_path).unlink(missing_ok=True)

    def test_create_onnx_session_cuda_only_provider_options(self):
        """_create_onnx_session with CUDA-only providers should handle provider_options correctly."""
        from modules.image.gpu_manager import _create_onnx_session

        mock_session = MagicMock()
        mock_session.get_providers.return_value = ["CUDAExecutionProvider"]

        with patch("onnxruntime.InferenceSession", return_value=mock_session) as mock_ort, \
             patch("onnxruntime.get_available_providers", return_value=["CUDAExecutionProvider", "CPUExecutionProvider"]), \
             patch("onnxruntime.SessionOptions"), \
             patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.get_device_properties"):

            import tempfile
            from pathlib import Path
            with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
                f.write(b"dummy")
                model_path = f.name

            try:
                providers = ("CUDAExecutionProvider",)
                _create_onnx_session(model_path, providers)

                call_args = mock_ort.call_args
                assert call_args is not None
                providers_passed = call_args.kwargs["providers"]
                provider_options_passed = call_args.kwargs["provider_options"]

                assert len(providers_passed) == len(provider_options_passed)
                assert providers_passed == ["CUDAExecutionProvider"]
                assert provider_options_passed[0] != {}  # CUDA options should be non-empty
            finally:
                Path(model_path).unlink(missing_ok=True)


class TestImageOOMResilience:
    """Tests for Image neural restoration OOM handling."""

    def test_opencv_fallback_handles_cv2_resize_oom(self):
        """_opencv_fallback should catch cv2.error on resize and return valid 1x image."""
        from modules.image.neural_restoration import _opencv_fallback

        # Create a large image that would exceed the 24 MB cap when upscaled
        large_img = np.random.randint(0, 255, (3000, 4000, 3), dtype=np.uint8)

        # Mock cv2.resize to raise cv2.error (simulating OOM)
        with patch("cv2.resize", side_effect=cv2.error("OutOfMemoryError")):
            result = _opencv_fallback(large_img, "Real-ESRGAN (4x Super-Res)", scale_factor=4)

        # Should return a valid image (denoised/sharpened at 1x)
        assert isinstance(result, np.ndarray)
        assert result.dtype == np.uint8
        assert result.shape == large_img.shape  # 1x resolution
        assert result.size > 0

    def test_opencv_fallback_caps_large_output(self):
        """_opencv_fallback should cap output dimensions to ~24 MB for large inputs."""
        from modules.image.neural_restoration import _opencv_fallback

        # Create an image that would produce >24 MB when upscaled 4x
        # 2000x3000 * 4x = 8000x12000 = 96M pixels * 3 = 288 MB > 24 MB cap
        img = np.random.randint(0, 255, (2000, 3000, 3), dtype=np.uint8)

        # Mock cv2.resize to verify it's called with capped dimensions
        with patch("cv2.resize", return_value=np.zeros((4000, 6000, 3), dtype=np.uint8)) as mock_resize:
            result = _opencv_fallback(img, "Real-ESRGAN (4x Super-Res)", scale_factor=4)

        # Should have called resize with capped dimensions (not full 4x)
        mock_resize.assert_called_once()
        called_args = mock_resize.call_args[0]
        assert called_args[1][0] <= 4000  # width capped
        assert called_args[1][1] <= 4000  # height capped
        assert isinstance(result, np.ndarray)

    def test_restore_with_session_enforces_tiling_on_large_images(self):
        """_restore_with_session should use tiled inference for images > 512px."""
        from modules.image.neural_restoration import _restore_with_session

        # Create a mock ONNX session
        mock_session = MagicMock()
        mock_input = MagicMock()
        mock_input.shape = [1, 3, -1, -1]  # Dynamic shape
        mock_input.type = "tensor(float)"
        mock_output = MagicMock()
        mock_output.name = "output"
        mock_session.get_inputs.return_value = [mock_input]
        mock_session.get_outputs.return_value = [mock_output]

        # Mock session.run to return a valid output tensor
        def mock_run(output_names, input_feed):
            # Input shape: [1, 3, H, W] -> Output shape: [1, 3, H*scale, W*scale]
            input_tensor = input_feed[mock_input.name]
            _, _, h, w = input_tensor.shape
            scale = 4  # 4x super-resolution
            return [np.random.rand(1, 3, h * scale, w * scale).astype(np.float32)]

        mock_session.run.side_effect = mock_run

        # Test with large image (1024x1024 > 512)
        large_img = np.random.randint(0, 255, (1024, 1024, 3), dtype=np.uint8)

        # This should not raise and should use forced tiling
        with patch("modules.image.neural_restoration._check_raster_budget"):
            result, metadata = _restore_with_session(
                mock_session, large_img, scale_factor=4, model_name="Real-ESRGAN (4x Super-Res)"
            )

        assert isinstance(result, np.ndarray)
        assert result.shape == (1024 * 4, 1024 * 4, 3)  # 4x output
        assert metadata["tiled"] is True
        assert metadata["tile_blending"] == "hann_2d"


class TestVoiceOOMResilience:
    """Tests for Voice enhancer WinError 1455 handling."""

    def test_safe_load_model_handles_winerror_1455(self):
        """_safe_load_model should catch WinError 1455 and fall back to CPU."""
        from modules.voice.enhancer_sota import _safe_load_model, VoiceEnhancementError

        # Mock the checkpoint files to exist
        with patch("pathlib.Path.read_text", return_value="last_best_checkpoint.pt"), \
             patch("pathlib.Path.is_file", return_value=True), \
             patch("clearvoice.ClearVoice") as mock_clearvoice:

            # First call raises WinError 1455, second succeeds (CPU fallback)
            mock_engine = MagicMock()
            mock_network = MagicMock()
            mock_network.name = "MossFormer2_SE_48K"
            mock_param = MagicMock()
            mock_param.device.type = "cpu"
            mock_network.model.parameters.return_value = iter([mock_param])
            mock_engine.models = [mock_network]
            
            call_count = [0]
            def side_effect(*args, **kwargs):
                call_count[0] += 1
                if call_count[0] == 1:
                    raise OSError("[WinError 1455] The paging file is too small for this operation to complete")
                return mock_engine
            
            mock_clearvoice.side_effect = side_effect

            # Should not raise, should fall back to CPU
            infer_fn = _safe_load_model("cuda")
            assert call_count[0] == 2  # Called twice: once CUDA (fails), once CPU (succeeds)

    def test_safe_load_model_handles_cublas_dll_error(self):
        """_safe_load_model should catch cublas DLL load errors and fall back to CPU."""
        from modules.voice.enhancer_sota import _safe_load_model

        with patch("pathlib.Path.read_text", return_value="last_best_checkpoint.pt"), \
             patch("pathlib.Path.is_file", return_value=True), \
             patch("clearvoice.ClearVoice") as mock_clearvoice:

            mock_engine = MagicMock()
            mock_network = MagicMock()
            mock_network.name = "MossFormer2_SE_48K"
            mock_param = MagicMock()
            mock_param.device.type = "cpu"
            mock_network.model.parameters.return_value = iter([mock_param])
            mock_engine.models = [mock_network]
            
            call_count = [0]
            def side_effect(*args, **kwargs):
                call_count[0] += 1
                if call_count[0] == 1:
                    raise OSError("[WinError 1455] cublas64_13.dll: The paging file is too small")
                return mock_engine
            
            mock_clearvoice.side_effect = side_effect

            infer_fn = _safe_load_model("cuda")
            assert call_count[0] == 2

    def test_enhance_chunks_fallback_on_cuda_dll_error(self):
        """_enhance_chunks should fall back to CPU when CUDA DLL load fails."""
        from modules.voice.enhancer_sota import _enhance_chunks

        audio = np.random.randn(48000).astype(np.float32)  # 1 second at 48kHz

        with patch("modules.voice.enhancer_sota.resolve_execution_device", 
                   return_value={"device": "cuda", "device_name": "RTX 2050", "vram_total_bytes": 4_000_000_000}), \
             patch("modules.voice.enhancer_sota._load_model") as mock_load_model:

            mock_infer = MagicMock(return_value=np.zeros(48000, dtype=np.float32))
            mock_load_model.side_effect = [
                OSError("[WinError 1455] The paging file is too small"),  # First call (CUDA) fails
                mock_infer  # Second call (CPU fallback) succeeds
            ]

            # Should not raise VoiceEnhancementError
            result, info = _enhance_chunks(audio)
            assert isinstance(result, np.ndarray)
            assert result.shape == audio.shape


class TestVideoOOMResilience:
    """Tests for Video Tier-2 OOM fallback to Tier-1."""

    def _make_test_video(self, width=1920, height=1080, frames=30, tmp_path=None):
        """Create a test video file."""
        if tmp_path is None:
            import tempfile
            tmp_path = Path(tempfile.mktemp(suffix=".mp4"))
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(tmp_path), fourcc, 30.0, (width, height))
        for i in range(frames):
            frame = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
            out.write(frame)
        out.release()
        return tmp_path

    def test_tier2_fallback_on_neural_workspace_exceeds_ram(self, tmp_path):
        """Video pipeline should fall back to Tier-1 when neural workspace exceeds RAM."""
        from modules.video.pipeline_video import process_video_pipeline

        video_path = self._make_test_video(width=1920, height=1080, frames=10, tmp_path=tmp_path / "test.mp4")

        # Mock _available_host_bytes to return very low available memory
        with patch("modules.video.pipeline_video._available_host_bytes", return_value=100_000_000):  # 100 MB
            result = process_video_pipeline(
                video_path,
                processing_tier="tier2",
                neural_model="Real-ESRGAN (4x Super-Res)",
                max_dimension=1080,
                memory_budget_bytes=500_000_000,
                output_path=None,  # Analysis mode
            )

        # Should complete successfully with Tier-1 fallback
        assert result.status.value in ("success", "partial")
        assert result.module_result is not None
        assert result.module_result.metrics["processing_tier"] == "tier2"
        assert result.module_result.metrics["neural_applied"] is False
        assert "neural_workspace_exceeds_available_ram" in str(result.module_result.metrics.get("neural_fallback_reason", ""))

    def test_tier2_fallback_on_memory_error_during_inference(self, tmp_path):
        """Video pipeline should fall back to Tier-1 when MemoryError occurs during neural inference."""
        from modules.video.pipeline_video import process_video_pipeline

        video_path = self._make_test_video(width=1920, height=1080, frames=10, tmp_path=tmp_path / "test2.mp4")

        # Mock run_neural_restoration to raise MemoryError on first call
        call_count = [0]
        def mock_run_neural(*args, **kwargs):
            call_count[0] += 1
            if call_count[0] == 1:
                raise MemoryError("Unable to allocate 23.7 MiB for float32 tensor")
            # Subsequent calls shouldn't happen because restore=False after first failure
            return {"neural_applied": False, "fallback_reason": "out_of_memory"}

        with patch("modules.image.neural_restoration.run_neural_restoration", side_effect=mock_run_neural), \
             patch("modules.video.pipeline_video._check_video_neural_budget", return_value=True), \
             patch("modules.image.neural_restoration.get_neural_model_status", 
                   return_value={"weights_available": True, "integrity_valid": True}):
            
            result = process_video_pipeline(
                video_path,
                processing_tier="tier2",
                neural_model="Real-ESRGAN (4x Super-Res)",
                max_dimension=1080,
                memory_budget_bytes=2_000_000_000,
                output_path=None,
            )

        # Should complete successfully with Tier-1 fallback
        assert result.status.value in ("success", "partial")
        assert result.module_result.metrics["neural_applied"] is False
        assert "out_of_memory" in str(result.module_result.metrics.get("neural_fallback_reason", ""))

    def test_tier2_video_deliverables_always_published(self, tmp_path):
        """Video deliverables should be published even when Tier-2 falls back to Tier-1."""
        from modules.video.pipeline_video import process_video_pipeline

        video_path = self._make_test_video(width=1920, height=1080, frames=10, tmp_path=tmp_path / "test3.mp4")
        output_path = tmp_path / "output.mp4"

        with patch("modules.video.pipeline_video._available_host_bytes", return_value=100_000_000):
            result = process_video_pipeline(
                video_path,
                processing_tier="tier2",
                neural_model="Real-ESRGAN (4x Super-Res)",
                max_dimension=1080,
                memory_budget_bytes=500_000_000,
                output_path=output_path,
            )

        # Should complete and produce output file
        assert result.status.value in ("success", "partial")
        assert output_path.exists()
        assert output_path.stat().st_size > 0

    def test_check_video_neural_budget_detects_large_workspace(self):
        """_check_video_neural_budget should return False for large workspaces."""
        from modules.video.pipeline_video import _check_video_neural_budget

        # 1080p frame, 4x scale = 4320x2160 float32 = ~108 MB per tensor
        # With 3x safety factor = ~324 MB
        with patch("modules.video.pipeline_video._available_host_bytes", return_value=200_000_000):  # 200 MB available
            result = _check_video_neural_budget(1080, 1920, 4, 500_000_000)
            assert result is False  # Should fail budget check (exceeds available RAM)

        # With plenty of RAM AND large enough budget
        with patch("modules.video.pipeline_video._available_host_bytes", return_value=8_000_000_000):  # 8 GB
            result = _check_video_neural_budget(1080, 1920, 4, 3_000_000_000)  # 3 GB budget
            assert result is True  # Should pass budget check


class TestCrossModalityMemoryIsolation:
    """Tests that OOM in one modality doesn't crash others."""

    def test_image_oom_does_not_crash_voice_import(self):
        """Simulating Image OOM should not affect Voice module imports."""
        # This test verifies modules can be imported independently
        from modules.image.neural_restoration import _opencv_fallback
        from modules.voice.enhancer_sota import _safe_load_model
        from modules.video.pipeline_video import _check_video_neural_budget

        assert callable(_opencv_fallback)
        assert callable(_safe_load_model)
        assert callable(_check_video_neural_budget)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
