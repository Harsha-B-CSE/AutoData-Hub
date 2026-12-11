"""Report the PyTorch device used by the voice engine, independently of ONNX."""

from modules.voice.enhancer_sota import resolve_execution_device

__all__ = ["resolve_execution_device"]
