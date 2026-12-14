"""Speech enhancement for uploaded files and completed microphone recordings."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from time import perf_counter
from typing import Any

import numpy as np

from core.schema_inference import ExecutionStatus, ModuleResult, TransformationAction, TransformResult
from modules.voice import enhancer_sota
from modules.voice.audio_loader import load_audio_with_metadata, resample_frames
from modules.voice.audio_metrics import evaluate_audio_telemetry
from modules.voice.enhancer_sota import SAMPLE_RATE, VoiceEnhancementError
from modules.voice.studio_tuner import apply_broadcast_mastering, apply_studio_mastering_chain


@dataclass
class VoiceTransformResult(TransformResult):
    transformed_audio: np.ndarray | None = None
    sample_rate: int = SAMPLE_RATE
    step_queue: list[dict] = field(default_factory=list)
    execution_time_ms: float = 0.0
    execution_timing: dict = field(default_factory=dict)
    module_result: ModuleResult | None = None


def enhance_voice(audio_source: Any, sample_rate: int | None = None, *, preserve_format: bool = False,
                  channel_axis: int | None = None, dataset_version: str = "audio_upload",
                  target_lufs: float = -16.0, true_peak_dbtp: float = -1.0,
                  enable_vad_gate: bool = True) -> VoiceTransformResult:
    """Return mono 48 kHz speech by default, or retain the source rate and channel layout."""
    started = perf_counter()
    if isinstance(audio_source, tuple) and len(audio_source) == 2 and isinstance(audio_source[0], np.ndarray):
        audio_source, sample_rate = audio_source
    loaded = load_audio_with_metadata(audio_source, None if preserve_format else SAMPLE_RATE,
                                      sample_rate=sample_rate, preserve_channels=preserve_format,
                                      channel_axis=channel_axis)
    raw = loaded.waveform
    model_input = resample_frames(raw, loaded.sample_rate, SAMPLE_RATE)
    decoded = perf_counter()
    enhanced, inference = enhancer_sota.enhance_waveform(model_input)
    if enhanced.shape != model_input.shape:
        raise VoiceEnhancementError("Enhancement changed the number of frames or channels.")
    inferred = perf_counter()

    # Limit at the delivery rate: a resampler after the limiter could create new intersample peaks.
    enhanced = resample_frames(enhanced, SAMPLE_RATE, loaded.sample_rate)[:len(raw)]
    if len(enhanced) < len(raw):
        padding = [(0, len(raw) - len(enhanced))] + [(0, 0)] * (enhanced.ndim - 1)
        enhanced = np.pad(enhanced, padding, mode="edge")
    output, mastering = apply_broadcast_mastering(
        enhanced, loaded.sample_rate, target_lufs=target_lufs,
        true_peak_dbtp=true_peak_dbtp, enable_vad_gate=enable_vad_gate)
    mastered = perf_counter()

    # Blind metrics allocate a full spectrogram. Benchmark the same contiguous
    # interval on both signals without making long-file memory depend on its length.
    frames = min(len(raw), 15 * loaded.sample_rate)
    offset = (len(raw) - frames) // 2
    def measure(samples: np.ndarray) -> dict:
        window = samples[offset:offset + frames]
        if window.ndim == 2:
            window = window.mean(axis=1, dtype=np.float32)
        return evaluate_audio_telemetry(window, loaded.sample_rate)

    input_sha256 = hashlib.sha256(np.ascontiguousarray(raw, dtype=np.float32).tobytes()).hexdigest()
    metrics = {**inference, "raw": measure(raw), "enhanced": measure(output), "mastering": mastering,
               "input_sha256": input_sha256,
               "lufs_before": mastering.get("input_lufs"), "lufs_after": mastering.get("output_lufs"),
               "true_peak_dbtp": mastering.get("output_true_peak_dbtp"),
               "vad_speech_ratio": mastering.get("vad_speech_ratio"),
               "input_sample_rate": loaded.source_sample_rate, "output_sample_rate": loaded.sample_rate,
               "input_channels": loaded.source_channels, "output_channels": 1 if output.ndim == 1 else output.shape[1],
               "output_frames": len(output), "decoder": loaded.decoder,
               "telemetry_start_frame": offset, "telemetry_frames": frames}
    finished = perf_counter()
    times = [started, decoded, inferred, mastered, finished]
    stages = ("ingestion", "speech_enhancement", "mastering", "telemetry")
    timing = {stage: (end - begin) * 1000 for stage, begin, end in zip(stages, times, times[1:])}
    timing["total"] = (finished - started) * 1000
    queue = [{"step": stage, "elapsed_ms": timing[stage], "status": "complete"} for stage in stages]
    actions = [TransformationAction(i, "voice", stage, [], params) for i, (stage, params) in enumerate(zip(
        stages, ({"rate": SAMPLE_RATE}, inference, mastering, {"frames": frames, "start_frame": offset})
    ), start=1)]
    if preserve_format and loaded.source_channel_axis == 0:
        output = output.T
    return VoiceTransformResult(
        status=ExecutionStatus.SUCCESS, transformed_audio=np.ascontiguousarray(output, dtype=np.float32),
        sample_rate=loaded.sample_rate, applied_actions=actions, step_queue=queue,
        execution_time_ms=timing["total"], execution_timing=timing,
        audit_log=[f"Enhanced with {inference['model']} on {inference['device']}.",
                   "Applied broadcast mastering: VAD noise conditioning, 75 Hz high-pass, "
                   "+1.5 dB air shelf, LUFS normalization and a -1 dBTP true-peak limiter."],
        module_result=ModuleResult.success("voice_enhancement", dataset_version, metrics,
                                           {"step_queue": queue, "execution_timing_ms": timing}),
        metadata={"filename": loaded.filename, "metrics": metrics},
    )


def _optional_float(value: Any) -> float | None:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def build_voice_lineage_manifest(result: Any = None, *, metrics: dict | None = None,
                                 input_sha256: str | None = None,
                                 sample_rate: int | None = None) -> Any:
    """Build a ``PipelineManifest`` (modality ``voice``) for one voice run."""

    from core.lineage import PipelineManifest

    resolved: dict = dict(metrics or {})
    if isinstance(result, dict) and not resolved:
        resolved = dict(result)
        result = None
    if result is not None and not resolved:
        module_result = getattr(result, "module_result", None)
        resolved = dict(getattr(module_result, "metrics", {}) or {})
    mastering = dict(resolved.get("mastering") or {})
    raw_metrics = dict(resolved.get("raw") or {})
    enhanced_metrics = dict(resolved.get("enhanced") or {})

    snr_delta = None
    if raw_metrics.get("snr_db") is not None and enhanced_metrics.get("snr_db") is not None:
        snr_delta = float(enhanced_metrics["snr_db"]) - float(raw_metrics["snr_db"])
    elif mastering.get("snr_gain_db") is not None:
        snr_delta = _optional_float(mastering.get("snr_gain_db"))

    lufs_before = _optional_float(
        mastering.get("input_lufs", resolved.get("lufs_before", raw_metrics.get("lufs_est")))
    )
    lufs_after = _optional_float(
        mastering.get("output_lufs", resolved.get("lufs_after", enhanced_metrics.get("lufs_est")))
    )
    resolved_sha = str(
        input_sha256
        or resolved.get("input_sha256")
        or mastering.get("input_sha256")
        or ""
    )
    if not resolved_sha and result is not None and getattr(result, "transformed_audio", None) is not None:
        resolved_sha = hashlib.sha256(
            np.ascontiguousarray(result.transformed_audio, dtype=np.float32).tobytes()
        ).hexdigest()
    target_lufs = _optional_float(mastering.get("target_lufs", -16.0))
    true_peak_ceiling = _optional_float(
        mastering.get("target_true_peak_dbtp", mastering.get("true_peak_dbtp_ceiling", -1.0))
    )
    enable_vad_gate = bool(mastering.get("enable_vad_gate", True))
    resolved_rate = sample_rate or resolved.get("output_sample_rate") or getattr(result, "sample_rate", None)
    snippet = (
        "from modules.voice.pipeline_voice import enhance_voice\n"
        "result = enhance_voice(audio, sample_rate, "
        f"target_lufs={target_lufs!r}, true_peak_dbtp={true_peak_ceiling!r}, "
        f"enable_vad_gate={enable_vad_gate!r})"
    )
    return PipelineManifest(
        modality="voice",
        input_sha256=resolved_sha,
        parameters={
            "model": str(resolved.get("model") or "MossFormer2_SE_48K"),
            "target_lufs": target_lufs,
            "true_peak_dbtp": true_peak_ceiling,
            "enable_vad_gate": enable_vad_gate,
            "sample_rate": int(resolved_rate) if resolved_rate else None,
        },
        quality_delta={
            "snr_delta_db": snr_delta,
            "lufs_before": lufs_before,
            "lufs_after": lufs_after,
            "true_peak_dbtp": _optional_float(mastering.get("output_true_peak_dbtp")),
            "vad_speech_ratio": _optional_float(mastering.get("vad_speech_ratio")),
        },
        reproducible_snippet=snippet,
    )


AudioTransformResult = VoiceTransformResult
process_voice_audio = run_voice_pipeline = enhance_voice
