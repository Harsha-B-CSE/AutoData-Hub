"""Speech enhancement for uploaded files and completed microphone recordings."""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

import numpy as np

from core.schema_inference import ExecutionStatus, ModuleResult, TransformationAction, TransformResult
from modules.voice import enhancer_sota
from modules.voice.audio_loader import load_audio_with_metadata, resample_frames
from modules.voice.audio_metrics import evaluate_audio_telemetry
from modules.voice.enhancer_sota import SAMPLE_RATE, VoiceEnhancementError
from modules.voice.studio_tuner import apply_studio_mastering_chain


@dataclass
class VoiceTransformResult(TransformResult):
    transformed_audio: np.ndarray | None = None
    sample_rate: int = SAMPLE_RATE
    step_queue: list[dict] = field(default_factory=list)
    execution_time_ms: float = 0.0
    execution_timing: dict = field(default_factory=dict)
    module_result: ModuleResult | None = None


def enhance_voice(audio_source: Any, sample_rate: int | None = None, *, preserve_format: bool = False,
                  channel_axis: int | None = None, dataset_version: str = "audio_upload") -> VoiceTransformResult:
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
    output, mastering = apply_studio_mastering_chain(enhanced, loaded.sample_rate,
                                                      channel_axis=1 if enhanced.ndim == 2 else None)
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

    metrics = {**inference, "raw": measure(raw), "enhanced": measure(output), "mastering": mastering,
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
                   "Applied an 80 Hz high-pass and peak-constrained loudness normalization (-1 dBTP)."],
        module_result=ModuleResult.success("voice_enhancement", dataset_version, metrics,
                                           {"step_queue": queue, "execution_timing_ms": timing}),
        metadata={"filename": loaded.filename, "metrics": metrics},
    )


AudioTransformResult = VoiceTransformResult
process_voice_audio = run_voice_pipeline = enhance_voice
