"""Decoupled Video Processing Core for AutoData-Hub."""

from .color_engine_video import (
    DEFAULT_EMA_ALPHA,
    TemporalColorStabilizer,
    apply_temporal_color_balance,
)
from .keyframe_extractor import (
    MAX_MEMORY_BUDGET_BYTES,
    ExtractedKeyframe,
    VideoMetadata,
    extract_keyframes,
    iter_video_frames,
    open_video_source,
    probe_video_metadata,
)
from .pipeline_video import (
    VideoTransformResult,
    build_video_lineage_manifest,
    process_video_pipeline,
)
from .scene_detector import (
    DEFAULT_SCENE_CUT_THRESHOLD,
    SceneCut,
    compare_histograms_pearson,
    compute_hsv_histogram,
    detect_scenes,
)
from .temporal_blur import (
    MotionCompensatedTemporalFilter,
    analyze_video_blur,
    classify_temporal_blur,
    compute_farneback_flow_magnitude,
)
from .video_encoder import compute_adaptive_crf, compute_motion_complexity_tier

__all__ = [
    "DEFAULT_EMA_ALPHA",
    "DEFAULT_SCENE_CUT_THRESHOLD",
    "MAX_MEMORY_BUDGET_BYTES",
    "ExtractedKeyframe",
    "MotionCompensatedTemporalFilter",
    "SceneCut",
    "TemporalColorStabilizer",
    "VideoMetadata",
    "VideoTransformResult",
    "analyze_video_blur",
    "apply_temporal_color_balance",
    "build_video_lineage_manifest",
    "classify_temporal_blur",
    "compare_histograms_pearson",
    "compute_adaptive_crf",
    "compute_farneback_flow_magnitude",
    "compute_hsv_histogram",
    "compute_motion_complexity_tier",
    "detect_scenes",
    "extract_keyframes",
    "iter_video_frames",
    "open_video_source",
    "probe_video_metadata",
    "process_video_pipeline",
]
