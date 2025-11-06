"""Core utilities for analysing tinkerbird whistles."""

from .whistle_detection import (
    DEFAULT_BAND,
    DEFAULT_CONTEXT_MS,
    DEFAULT_MAX_DURATION_MS,
    DEFAULT_MAX_GAP_MS,
    DEFAULT_MIN_DURATION_MS,
    DEFAULT_MIN_MEAN_RATIO,
    DEFAULT_MIN_PEAK_RATIO,
    DEFAULT_NORMALIZATION_PERCENTILE,
    DEFAULT_SMOOTHING_MS,
    DEFAULT_THRESHOLD,
    EnvelopeResult,
    FlatWhistleSegment,
    compute_band_envelope,
    detect_segments_from_envelope,
    detect_whistles,
)

from .detection_pipeline import (
    DetectorConfig,
    run_detection,
    run_detection_for_population,
)

from .pitch_tracking import (
    PitchTrackingConfig,
    batch_pitch_for_detected_segments,
    batch_pitch_for_segment_files,
    render_pitch_preview,
    track_pitch_for_samples,
)
from .synthesis import (
    DistributionSpec,
    ManualSynthesisSettings,
    synthesize_manual_song,
    NoteEvent,
    synthesize_note_events,
)

__all__ = [
    "DEFAULT_BAND",
    "DEFAULT_CONTEXT_MS",
    "DEFAULT_MAX_DURATION_MS",
    "DEFAULT_MAX_GAP_MS",
    "DEFAULT_MIN_DURATION_MS",
    "DEFAULT_MIN_MEAN_RATIO",
    "DEFAULT_MIN_PEAK_RATIO",
    "DEFAULT_NORMALIZATION_PERCENTILE",
    "DEFAULT_SMOOTHING_MS",
    "DEFAULT_THRESHOLD",
    "EnvelopeResult",
    "FlatWhistleSegment",
    "compute_band_envelope",
    "detect_segments_from_envelope",
    "detect_whistles",
    "DetectorConfig",
    "run_detection",
    "run_detection_for_population",
    "PitchTrackingConfig",
    "batch_pitch_for_detected_segments",
    "batch_pitch_for_segment_files",
    "render_pitch_preview",
    "track_pitch_for_samples",
    "DistributionSpec",
    "ManualSynthesisSettings",
    "synthesize_manual_song",
    "NoteEvent",
    "synthesize_note_events",
]
