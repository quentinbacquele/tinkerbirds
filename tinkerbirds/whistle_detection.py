from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
from scipy import signal as scipy_signal

# Default configuration values derived from exploratory analysis of the
# allopatric ground-truth segments (see `segment_analysis.png`).
DEFAULT_BAND: Tuple[float, float] = (1000.0, 1500.0)
DEFAULT_FILTER_ORDER: int = 4
DEFAULT_SMOOTHING_MS: float = 5.0
DEFAULT_NORMALIZATION_PERCENTILE: float = 99.5
DEFAULT_MIN_DURATION_MS: float = 45.0
DEFAULT_MAX_DURATION_MS: float = 90.0
DEFAULT_MAX_GAP_MS: float = 12.0
DEFAULT_CONTEXT_MS: float = 20.0
DEFAULT_MIN_PEAK_RATIO: float = 1.10
DEFAULT_MIN_MEAN_RATIO: float = 1.02
# Default threshold calibrated via `evaluate_thresholds.py` using the
# annotated portion (≤3m45s) of the allopatric ground-truth dataset (F1 ≈ 0.94).
DEFAULT_THRESHOLD: float = 0.184


@dataclass
class EnvelopeResult:
    """Holds the band-limited amplitude envelope for an audio file."""

    sample_rate: int
    raw: np.ndarray
    normalized: np.ndarray
    normalization_factor: float

    @property
    def frame_count(self) -> int:
        return int(self.raw.shape[0])


@dataclass
class FlatWhistleSegment:
    """Detected whistle segment expressed in both samples and seconds."""

    start_sample: int
    end_sample: int
    sample_rate: int
    peak_level: float
    mean_level: float

    @property
    def duration_samples(self) -> int:
        return self.end_sample - self.start_sample

    @property
    def duration_seconds(self) -> float:
        return self.duration_samples / float(self.sample_rate)

    @property
    def duration_ms(self) -> float:
        return self.duration_seconds * 1000.0

    @property
    def start_time(self) -> float:
        return self.start_sample / float(self.sample_rate)

    @property
    def end_time(self) -> float:
        return self.end_sample / float(self.sample_rate)

    def to_dict(
        self,
        audio_path: Optional[Path] = None,
        population: Optional[str] = None,
        threshold: Optional[float] = None,
    ) -> dict:
        """Convenience helper for writing segments to tabular formats."""

        entry = {
            "start_sample": self.start_sample,
            "end_sample": self.end_sample,
            "sample_rate": self.sample_rate,
            "start_time_s": self.start_time,
            "end_time_s": self.end_time,
            "duration_ms": self.duration_ms,
            "peak_level": self.peak_level,
            "mean_level": self.mean_level,
        }
        if audio_path is not None:
            entry["audio_path"] = str(audio_path)
        if population is not None:
            entry["population"] = population
        if threshold is not None:
            entry["threshold"] = threshold
        return entry


def _ensure_float32(array: np.ndarray) -> np.ndarray:
    if array.dtype != np.float32:
        return array.astype(np.float32, copy=False)
    return array


def _as_mono(samples: np.ndarray) -> np.ndarray:
    if samples.ndim == 1:
        return samples
    return np.mean(samples, axis=1)


def load_audio_mono(audio_path: Path | str) -> Tuple[np.ndarray, int]:
    """Load an audio file and collapse to mono if necessary."""

    audio_path = Path(audio_path)
    data, sample_rate = sf.read(str(audio_path))
    data = _ensure_float32(_as_mono(np.asarray(data)))
    if np.any(np.isnan(data)):
        raise ValueError(f"NaNs encountered while reading {audio_path}")
    return data, sample_rate


def compute_band_envelope(
    audio_path: Path | str,
    *,
    band: Tuple[float, float] = DEFAULT_BAND,
    filter_order: int = DEFAULT_FILTER_ORDER,
    smoothing_ms: float = DEFAULT_SMOOTHING_MS,
    norm_percentile: float = DEFAULT_NORMALIZATION_PERCENTILE,
) -> EnvelopeResult:
    """Compute the 1–1.5 kHz band envelope used for whistle detection."""

    samples, sample_rate = load_audio_mono(audio_path)
    nyquist = sample_rate / 2.0
    low, high = band
    if high >= nyquist:
        raise ValueError(
            f"Upper band edge ({high} Hz) must be below Nyquist ({nyquist} Hz)"
        )

    sos = scipy_signal.butter(
        filter_order,
        [low / nyquist, high / nyquist],
        btype="band",
        output="sos",
    )
    filtered = scipy_signal.sosfiltfilt(sos, samples)
    envelope = np.abs(scipy_signal.hilbert(filtered))

    if smoothing_ms and smoothing_ms > 0:
        window = max(1, int(round(smoothing_ms * sample_rate / 1000.0)))
        kernel = np.ones(window, dtype=np.float32) / float(window)
        envelope = np.convolve(envelope, kernel, mode="same")

    normalization_factor = 1.0
    if norm_percentile:
        normalization_factor = float(np.percentile(envelope, norm_percentile))
        if normalization_factor <= 0:
            normalization_factor = 1.0
    normalized = envelope / normalization_factor

    return EnvelopeResult(
        sample_rate=sample_rate,
        raw=envelope.astype(np.float32, copy=False),
        normalized=normalized.astype(np.float32, copy=False),
        normalization_factor=normalization_factor,
    )


def detect_segments_from_envelope(
    envelope: np.ndarray,
    sample_rate: int,
    threshold: float,
    *,
    min_duration_ms: float = DEFAULT_MIN_DURATION_MS,
    max_duration_ms: float = DEFAULT_MAX_DURATION_MS,
    max_gap_ms: float = DEFAULT_MAX_GAP_MS,
    min_peak_ratio: float = DEFAULT_MIN_PEAK_RATIO,
    min_mean_ratio: float = DEFAULT_MIN_MEAN_RATIO,
    context_ms: float = DEFAULT_CONTEXT_MS,
) -> List[FlatWhistleSegment]:
    """Detect contiguous regions where the envelope exceeds the threshold."""

    if envelope.ndim != 1:
        raise ValueError("Envelope must be one-dimensional")

    mask = envelope >= threshold
    if not np.any(mask):
        return []

    segments = _mask_to_segments(mask)
    if max_gap_ms and len(segments) > 1:
        gap_samples = int(round(max_gap_ms * sample_rate / 1000.0))
        if gap_samples > 0:
            segments = _merge_segments(segments, gap_samples)

    detected: List[FlatWhistleSegment] = []
    context_samples = (
        int(round(context_ms * sample_rate / 1000.0)) if context_ms > 0 else 0
    )

    for start, end in segments:
        duration_ms = (end - start) / sample_rate * 1000.0
        if duration_ms < min_duration_ms or duration_ms > max_duration_ms:
            continue

        segment_view = envelope[start:end]
        peak_level = float(np.max(segment_view))
        mean_level = float(np.mean(segment_view))

        if peak_level < threshold * min_peak_ratio:
            continue
        if mean_level < threshold * min_mean_ratio:
            continue

        if context_samples > 0:
            pre_start = max(0, start - context_samples)
            post_end = min(envelope.shape[0], end + context_samples)
            if start > pre_start:
                pre_mean = float(np.mean(envelope[pre_start:start]))
                if pre_mean > threshold * 0.8:
                    continue
            if post_end > end:
                post_mean = float(np.mean(envelope[end:post_end]))
                if post_mean > threshold * 0.8:
                    continue

        detected.append(
            FlatWhistleSegment(
                start_sample=int(start),
                end_sample=int(end),
                sample_rate=sample_rate,
                peak_level=peak_level,
                mean_level=mean_level,
            )
        )

    return detected


def detect_whistles(
    audio_path: Path | str,
    threshold: float = DEFAULT_THRESHOLD,
    *,
    band: Tuple[float, float] = DEFAULT_BAND,
    filter_order: int = DEFAULT_FILTER_ORDER,
    smoothing_ms: float = DEFAULT_SMOOTHING_MS,
    norm_percentile: float = DEFAULT_NORMALIZATION_PERCENTILE,
    min_duration_ms: float = DEFAULT_MIN_DURATION_MS,
    max_duration_ms: float = DEFAULT_MAX_DURATION_MS,
    max_gap_ms: float = DEFAULT_MAX_GAP_MS,
    min_peak_ratio: float = DEFAULT_MIN_PEAK_RATIO,
    min_mean_ratio: float = DEFAULT_MIN_MEAN_RATIO,
    context_ms: float = DEFAULT_CONTEXT_MS,
) -> Tuple[List[FlatWhistleSegment], EnvelopeResult]:
    """Convenience wrapper: compute envelope then detect whistle segments."""

    envelope_result = compute_band_envelope(
        audio_path,
        band=band,
        filter_order=filter_order,
        smoothing_ms=smoothing_ms,
        norm_percentile=norm_percentile,
    )
    segments = detect_segments_from_envelope(
        envelope_result.normalized,
        envelope_result.sample_rate,
        threshold,
        min_duration_ms=min_duration_ms,
        max_duration_ms=max_duration_ms,
        max_gap_ms=max_gap_ms,
        min_peak_ratio=min_peak_ratio,
        min_mean_ratio=min_mean_ratio,
        context_ms=context_ms,
    )
    return segments, envelope_result


def _mask_to_segments(mask: np.ndarray) -> List[Tuple[int, int]]:
    """Convert a boolean mask to a list of (start, end) index pairs."""

    mask_int = mask.astype(np.int8, copy=False)
    transitions = np.diff(mask_int)
    starts = np.where(transitions == 1)[0] + 1
    ends = np.where(transitions == -1)[0] + 1
    if mask[0]:
        starts = np.insert(starts, 0, 0)
    if mask[-1]:
        ends = np.append(ends, mask.shape[0])
    return [(int(s), int(e)) for s, e in zip(starts, ends) if e > s]


def _merge_segments(
    segments: Sequence[Tuple[int, int]],
    max_gap_samples: int,
) -> List[Tuple[int, int]]:
    """Merge adjacent segments separated by at most `max_gap_samples`."""

    if not segments:
        return []

    merged: List[Tuple[int, int]] = []
    current_start, current_end = segments[0]

    for start, end in segments[1:]:
        gap = start - current_end
        if gap <= max_gap_samples:
            current_end = end
        else:
            merged.append((current_start, current_end))
            current_start, current_end = start, end

    merged.append((current_start, current_end))
    return merged
