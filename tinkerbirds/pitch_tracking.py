from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import io

import numpy as np
import pandas as pd
import librosa
import librosa.display  # type: ignore[attr-defined]
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .detection_pipeline import AUDIO_EXTENSIONS
from .whistle_detection import FlatWhistleSegment, load_audio_mono


@dataclass
class PitchTrackingConfig:
    window_size: int = 4096
    hop_length: int = 512
    freq_min: float = 1000.0
    freq_max: float = 1500.0
    amplitude_threshold_percent: float = 25.0
    max_range_hz: float = 200.0


def _dominant_frequencies(
    samples: np.ndarray,
    sample_rate: int,
    config: PitchTrackingConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    if samples.ndim > 1:
        samples = samples.mean(axis=1)

    stft = librosa.stft(
        samples,
        n_fft=config.window_size,
        hop_length=config.hop_length,
        window="hann",
    )
    magnitude = np.abs(stft)
    freqs = librosa.fft_frequencies(sr=sample_rate, n_fft=config.window_size)

    mask = np.ones_like(freqs, dtype=bool)
    if config.freq_min is not None:
        mask &= freqs >= config.freq_min
    if config.freq_max is not None:
        mask &= freqs <= config.freq_max
    if not np.any(mask):
        mask = np.ones_like(freqs, dtype=bool)

    restricted = magnitude[mask, :]
    restricted_freqs = freqs[mask]

    if restricted.shape[0] == 0:
        num_frames = magnitude.shape[1]
        dominant_freqs = np.full(num_frames, np.nan)
        dominant_amplitudes = np.zeros(num_frames)
    else:
        dominant_indices = np.argmax(restricted, axis=0)
        dominant_freqs = restricted_freqs[dominant_indices]
        frame_indices = np.arange(restricted.shape[1])
        dominant_amplitudes = restricted[dominant_indices, frame_indices]

    mean_amplitude = np.mean(dominant_amplitudes) if np.any(dominant_amplitudes) else 0.0
    threshold = (config.amplitude_threshold_percent / 100.0) * mean_amplitude
    if config.amplitude_threshold_percent <= 0:
        threshold = 0.0

    dominant_freqs_filtered = np.where(
        dominant_amplitudes >= threshold, dominant_freqs, np.nan
    )

    times = librosa.frames_to_time(
        np.arange(len(dominant_freqs_filtered)),
        sr=sample_rate,
        hop_length=config.hop_length,
    )

    return (
        times,
        dominant_freqs_filtered,
        dominant_amplitudes,
        magnitude,
        freqs,
        threshold,
    )


def track_pitch_for_samples(
    samples: np.ndarray,
    sample_rate: int,
    config: PitchTrackingConfig,
) -> Dict[str, np.ndarray]:
    (
        times,
        dominant_freqs_filtered,
        dominant_amplitudes,
        magnitude,
        freqs,
        threshold,
    ) = _dominant_frequencies(samples, sample_rate, config)
    return {
        "times": times,
        "frequencies": dominant_freqs_filtered,
        "amplitudes": dominant_amplitudes,
        "spectrogram": magnitude,
        "freq_bins": freqs,
        "threshold": threshold,
    }


def render_pitch_preview(
    samples: np.ndarray,
    sample_rate: int,
    config: PitchTrackingConfig,
    *,
    max_duration_s: float = 6.0,
) -> Optional[bytes]:
    if max_duration_s and samples.size / sample_rate > max_duration_s:
        samples = samples[: int(max_duration_s * sample_rate)]

    result = track_pitch_for_samples(samples, sample_rate, config)
    magnitude = result["spectrogram"]
    freqs = result["freq_bins"]
    times = librosa.frames_to_time(
        np.arange(magnitude.shape[1]),
        sr=sample_rate,
        hop_length=config.hop_length,
    )

    fig, ax = plt.subplots(figsize=(6, 3.2))
    librosa.display.specshow(
        librosa.amplitude_to_db(magnitude, ref=np.max),
        x_axis="time",
        y_axis="hz",
        sr=sample_rate,
        hop_length=config.hop_length,
        cmap="magma",
        ax=ax,
    )
    ax.set_ylim(config.freq_min or 0, config.freq_max or freqs.max())
    ax.plot(result["times"], result["frequencies"], color="#5ad1ff", linewidth=1.5)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title("Pitch tracking preview", fontsize=10)
    ax.tick_params(labelsize=8)
    fig.tight_layout(pad=0.3)

    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=140)
    plt.close(fig)
    buffer.seek(0)
    valid_freqs = result["frequencies"][~np.isnan(result["frequencies"])]
    if config.max_range_hz > 0 and valid_freqs.size:
        freq_range = float(valid_freqs.max() - valid_freqs.min())
        if freq_range > config.max_range_hz:
            return None

    return buffer.getvalue()


def contours_for_segment(
    dataset_label: str,
    segment_id: str,
    audio_path: Path,
    samples: np.ndarray,
    sample_rate: int,
    config: PitchTrackingConfig,
    *,
    segment_start_time: float = 0.0,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    result = track_pitch_for_samples(samples, sample_rate, config)
    times = result["times"]
    frequencies = result["frequencies"]
    amplitudes = result["amplitudes"]

    time_offset = times
    absolute_time = segment_start_time + times

    contours_df = pd.DataFrame(
        {
            "dataset_label": dataset_label,
            "segment_id": segment_id,
            "audio_path": str(audio_path),
            "time_offset_s": time_offset,
            "absolute_time_s": absolute_time,
            "frequency_hz": frequencies,
            "amplitude": amplitudes,
        }
    )

    valid_freqs = frequencies[~np.isnan(frequencies)]
    freq_range = float(valid_freqs.max() - valid_freqs.min()) if valid_freqs.size else 0.0
    if config.max_range_hz > 0 and freq_range > config.max_range_hz:
        empty = pd.DataFrame(
            columns=[
                "dataset_label",
                "segment_id",
                "audio_path",
                "time_offset_s",
                "absolute_time_s",
                "frequency_hz",
                "amplitude",
            ]
        )
        stats = {
            "pitch_mean_hz": np.nan,
            "pitch_median_hz": np.nan,
            "pitch_points": 0,
            "pitch_range_hz": freq_range,
        }
        return empty, stats
    stats = {
        "pitch_mean_hz": float(np.nanmean(valid_freqs)) if valid_freqs.size else np.nan,
        "pitch_median_hz": float(np.nanmedian(valid_freqs)) if valid_freqs.size else np.nan,
        "pitch_points": int(valid_freqs.size),
        "pitch_range_hz": freq_range,
    }
    return contours_df, stats


def iter_segment_files(root: Path) -> Iterable[Path]:
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS:
            yield path


def batch_pitch_for_segment_files(
    dataset_label: str,
    directory: Path,
    config: PitchTrackingConfig,
    *,
    progress_callback: Optional[Callable[[str, int, int], None]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    contour_rows: List[pd.DataFrame] = []
    summary_rows: List[Dict[str, object]] = []
    files = list(iter_segment_files(directory))
    total = len(files)

    for index, segment_path in enumerate(files, start=1):
        samples, sample_rate = load_audio_mono(segment_path)
        contours_df, stats = contours_for_segment(
            dataset_label,
            segment_path.stem,
            segment_path,
            samples,
            sample_rate,
            config,
        )
        if not contours_df.empty:
            contour_rows.append(contours_df)
            summary_rows.append(
                {
                    "dataset_label": dataset_label,
                    "segment_path": str(segment_path),
                    **stats,
                }
            )
        if progress_callback:
            progress_callback(str(segment_path.name), index, total)

    contours = pd.concat(contour_rows, ignore_index=True) if contour_rows else pd.DataFrame()
    summary = pd.DataFrame(summary_rows)
    return contours, summary


def batch_pitch_for_detected_segments(
    segments_df: pd.DataFrame,
    config: PitchTrackingConfig,
    *,
    progress_callback: Optional[Callable[[str, str, int, int], None]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if segments_df.empty:
        return pd.DataFrame(), segments_df

    rows: List[pd.DataFrame] = []
    summary_list: List[Dict[str, object]] = []

    grouped = segments_df.groupby("audio_path")
    for audio_path, group in grouped:
        samples, sample_rate = load_audio_mono(Path(audio_path))
        total_segments = len(group)
        for idx, row in enumerate(group.itertuples(index=False), start=1):
            segment = FlatWhistleSegment(
                start_sample=int(row.start_sample),
                end_sample=int(row.end_sample),
                sample_rate=int(row.sample_rate),
                peak_level=row.peak_level,
                mean_level=row.mean_level,
            )
            clip = samples[segment.start_sample : segment.end_sample]
            contours_df, stats = contours_for_segment(
                dataset_label=row.population if hasattr(row, "population") else "dataset",
                segment_id=f"{Path(row.audio_relative_path).stem}_{idx:04d}",
                audio_path=Path(audio_path),
                samples=clip,
                sample_rate=sample_rate,
                config=config,
                segment_start_time=row.start_time_s if hasattr(row, "start_time_s") else segment.start_time,
            )
            if not contours_df.empty:
                rows.append(contours_df)
                summary_list.append(
                    {
                        "index": getattr(row, "Index", None),
                        "pitch_mean_hz": stats["pitch_mean_hz"],
                        "pitch_median_hz": stats["pitch_median_hz"],
                        "pitch_points": stats["pitch_points"],
                        "pitch_range_hz": stats["pitch_range_hz"],
                    }
                )
                if progress_callback:
                    progress_callback(
                        row.population if hasattr(row, "population") else "dataset",
                        Path(audio_path).name,
                        idx,
                    total_segments,
                )

    contours = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()

    if summary_list:
        summary_df = pd.DataFrame(summary_list)
        if "index" in segments_df.columns:
            segments_df = segments_df.merge(summary_df, how="left", left_index=True, right_on="index")
            segments_df.drop(columns=["index"], inplace=True)
        else:
            segments_df = pd.concat([segments_df.reset_index(drop=True), summary_df], axis=1)
    else:
        segments_df = segments_df.copy()
        segments_df["pitch_mean_hz"] = np.nan
        segments_df["pitch_median_hz"] = np.nan
        segments_df["pitch_points"] = 0
        segments_df["pitch_range_hz"] = np.nan

    if "pitch_points" in segments_df.columns:
        segments_df = segments_df[segments_df["pitch_points"].fillna(0) > 0].reset_index(drop=True)

    return contours, segments_df
