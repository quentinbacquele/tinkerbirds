from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from os import cpu_count
from typing import Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Tuple

import soundfile as sf

import pandas as pd

from .whistle_detection import (
    DEFAULT_CONTEXT_MS,
    DEFAULT_MAX_DURATION_MS,
    DEFAULT_MAX_GAP_MS,
    DEFAULT_MIN_DURATION_MS,
    DEFAULT_MIN_MEAN_RATIO,
    DEFAULT_MIN_PEAK_RATIO,
    DEFAULT_NORMALIZATION_PERCENTILE,
    DEFAULT_SMOOTHING_MS,
    FlatWhistleSegment,
    detect_whistles,
    load_audio_mono,
)

AUDIO_EXTENSIONS = {".wav", ".flac", ".aiff", ".aif", ".mp3"}


@dataclass
class DetectorConfig:
    threshold: float
    min_duration_ms: float = DEFAULT_MIN_DURATION_MS
    max_duration_ms: float = DEFAULT_MAX_DURATION_MS
    max_gap_ms: float = DEFAULT_MAX_GAP_MS
    min_peak_ratio: float = DEFAULT_MIN_PEAK_RATIO
    min_mean_ratio: float = DEFAULT_MIN_MEAN_RATIO
    context_ms: float = DEFAULT_CONTEXT_MS
    smoothing_ms: float = DEFAULT_SMOOTHING_MS
    norm_percentile: float = DEFAULT_NORMALIZATION_PERCENTILE

    @classmethod
    def from_json(cls, path: Path | str) -> "DetectorConfig":
        path = Path(path)
        data = pd.read_json(path, typ="series")
        return cls(
            threshold=float(data["threshold"]),
            min_duration_ms=float(data.get("min_duration_ms", cls.min_duration_ms)),
            max_duration_ms=float(data.get("max_duration_ms", cls.max_duration_ms)),
            max_gap_ms=float(data.get("max_gap_ms", cls.max_gap_ms)),
            min_peak_ratio=float(data.get("min_peak_ratio", cls.min_peak_ratio)),
            min_mean_ratio=float(data.get("min_mean_ratio", cls.min_mean_ratio)),
            context_ms=float(data.get("context_ms", cls.context_ms)),
            smoothing_ms=float(data.get("smoothing_ms", cls.smoothing_ms)),
            norm_percentile=float(data.get("norm_percentile", cls.norm_percentile)),
        )

    def to_kwargs(self) -> Dict[str, float]:
        return {
            "min_duration_ms": self.min_duration_ms,
            "max_duration_ms": self.max_duration_ms,
            "max_gap_ms": self.max_gap_ms,
            "min_peak_ratio": self.min_peak_ratio,
            "min_mean_ratio": self.min_mean_ratio,
            "context_ms": self.context_ms,
            "smoothing_ms": self.smoothing_ms,
            "norm_percentile": self.norm_percentile,
        }


ProgressCallback = Callable[[str, Path, int, int, int], None]


def iter_audio_files(root: Path) -> Iterator[Path]:
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS:
            yield path


def run_detection_for_population(
    population: str,
    directory: Path,
    config: DetectorConfig,
    progress_callback: Optional[ProgressCallback] = None,
    export_segments_dir: Optional[Path] = None,
) -> List[dict]:
    rows: List[dict] = []
    audio_files = list(iter_audio_files(directory))
    total_files = len(audio_files)

    for index, audio_path in enumerate(audio_files, start=1):
        file_rows = _detect_file(
            population,
            directory,
            audio_path,
            config,
            export_segments_dir=export_segments_dir,
        )
        if progress_callback:
            progress_callback(population, audio_path, index, total_files, len(file_rows))
        rows.extend(file_rows)

    return rows


def run_detection(
    dataset_directories: Mapping[str, Path],
    config: DetectorConfig,
    output_csv: Optional[Path] = None,
    progress_callback: Optional[ProgressCallback] = None,
    *,
    use_multiprocessing: bool = False,
    max_workers: Optional[int] = None,
    export_segments_dir: Optional[Path] = None,
) -> pd.DataFrame:
    dataset_directories = {
        label: Path(path)
        for label, path in dataset_directories.items()
        if Path(path).exists()
    }

    if not dataset_directories:
        return pd.DataFrame()

    if use_multiprocessing:
        rows = _run_detection_parallel(
            dataset_directories,
            config,
            progress_callback=progress_callback,
            max_workers=max_workers,
            export_segments_dir=export_segments_dir,
        )
    else:
        rows: List[dict] = []
        for label, directory in dataset_directories.items():
            rows.extend(
                run_detection_for_population(
                    label,
                    directory,
                    config,
                    progress_callback=progress_callback,
                    export_segments_dir=export_segments_dir,
                )
            )

    df = pd.DataFrame(rows)
    if not df.empty:
        df.sort_values(
            by=["population", "audio_relative_path", "start_time_s"],
            inplace=True,
        )

    if output_csv:
        output_csv = Path(output_csv)
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_csv, index=False)

    return df


def _run_detection_parallel(
    dataset_directories: Mapping[str, Path],
    config: DetectorConfig,
    *,
    progress_callback: Optional[ProgressCallback] = None,
    max_workers: Optional[int] = None,
    export_segments_dir: Optional[Path] = None,
) -> List[dict]:
    tasks: List[Tuple[str, Path, Path]] = []
    totals: Dict[str, int] = {}
    for label, directory in dataset_directories.items():
        audio_files = list(iter_audio_files(directory))
        totals[label] = len(audio_files)
        for audio_path in audio_files:
            tasks.append((label, directory, audio_path))

    if not tasks:
        return []

    worker_count = max_workers
    if worker_count is None:
        cpu = cpu_count() or 1
        worker_count = max(1, cpu - 2)

    results: List[dict] = []
    completed: Dict[str, int] = {label: 0 for label in dataset_directories.keys()}

    def _task_wrapper(args: Tuple[str, Path, Path]) -> Tuple[str, Path, List[dict]]:
        label, directory, audio_path = args
        rows = _detect_file(
            label,
            directory,
            audio_path,
            config,
            export_segments_dir=export_segments_dir,
        )
        return label, audio_path, rows

    with ProcessPoolExecutor(max_workers=worker_count) as executor:
        future_to_task = {
            executor.submit(_task_wrapper, task): task
            for task in tasks
        }
        for future in as_completed(future_to_task):
            label, audio_path, rows = future.result()
            results.extend(rows)
            if label in completed:
                completed[label] += 1
                total = totals.get(label, 1)
                if progress_callback:
                    progress_callback(label, audio_path, completed[label], total, len(rows))

    return results


def _detect_file(
    population: str,
    root: Path,
    audio_path: Path,
    config: DetectorConfig,
    *,
    export_segments_dir: Optional[Path] = None,
) -> List[dict]:
    segments, envelope_result = detect_whistles(
        audio_path,
        threshold=config.threshold,
        **config.to_kwargs(),
    )

    try:
        relative_path = str(audio_path.relative_to(root))
    except ValueError:
        relative_path = audio_path.name

    rows: List[dict] = []
    for segment in segments:
        row = segment.to_dict(
            audio_path=audio_path,
            population=population,
            threshold=config.threshold,
        )
        row["audio_relative_path"] = relative_path
        row["normalization_factor"] = envelope_result.normalization_factor
        row["smoothing_ms"] = config.smoothing_ms
        rows.append(row)

    if export_segments_dir and segments:
        _export_segment_audio(
            population,
            root,
            audio_path,
            relative_path,
            segments,
            export_segments_dir,
        )
    return rows


def _export_segment_audio(
    population: str,
    root: Path,
    audio_path: Path,
    relative_path: str,
    segments: List[FlatWhistleSegment],
    export_root: Path,
) -> None:
    export_root = export_root.resolve()
    samples, sample_rate = load_audio_mono(audio_path)

    relative_dir = Path(relative_path).parent
    base_dir = export_root / population / relative_dir
    base_dir.mkdir(parents=True, exist_ok=True)

    stem = Path(relative_path).stem
    for idx, segment in enumerate(segments, start=1):
        start = segment.start_sample
        end = segment.end_sample
        clip = samples[start:end]
        if clip.size == 0:
            continue
        segment_start_ms = int(round(segment.start_time * 1000))
        segment_end_ms = int(round(segment.end_time * 1000))
        filename = f"{stem}_{segment_start_ms}ms_{segment_end_ms}ms_{idx:04d}.wav"
        out_path = base_dir / filename
        sf.write(str(out_path), clip.astype("float32", copy=False), sample_rate)
