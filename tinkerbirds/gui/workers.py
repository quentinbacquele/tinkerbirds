from __future__ import annotations

import io
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import librosa
import librosa.display  # type: ignore[attr-defined]
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot

from tinkerbirds.detection_pipeline import DetectorConfig, run_detection
from tinkerbirds.pitch_tracking import (
    PitchTrackingConfig,
    batch_pitch_for_detected_segments,
    batch_pitch_for_segment_files,
)


class SegmentDetectionWorker(QObject):
    progress = pyqtSignal(str, str, int, int, int)
    finished = pyqtSignal(dict, Path)
    spectrograms_ready = pyqtSignal(list)
    error = pyqtSignal(str)

    def __init__(
        self,
        *,
        datasets: List[Tuple[str, Path]],
        config: DetectorConfig,
        output_path: Path,
        use_multiprocessing: bool,
        max_workers: Optional[int],
        export_segments_dir: Optional[Path],
    ) -> None:
        super().__init__()
        self._datasets = [(label, Path(path)) for label, path in datasets]
        self._config = config
        self._output_path = Path(output_path)
        self._use_multiprocessing = use_multiprocessing
        self._max_workers = max_workers
        self._export_segments_dir = Path(export_segments_dir).resolve() if export_segments_dir else None
        self._label_alias: Dict[str, str] = {}

    def _progress_hook(
        self,
        dataset_label: str,
        audio_path: Path,
        index: int,
        total: int,
        detected: int,
    ) -> None:
        label = self._label_alias.get(dataset_label, dataset_label)
        self.progress.emit(
            label,
            audio_path.name,
            index,
            total,
            detected,
        )

    @pyqtSlot()
    def run(self) -> None:
        try:
            self._label_alias.clear()

            dataset_mapping: Dict[str, Path] = {}
            for label, directory in self._datasets:
                if not directory.exists():
                    continue
                key = label or directory.name
                base = key
                counter = 2
                while key in dataset_mapping:
                    key = f"{base}_{counter}"
                    counter += 1
                dataset_mapping[key] = directory
                self._label_alias[key] = label

            if not dataset_mapping:
                if not self._output_path.parent.exists():
                    self._output_path.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame().to_csv(self._output_path, index=False)
                self.spectrograms_ready.emit([])
                self.finished.emit({}, self._output_path)
                return

            if not self._output_path.parent.exists():
                self._output_path.parent.mkdir(parents=True, exist_ok=True)

            df = run_detection(
                dataset_mapping,
                self._config,
                output_csv=self._output_path,
                progress_callback=self._progress_hook,
                use_multiprocessing=self._use_multiprocessing,
                max_workers=self._max_workers,
                export_segments_dir=self._export_segments_dir,
            )

            counts_raw = df["population"].value_counts().to_dict() if not df.empty else {}
            counts = {
                self._label_alias.get(label, label): value
                for label, value in counts_raw.items()
            }

            if not self._output_path.exists():
                df.to_csv(self._output_path, index=False)

            snapshots = self._build_spectrogram_snapshots(df)
            self.spectrograms_ready.emit(snapshots if snapshots else [])
            self.finished.emit(counts, self._output_path)
        except Exception:
            self.error.emit(traceback.format_exc())

    def _build_spectrogram_snapshots(self, df, max_examples: int = 4) -> List[Dict[str, bytes]]:
        if df is None or df.empty:
            return []

        selection = (
            df.sort_values(["peak_level", "duration_ms"], ascending=[False, False])
            .head(max_examples)
        )
        snapshots: List[Dict[str, bytes]] = []
        audio_cache: Dict[Path, Tuple[np.ndarray, int]] = {}

        for row in selection.itertuples(index=False):
            audio_path = Path(row.audio_path)
            if audio_path not in audio_cache:
                try:
                    samples, sr = librosa.load(audio_path, sr=None, mono=True)
                    audio_cache[audio_path] = (samples, sr)
                except Exception:
                    continue
            else:
                samples, sr = audio_cache[audio_path]

            pad = int(0.02 * sr)
            start = max(0, int(row.start_sample) - pad)
            end = min(samples.shape[0], int(row.end_sample) + pad)
            excerpt = samples[start:end]
            if excerpt.size == 0:
                continue

            stft = librosa.stft(
                excerpt,
                n_fft=1024,
                hop_length=32,
                win_length=1024,
                window="hann",
            )
            spec_db = librosa.amplitude_to_db(np.abs(stft), ref=np.max)

            fig, ax = plt.subplots(figsize=(3.2, 2.1))
            librosa.display.specshow(
                spec_db,
                sr=sr,
                hop_length=32,
                x_axis="time",
                y_axis="hz",
                cmap="magma",
                ax=ax,
            )
            ax.set_ylim(0, 4000)
            ax.set_title("", fontsize=8)
            ax.tick_params(labelsize=8, colors="#eeeeee")
            for spine in ax.spines.values():
                spine.set_color("#eeeeee")
            fig.tight_layout(pad=0.2)

            buffer = io.BytesIO()
            fig.savefig(buffer, format="png", dpi=130)
            plt.close(fig)
            buffer.seek(0)

            descriptor = (
                f"{row.population} • {Path(getattr(row, 'audio_relative_path', audio_path.name)).name} "
                f"@ {row.start_time_s:.2f}s"
            )
            snapshots.append({"title": descriptor, "image": buffer.getvalue()})

        return snapshots


class PitchTrackingWorker(QObject):
    progress = pyqtSignal(str, str, int, int)
    finished = pyqtSignal(object, object)  # emits contours path and optional segments path
    error = pyqtSignal(str)

    def __init__(
        self,
        *,
        mode: str,
        segment_datasets: List[Tuple[str, Path]],
        raw_datasets: List[Tuple[str, Path]],
        detection_config: Optional[DetectorConfig],
        detection_options: Dict[str, object],
        pitch_config: PitchTrackingConfig,
        contours_output: Path,
        segments_output: Optional[Path],
    ) -> None:
        super().__init__()
        self._mode = mode
        self._segment_datasets = [(label, Path(path)) for label, path in segment_datasets]
        self._raw_datasets = [(label, Path(path)) for label, path in raw_datasets]
        self._detection_config = detection_config
        self._detection_options = detection_options
        self._pitch_config = pitch_config
        self._contours_output = Path(contours_output)
        self._segments_output = Path(segments_output).resolve() if segments_output else None
        self.contours_df: Optional[pd.DataFrame] = None
        self.segments_df: Optional[pd.DataFrame] = None

    @pyqtSlot()
    def run(self) -> None:
        try:
            self._contours_output.parent.mkdir(parents=True, exist_ok=True)
            if self._mode == "segments":
                contours_df_list: List[pd.DataFrame] = []
                for label, directory in self._segment_datasets:
                    if not directory.exists():
                        continue

                    def progress_cb(name: str, index: int, total: int) -> None:
                        self.progress.emit(label, name, index, total)

                    contours, _ = batch_pitch_for_segment_files(
                        label,
                        directory,
                        self._pitch_config,
                        progress_callback=progress_cb,
                    )
                    if not contours.empty:
                        contours_df_list.append(contours)

                contours_df = (
                    pd.concat(contours_df_list, ignore_index=True)
                    if contours_df_list
                    else pd.DataFrame()
                )
                contours_df.to_csv(self._contours_output, index=False)
                self.finished.emit(self._contours_output, None)
                return

            # Raw mode
            if not self._detection_config:
                raise ValueError("Detection configuration missing for raw pitch tracking")
            dataset_mapping: Dict[str, Path] = {}
            for label, directory in self._raw_datasets:
                if directory.exists():
                    dataset_mapping[label] = directory

            if not dataset_mapping:
                raise ValueError("No valid raw datasets were provided")

            label_alias: Dict[str, str] = {}
            adjusted_mapping: Dict[str, Path] = {}
            for label, path in dataset_mapping.items():
                key = label or path.name
                base = key
                counter = 2
                while key in adjusted_mapping:
                    key = f"{base}_{counter}"
                    counter += 1
                adjusted_mapping[key] = path
                label_alias[key] = label

            def detect_progress(pop: str, audio: Path, index: int, total: int, detections: int) -> None:
                friendly = label_alias.get(pop, pop)
                self.progress.emit(friendly, audio.name, index, total)

            segments_df = run_detection(
                adjusted_mapping,
                self._detection_config,
                output_csv=None,
                progress_callback=detect_progress,
                use_multiprocessing=bool(self._detection_options.get("use_multiprocessing")),
                max_workers=self._detection_options.get("max_workers"),
                export_segments_dir=self._detection_options.get("export_segments_dir"),
            )

            if segments_df.empty:
                contours_df = pd.DataFrame()
            else:
                def pitch_progress(dataset_label: str, audio_name: str, index: int, total: int) -> None:
                    self.progress.emit(dataset_label, audio_name, index, total)

                contours_df, segments_df = batch_pitch_for_detected_segments(
                    segments_df,
                    self._pitch_config,
                    progress_callback=pitch_progress,
                )

            contours_df.to_csv(self._contours_output, index=False)

            if self._segments_output:
                self._segments_output.parent.mkdir(parents=True, exist_ok=True)
                segments_df.to_csv(self._segments_output, index=False)

            self.finished.emit(self._contours_output, self._segments_output)
        except Exception:
            self.error.emit(traceback.format_exc())
