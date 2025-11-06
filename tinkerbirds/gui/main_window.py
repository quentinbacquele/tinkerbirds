from __future__ import annotations

import datetime as dt
import io
import tempfile
from dataclasses import replace
from os import cpu_count
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Set

from PyQt6.QtCore import QEvent, QObject, Qt, QThread, QUrl, pyqtSlot, pyqtSignal
from PyQt6.QtGui import QDesktopServices, QFont, QPixmap
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QProgressBar,
    QDoubleSpinBox,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QStyle,
    QTabWidget,
    QVBoxLayout,
    QWidget,
    QSlider,
)

from tinkerbirds import DetectorConfig, PitchTrackingConfig
from tinkerbirds.pitch_tracking import render_pitch_preview, batch_pitch_for_detected_segments
from tinkerbirds import detect_whistles
from tinkerbirds.whistle_detection import load_audio_mono
from tinkerbirds.synthesis import (
    ManualSynthesisSettings,
    DistributionSpec,
    synthesize_manual_song,
    NoteEvent,
    synthesize_note_events,
)
import pandas as pd
import numpy as np
import random
import json
from tinkerbirds.detection_pipeline import AUDIO_EXTENSIONS, run_detection
import soundfile as sf
from PyQt6.QtMultimedia import QAudioOutput, QMediaPlayer

from .workers import PitchTrackingWorker, SegmentDetectionWorker

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ASSETS_DIR = Path(__file__).resolve().parent / "assets"


class PathSelector(QFrame):
    pathChanged = pyqtSignal()

    def __init__(
        self,
        label: str,
        default_path: Path | None = None,
        *,
        file_mode: bool = False,
        existing_only: bool = True,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._file_mode = file_mode
        self._existing_only = existing_only

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        self._label = QLabel(label)
        self._label.setFixedWidth(160)
        layout.addWidget(self._label)

        self._line_edit = QLineEdit()
        self._line_edit.setPlaceholderText("Select a path…")
        self._line_edit.setClearButtonEnabled(True)
        self._line_edit.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        if default_path:
            self._line_edit.setText(str(default_path))
        layout.addWidget(self._line_edit, 1)
        self._line_edit.editingFinished.connect(self.pathChanged.emit)

        self._browse_button = QPushButton("Browse")
        self._browse_button.clicked.connect(self._on_browse_clicked)
        layout.addWidget(self._browse_button)

    def _on_browse_clicked(self) -> None:
        current_text = self._line_edit.text().strip()
        current = Path(current_text) if current_text else None
        dialog = QFileDialog(self)
        dialog.setOption(QFileDialog.Option.ShowDirsOnly, not self._file_mode)
        if self._file_mode:
            mode = (
                QFileDialog.FileMode.ExistingFile
                if self._existing_only
                else QFileDialog.FileMode.AnyFile
            )
            dialog.setFileMode(mode)
        else:
            dialog.setFileMode(QFileDialog.FileMode.Directory)
        if current and current.exists():
            if current.is_dir():
                dialog.setDirectory(str(current))
            else:
                dialog.selectFile(str(current))
        if dialog.exec():
            self._line_edit.setText(dialog.selectedFiles()[0])
            self.pathChanged.emit()

    def path(self) -> Path:
        text = self._line_edit.text().strip()
        if not text:
            raise ValueError("Path not specified")
        return Path(text).expanduser().resolve()

    def text(self) -> str:
        return self._line_edit.text().strip()

    def set_path(self, path: Path, *, emit: bool = False) -> None:
        self._line_edit.setText(str(path))
        if emit:
            self.pathChanged.emit()


class DetectorOptionsDialog(QDialog):
    def __init__(self, parent: QWidget | None = None, *, default_export_dir: Path) -> None:
        super().__init__(parent)
        self.setWindowTitle("Detector options")
        self.setModal(True)
        self._state: Optional[Dict[str, object]] = None
        self._default_export_dir = default_export_dir

        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(18)
        layout.setContentsMargins(24, 24, 24, 24)

        self._threshold = self._create_double_field("Threshold", decimals=4, minimum=0.0, maximum=3.0, step=0.01)
        self._min_duration = self._create_double_field("Min duration (ms)", minimum=0.0, maximum=300.0, step=1.0)
        self._max_duration = self._create_double_field("Max duration (ms)", minimum=10.0, maximum=500.0, step=1.0)
        self._max_gap = self._create_double_field("Max gap (ms)", minimum=0.0, maximum=200.0, step=1.0)
        self._min_peak = self._create_double_field("Min peak ratio", decimals=3, minimum=0.1, maximum=10.0, step=0.05)
        self._min_mean = self._create_double_field("Min mean ratio", decimals=3, minimum=0.1, maximum=10.0, step=0.05)
        self._context = self._create_double_field("Context window (ms)", minimum=0.0, maximum=200.0, step=1.0)
        self._smoothing = self._create_double_field("Envelope smoothing (ms)", decimals=2, minimum=0.0, maximum=50.0, step=0.5)
        self._norm_percentile = self._create_double_field("Normalization percentile", decimals=2, minimum=50.0, maximum=100.0, step=0.5)

        grid = QGridLayout()
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(12)
        fields = [
            self._threshold,
            self._min_duration,
            self._max_duration,
            self._max_gap,
            self._min_peak,
            self._min_mean,
            self._context,
            self._smoothing,
            self._norm_percentile,
        ]
        for idx, (label, widget) in enumerate(fields):
            row = idx // 3
            col = idx % 3
            grid.addWidget(label, row * 2, col)
            grid.addWidget(widget, row * 2 + 1, col)
        layout.addLayout(grid)

        parallel_layout = QHBoxLayout()
        parallel_layout.setSpacing(12)
        self._multiprocessing_cb = QCheckBox("Enable multiprocessing")
        parallel_layout.addWidget(self._multiprocessing_cb)

        parallel_layout.addSpacing(10)
        workers_label = QLabel("Max workers")
        parallel_layout.addWidget(workers_label)
        cpu_total = max(1, cpu_count() or 1)
        self._worker_spin = QSpinBox()
        self._worker_spin.setRange(1, cpu_total)
        self._worker_spin.setValue(max(1, cpu_total - 2))
        self._worker_spin.setEnabled(False)
        self._worker_spin.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self._worker_spin.installEventFilter(self)
        self._worker_spin.lineEdit().installEventFilter(self)
        parallel_layout.addWidget(self._worker_spin)
        parallel_layout.addStretch(1)
        layout.addLayout(parallel_layout)

        self._multiprocessing_cb.toggled.connect(self._worker_spin.setEnabled)
        self._multiprocessing_cb.setChecked(True)
        self._worker_spin.setEnabled(True)

        export_box = QGroupBox("Segment exports")
        export_layout = QVBoxLayout(export_box)
        export_layout.setSpacing(10)
        self._export_cb = QCheckBox("Write detected segments as individual WAV files")
        self._export_cb.toggled.connect(self._on_export_toggled)
        export_layout.addWidget(self._export_cb)
        self._export_selector = PathSelector(
            "Export folder",
            self._default_export_dir,
            file_mode=False,
            existing_only=False,
        )
        self._export_selector.setEnabled(False)
        export_layout.addWidget(self._export_selector)
        layout.addWidget(export_box)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.setStyleSheet(
            """
            QDialog { background-color: #1f2230; color: #f1f4ff; }
            QLabel { color: #d2d5e6; }
            QLineEdit, QSpinBox {
                background-color: #131722;
                border: 1px solid rgba(255,255,255,0.12);
                border-radius: 6px;
                padding: 6px 10px;
                color: #f1f4ff;
            }
            QCheckBox { color: #f1f4ff; }
            QGroupBox {
                border: 1px solid rgba(255,255,255,0.08);
                border-radius: 10px;
                margin-top: 12px;
                padding-top: 16px;
            }
            QGroupBox::title { subcontrol-origin: margin; left: 12px; color: #e3e6f7; font-weight: 600; }
            QPushButton {
                background-color: #586dff;
                padding: 8px 16px;
                border-radius: 6px;
                color: white;
                font-weight: 600;
            }
            QPushButton:hover { background-color: #6f83ff; }
            """
        )

    def _create_double_field(
        self,
        label_text: str,
        *,
        decimals: int = 2,
        minimum: float,
        maximum: float,
        step: float,
    ) -> Tuple[QLabel, QLineEdit]:
        label = QLabel(label_text)
        line = QLineEdit()
        line.setAlignment(Qt.AlignmentFlag.AlignRight)
        line.setPlaceholderText(f"{minimum:.{decimals}f} – {maximum:.{decimals}f}")
        line.setProperty("decimals", decimals)
        line.setProperty("min", minimum)
        line.setProperty("max", maximum)
        line.setProperty("step", step)
        return label, line

    def _on_export_toggled(self, checked: bool) -> None:
        self._export_selector.setEnabled(checked)

    def _on_accept(self) -> None:
        try:
            overrides = self._collect_overrides()
            extras = self._collect_extras()
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid value", str(exc))
            return
        self._state = {"overrides": overrides, **extras}
        self.accept()

    def _collect_overrides(self) -> Dict[str, float]:
        overrides: Dict[str, float] = {}
        for key, field in (
            ("threshold", self._threshold[1]),
            ("min_duration_ms", self._min_duration[1]),
            ("max_duration_ms", self._max_duration[1]),
            ("max_gap_ms", self._max_gap[1]),
            ("min_peak_ratio", self._min_peak[1]),
            ("min_mean_ratio", self._min_mean[1]),
            ("context_ms", self._context[1]),
            ("smoothing_ms", self._smoothing[1]),
            ("norm_percentile", self._norm_percentile[1]),
        ):
            overrides[key] = self._sanitize_float(field)
        return overrides

    def _sanitize_float(self, field: QLineEdit) -> float:
        text = field.text().strip()
        decimals = field.property("decimals") or 2
        minimum = field.property("min") or 0.0
        maximum = field.property("max") or 100.0
        if not text:
            return float(minimum)
        try:
            value = float(text)
        except ValueError:
            raise ValueError(f"{field.placeholderText()} expects a number")
        if value < minimum or value > maximum:
            raise ValueError(f"Value {value} out of bounds ({minimum}–{maximum})")
        return round(value, int(decimals))

    def _collect_extras(self) -> Dict[str, object]:
        export_dir: Optional[Path] = None
        if self._export_cb.isChecked():
            try:
                export_dir = self._export_selector.path()
            except ValueError:
                raise ValueError("Choose an export folder for segment WAVs")
        max_workers = self._worker_spin.value() if self._multiprocessing_cb.isChecked() else None
        return {
            "use_multiprocessing": self._multiprocessing_cb.isChecked(),
            "max_workers": max_workers,
            "export_segments_dir": export_dir,
        }

    def sync_with_config(self, config: DetectorConfig) -> None:
        overrides = {
            "threshold": config.threshold,
            "min_duration_ms": config.min_duration_ms,
            "max_duration_ms": config.max_duration_ms,
            "max_gap_ms": config.max_gap_ms,
            "min_peak_ratio": config.min_peak_ratio,
            "min_mean_ratio": config.min_mean_ratio,
            "context_ms": config.context_ms,
            "smoothing_ms": config.smoothing_ms,
            "norm_percentile": config.norm_percentile,
        }
        if self._state is None:
            self._populate_fields(overrides)
            self._multiprocessing_cb.setChecked(True)
            self._worker_spin.setEnabled(True)
            self._export_cb.setChecked(False)
            self._export_selector.setEnabled(False)
            self._export_selector.set_path(self._default_export_dir)
        else:
            stored_overrides = self._state.get("overrides", overrides)  # type: ignore[assignment]
            self._populate_fields(stored_overrides)  # type: ignore[arg-type]
            self._multiprocessing_cb.setChecked(bool(self._state.get("use_multiprocessing", False)))
            self._worker_spin.setEnabled(self._multiprocessing_cb.isChecked())
            worker_count = self._state.get("max_workers")
            if isinstance(worker_count, int):
                self._worker_spin.setValue(worker_count)
            export_dir = self._state.get("export_segments_dir")
            self._export_cb.setChecked(export_dir is not None)
            self._export_selector.setEnabled(self._export_cb.isChecked())
            if export_dir:
                self._export_selector.set_path(Path(export_dir))

    def _populate_fields(self, overrides: Dict[str, float]) -> None:
        for key, field in (
            ("threshold", self._threshold[1]),
            ("min_duration_ms", self._min_duration[1]),
            ("max_duration_ms", self._max_duration[1]),
            ("max_gap_ms", self._max_gap[1]),
            ("min_peak_ratio", self._min_peak[1]),
            ("min_mean_ratio", self._min_mean[1]),
            ("context_ms", self._context[1]),
            ("smoothing_ms", self._smoothing[1]),
            ("norm_percentile", self._norm_percentile[1]),
        ):
            value = overrides.get(key)
            if value is not None:
                field.setText(f"{value}")

    def apply_to_config(self, config: DetectorConfig) -> Tuple[DetectorConfig, Dict[str, object]]:
        if self._state is None:
            overrides = {
                "threshold": config.threshold,
                "min_duration_ms": config.min_duration_ms,
                "max_duration_ms": config.max_duration_ms,
                "max_gap_ms": config.max_gap_ms,
                "min_peak_ratio": config.min_peak_ratio,
                "min_mean_ratio": config.min_mean_ratio,
                "context_ms": config.context_ms,
                "smoothing_ms": config.smoothing_ms,
                "norm_percentile": config.norm_percentile,
            }
            extras = {
                "use_multiprocessing": False,
                "max_workers": None,
                "export_segments_dir": None,
            }
        else:
            overrides = self._state["overrides"]  # type: ignore[index]
            extras = {
                key: self._state.get(key)
                for key in ("use_multiprocessing", "max_workers", "export_segments_dir")
            }

        updated = replace(config, **overrides)
        return updated, extras

    def eventFilter(self, obj, event):  # type: ignore[override]
        if event.type() == QEvent.Type.Wheel and obj in {self._worker_spin, self._worker_spin.lineEdit()}:
            return True
        return super().eventFilter(obj, event)

    def reset_state(self) -> None:
        self._state = None


class MainWindow(QMainWindow):
    def __init__(self, *, default_config: Path | None = None) -> None:
        super().__init__()
        self.setWindowTitle("Tinkerbirds Studio")
        self.resize(1360, 860)
        self._thread: Optional[QThread] = None
        self._worker: Optional[SegmentDetectionWorker] = None
        self._progress_totals: Dict[str, int] = {}
        self._progress_counts: Dict[str, int] = {}
        self._latest_output: Optional[Path] = None
        self._options_dialog = DetectorOptionsDialog(self, default_export_dir=Path("exports/segments"))
        self._pitch_detection_dialog = DetectorOptionsDialog(self, default_export_dir=Path("exports/pitch_segments"))
        self._pitch_config = PitchTrackingConfig(
            window_size=4096,
            hop_length=512,
            freq_min=1000.0,
            freq_max=1500.0,
            amplitude_threshold_percent=25.0,
            max_range_hz=200.0,
        )
        self._pitch_thread: Optional[QThread] = None
        self._pitch_worker: Optional[PitchTrackingWorker] = None
        self._pitch_progress_totals: Dict[str, int] = {}
        self._pitch_progress_counts: Dict[str, int] = {}
        self._pitch_segments_df: Optional[pd.DataFrame] = None
        self._pitch_preview_items: List[Dict[str, object]] = []
        self._pitch_preview_index: int = 0
        self._pitch_audio_cache: Dict[Path, Tuple[np.ndarray, int]] = {}
        self._synth_distribution_fields: Dict[str, Dict[str, object]] = {}
        self._synth_sequence_gap_spins: List[QDoubleSpinBox] = []
        self._synth_sequence_gap_spins_placeholder: Optional[QLabel] = None
        self._no_wheel_widgets: Set[QObject] = set()
        self._synth_player = QMediaPlayer()
        self._synth_audio_output = QAudioOutput()
        self._synth_player.setAudioOutput(self._synth_audio_output)
        self._last_synth_path: Optional[Path] = None
        self._last_waveform: Optional[np.ndarray] = None
        self._last_waveform_sr: Optional[int] = None
        self._preview_temp_file: Optional[Path] = None
        self._preview_is_temp: bool = False
        self._last_synth_metadata: Optional[pd.DataFrame] = None
        self._synth_auto_group: Optional[QWidget] = None
        self._synth_auto_tabs: Optional[QTabWidget] = None
        self._auto_detector_selector: Optional[PathSelector] = None
        self._auto_raw_list: Optional[QListWidget] = None
        self._auto_raw_remove_button: Optional[QPushButton] = None
        self._auto_primary_list: Optional[QListWidget] = None
        self._auto_primary_remove_button: Optional[QPushButton] = None
        self._auto_secondary_list: Optional[QListWidget] = None
        self._auto_secondary_remove_button: Optional[QPushButton] = None
        self._auto_blend_slider: Optional[QSlider] = None
        self._auto_blend_label: Optional[QLabel] = None
        self._auto_song_count_spin: Optional[QSpinBox] = None
        self._auto_sequence_count_spin: Optional[QSpinBox] = None
        self._auto_sequence_gap_spin: Optional[QDoubleSpinBox] = None
        self._auto_pitch_window_spin: Optional[QSpinBox] = None
        self._auto_pitch_hop_spin: Optional[QSpinBox] = None
        self._auto_pitch_min_spin: Optional[QSpinBox] = None
        self._auto_pitch_max_spin: Optional[QSpinBox] = None
        self._auto_pitch_threshold_spin: Optional[QSpinBox] = None
        self._auto_pitch_range_spin: Optional[QSpinBox] = None
        self._auto_pitch_config = PitchTrackingConfig(
            window_size=2048,
            hop_length=256,
            freq_min=900.0,
            freq_max=1600.0,
            amplitude_threshold_percent=10.0,
            max_range_hz=200.0,
        )
        self._metrics_group: Optional[QGroupBox] = None
        self._metrics_text_label: Optional[QLabel] = None
        self._metrics_plot_label: Optional[QLabel] = None
        self._metrics_df: Optional[pd.DataFrame] = None
        self._metrics_categories: List[Dict[str, str]] = []
        self._metrics_category_input: Optional[QLineEdit] = None
        self._metrics_category_list: Optional[QListWidget] = None
        self._metrics_category_remove_button: Optional[QPushButton] = None
        self._population_defaults = self._load_population_defaults()

        self._build_ui(default_config=default_config)

    def _load_population_defaults(self) -> Dict[str, Dict[str, float]]:
        defaults = {
            "allopatric": {
                "duration_s": 0.07,
                "silence_s": 0.075,
                "frequency_hz": 1185.0,
                "notes": 16.0,
            },
            "hybrid": {
                "duration_s": 0.066,
                "silence_s": 0.10,
                "frequency_hz": 1265.0,
                "notes": 19.0,
            },
        }
        path = Path("figures/population_comparison.json")
        if path.exists():
            try:
                with path.open("r", encoding="utf-8") as fh:
                    data = json.load(fh)
                for pop in ("allopatric", "hybrid"):
                    stats = data.get(pop)
                    if not stats:
                        continue
                    duration_ms = float(stats.get("mean_duration_ms", defaults[pop]["duration_s"] * 1000.0))
                    duration_s = max(duration_ms / 1000.0, 1e-3)
                    silence_ms = stats.get("mean_inter_note_silence_ms")
                    if silence_ms is not None:
                        silence_s = max(float(silence_ms) / 1000.0, 0.0)
                    else:
                        seg_rate = float(stats.get("mean_segments_per_second", 6.0))
                        if seg_rate <= 0:
                            seg_rate = 6.0
                        interval_s = 1.0 / seg_rate
                        silence_s = max(interval_s - duration_s, 0.0)
                    freq_hz = float(stats.get("mean_dominant_freq_hz", defaults[pop]["frequency_hz"]))
                    notes = float(stats.get("mean_sequence_segment_count", defaults[pop]["notes"]))
                    defaults[pop] = {
                        "duration_s": duration_s,
                        "silence_s": silence_s,
                        "frequency_hz": freq_hz,
                        "notes": max(1.0, notes),
                    }
            except Exception:
                pass
        return defaults

    def _register_no_wheel(self, widget: Optional[QObject]) -> None:
        if widget is None:
            return
        if isinstance(widget, QWidget):
            widget.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        widget.installEventFilter(self)
        self._no_wheel_widgets.add(widget)
        if hasattr(widget, "lineEdit"):
            editor = widget.lineEdit()
            if editor is not None:
                editor.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
                editor.installEventFilter(self)
                self._no_wheel_widgets.add(editor)

    def eventFilter(self, obj, event):  # type: ignore[override]
        if obj in self._no_wheel_widgets and event.type() == QEvent.Type.Wheel:
            return True
        return super().eventFilter(obj, event)

    def _build_ui(self, *, default_config: Path | None) -> None:
        self.setStyleSheet(
            """
            QMainWindow { background-color: #171a24; color: #f2f4ff; }
            QLabel#HeroTitle { font-size: 40px; font-weight: 700; color: #f8f9ff; letter-spacing: 1px; }
            QLabel#HeroSubtitle { color: #bac0d6; font-size: 16px; }
            QLabel#SectionTitle { font-size: 26px; font-weight: 700; color: #f6f7ff; }
            QLabel#SectionSubtitle { color: #b6bbcf; }
            QFrame#LandingCard {
                border-radius: 20px;
                background-color: rgba(255,255,255,0.04);
                border: 1px solid rgba(255,255,255,0.05);
                transition: all 120ms ease;
            }
            QFrame#LandingCard:hover {
                background-color: rgba(88,110,255,0.12);
                border-color: rgba(88,110,255,0.35);
            }
            QPushButton {
                background-color: #5a73ff;
                color: white;
                padding: 10px 20px;
                border-radius: 10px;
                font-weight: 600;
            }
            QPushButton:hover { background-color: #7387ff; }
            QListWidget {
                background-color: #121520;
                border: 1px solid rgba(255,255,255,0.08);
                border-radius: 12px;
            }
            QListWidget::item { padding: 10px; }
            QListWidget::item:selected { background-color: rgba(90,115,255,0.4); }
            QGroupBox {
                border: 1px solid rgba(255,255,255,0.08);
                border-radius: 16px;
                margin-top: 16px;
                padding-top: 22px;
                background-color: rgba(255,255,255,0.02);
            }
            QGroupBox::title { left: 18px; color: #e3e6f7; font-weight: 600; }
            QProgressBar {
                border: 1px solid rgba(255,255,255,0.08);
                border-radius: 10px;
                height: 24px;
                background-color: #121520;
            }
            QProgressBar::chunk { border-radius: 10px; background: qlineargradient(x1:0, x2:1, stop:0 #5ad1ff, stop:1 #5973ff); }
            """
        )

        central = QWidget()
        central_layout = QVBoxLayout(central)
        central_layout.setContentsMargins(0, 0, 0, 0)
        central_layout.setSpacing(0)

        self._stack = QStackedWidget()
        central_layout.addWidget(self._stack)

        self._landing_page = self._create_landing_page()
        self._segmentation_page = self._create_segmentation_page(default_config)
        self._pitch_page = self._create_pitch_page(default_config)
        self._synthesis_page = self._create_synthesis_page()

        self._stack.addWidget(self._landing_page)
        self._stack.addWidget(self._segmentation_page)
        self._stack.addWidget(self._pitch_page)
        self._stack.addWidget(self._synthesis_page)

        self.setCentralWidget(central)
        self._load_config_into_dialog(default_config)
        self._stack.setCurrentWidget(self._landing_page)

    def _create_landing_page(self) -> QWidget:
        container = QWidget()
        container_layout = QVBoxLayout(container)
        container_layout.setContentsMargins(40, 40, 40, 40)
        container_layout.setSpacing(32)

        hero = QWidget()
        hero_layout = QVBoxLayout(hero)
        hero_layout.setSpacing(12)
        title = QLabel("Tinkerbirds Studio")
        title.setObjectName("HeroTitle")
        hero_layout.addWidget(title)

        image_path = ASSETS_DIR / "landing_image.png"
        if image_path.exists():
            image_label = QLabel()
            pixmap = QPixmap(str(image_path))
            image_label.setPixmap(
                pixmap.scaledToWidth(900, Qt.TransformationMode.SmoothTransformation)
            )
            image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            image_label.setContentsMargins(0, 12, 0, 12)
            hero_layout.addWidget(image_label)

        container_layout.addWidget(hero)

        cards_area = QHBoxLayout()
        cards_area.setSpacing(24)
        cards = [
            (
                "Automatic segmentation",
                "Deploy the calibrated detector, export CSV annotations, and audition highlight spectrograms with a single click.",
                self._show_segmentation_page,
            ),
            (
                "Pitch tracking",
                "Visualise frequency trajectories and extract dominant contours across populations. Coming soon.",
                self._show_pitch_page,
            ),
            (
                "Song synthesis",
                "Blend syllables, create hybrid phrases, and preview new songs.",
                self._show_synthesis_page,
            ),
        ]

        for title, description, handler in cards:
            card = QFrame()
            card.setObjectName("LandingCard")
            card_layout = QVBoxLayout(card)
            card_layout.setSpacing(16)
            card_title = QLabel(title)
            card_title.setStyleSheet("font-size: 20px; font-weight: 600; color: #f7f8ff;")
            card_layout.addWidget(card_title)
            card_desc = QLabel(description)
            card_desc.setStyleSheet("color: #c3c8db;")
            card_desc.setWordWrap(True)
            card_layout.addWidget(card_desc, 1)
            card_button = QPushButton("Explore")
            card_button.clicked.connect(handler)
            card_button.setCursor(Qt.CursorShape.PointingHandCursor)
            card_layout.addWidget(card_button, 0, Qt.AlignmentFlag.AlignLeft)
            cards_area.addWidget(card, 1)

        container_layout.addLayout(cards_area)
        container_layout.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(container)
        page = QWidget()
        page_layout = QVBoxLayout(page)
        page_layout.setContentsMargins(0, 0, 0, 0)
        page_layout.addWidget(scroll)
        return page

    def _create_segmentation_page(self, default_config: Path | None) -> QWidget:
        wrapper = QWidget()
        wrapper_layout = QVBoxLayout(wrapper)
        wrapper_layout.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        wrapper_layout.addWidget(scroll)

        content = QWidget()
        scroll.setWidget(content)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(32, 28, 32, 28)
        layout.setSpacing(20)

        header_row = QHBoxLayout()
        back_button = QPushButton("← Landing")
        back_button.setFixedWidth(140)
        back_button.clicked.connect(self._show_landing_page)
        header_row.addWidget(back_button, 0, Qt.AlignmentFlag.AlignLeft)
        header_row.addStretch(1)
        layout.addLayout(header_row)

        section_title = QLabel("Automatic segmentation")
        section_title.setObjectName("SectionTitle")
        layout.addWidget(section_title)
        section_subtitle = QLabel(
            "Bundle datasets, fine-tune detector parameters, and export annotated whistles with preview spectrograms."
        )
        section_subtitle.setWordWrap(True)
        section_subtitle.setObjectName("SectionSubtitle")
        layout.addWidget(section_subtitle)

        layout.addWidget(self._build_paths_group(default_config))
        layout.addWidget(self._build_datasets_group())
        layout.addWidget(self._build_actions_group())
        layout.addWidget(self._build_log_group())
        layout.addWidget(self._build_metrics_group())

        layout.addStretch(1)
        return wrapper

    def _create_pitch_page(self, default_config: Path | None) -> QWidget:
        wrapper = QWidget()
        wrapper_layout = QVBoxLayout(wrapper)
        wrapper_layout.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        wrapper_layout.addWidget(scroll)

        content = QWidget()
        scroll.setWidget(content)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(32, 28, 32, 28)
        layout.setSpacing(20)

        header_row = QHBoxLayout()
        back_button = QPushButton("← Landing")
        back_button.setFixedWidth(140)
        back_button.clicked.connect(self._show_landing_page)
        header_row.addWidget(back_button, 0, Qt.AlignmentFlag.AlignLeft)
        header_row.addStretch(1)
        layout.addLayout(header_row)

        title = QLabel("Pitch tracking")
        title.setObjectName("SectionTitle")
        layout.addWidget(title)
        subtitle = QLabel(
            "Extract dominant frequency contours from existing segments or raw recordings, tune parameters visually, then export batch pitch tracks."
        )
        subtitle.setWordWrap(True)
        subtitle.setObjectName("SectionSubtitle")
        layout.addWidget(subtitle)

        layout.addWidget(self._build_pitch_step1(default_config))
        layout.addWidget(self._build_pitch_step2())
        layout.addWidget(self._build_pitch_step3())
        self._on_pitch_mode_changed(self._pitch_mode_segments.isChecked())
        layout.addStretch(1)
        return wrapper

    def _build_pitch_step1(self, default_config: Path | None) -> QWidget:
        group = QGroupBox("Step 1 — Select input source")
        layout = QVBoxLayout(group)
        layout.setSpacing(12)

        self._pitch_mode_segments = QRadioButton("Use existing segment folders")
        self._pitch_mode_raw = QRadioButton("Use raw recordings (auto-segment)")
        self._pitch_mode_segments.setChecked(True)

        self._pitch_mode_group = QButtonGroup(self)
        self._pitch_mode_group.addButton(self._pitch_mode_segments)
        self._pitch_mode_group.addButton(self._pitch_mode_raw)

        layout.addWidget(self._pitch_mode_segments)
        layout.addWidget(self._pitch_mode_raw)

        # Segments container
        self._pitch_segments_container = QGroupBox("Segment folders")
        seg_layout = QVBoxLayout(self._pitch_segments_container)
        seg_layout.setSpacing(10)

        seg_hint = QLabel("Add one or more folders containing individual segment WAV files.")
        seg_hint.setWordWrap(True)
        seg_layout.addWidget(seg_hint)

        self._pitch_segment_list = QListWidget()
        self._pitch_segment_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._pitch_segment_list.itemSelectionChanged.connect(self._on_pitch_segment_selection_changed)
        self._pitch_segment_list.itemDoubleClicked.connect(self._on_pitch_segment_rename)
        seg_layout.addWidget(self._pitch_segment_list, 1)

        seg_buttons = QHBoxLayout()
        seg_buttons.setSpacing(10)
        self._pitch_segment_add_button = QPushButton("Add folder")
        self._pitch_segment_add_button.clicked.connect(self._on_pitch_segment_add)
        self._pitch_segment_add_button.setCursor(Qt.CursorShape.PointingHandCursor)
        seg_buttons.addWidget(self._pitch_segment_add_button)

        self._pitch_segment_remove_button = QPushButton("Remove selected")
        self._pitch_segment_remove_button.setEnabled(False)
        self._pitch_segment_remove_button.clicked.connect(self._on_pitch_segment_remove)
        self._pitch_segment_remove_button.setCursor(Qt.CursorShape.PointingHandCursor)
        seg_buttons.addWidget(self._pitch_segment_remove_button)
        seg_buttons.addStretch(1)
        seg_layout.addLayout(seg_buttons)

        layout.addWidget(self._pitch_segments_container)

        # Raw container
        self._pitch_raw_container = QGroupBox("Raw recordings")
        raw_layout = QVBoxLayout(self._pitch_raw_container)
        raw_layout.setSpacing(10)

        raw_hint = QLabel(
            "Select full-length recordings. We'll reuse the segmentation detector to obtain segments before tracking pitch."
        )
        raw_hint.setWordWrap(True)
        raw_layout.addWidget(raw_hint)

        default_detector_config = (
            default_config if default_config is not None else Path("config/flat_whistle_detector.json").resolve()
        )
        self._pitch_detector_selector = PathSelector("Detector JSON", default_detector_config, file_mode=True)
        raw_layout.addWidget(self._pitch_detector_selector)
        self._pitch_detector_selector.pathChanged.connect(self._refresh_pitch_preview_from_raw)

        raw_buttons = QHBoxLayout()
        self._pitch_detection_options_button = QPushButton("Segmentation options…")
        self._pitch_detection_options_button.clicked.connect(self._open_pitch_detection_options)
        self._pitch_detection_options_button.setCursor(Qt.CursorShape.PointingHandCursor)
        raw_buttons.addWidget(self._pitch_detection_options_button)
        raw_buttons.addStretch(1)
        raw_layout.addLayout(raw_buttons)

        self._pitch_raw_list = QListWidget()
        self._pitch_raw_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._pitch_raw_list.itemSelectionChanged.connect(self._on_pitch_raw_selection_changed)
        self._pitch_raw_list.itemDoubleClicked.connect(self._on_pitch_raw_rename)
        raw_layout.addWidget(self._pitch_raw_list, 1)

        raw_buttons2 = QHBoxLayout()
        self._pitch_raw_add_button = QPushButton("Add folder")
        self._pitch_raw_add_button.clicked.connect(self._on_pitch_raw_add)
        self._pitch_raw_add_button.setCursor(Qt.CursorShape.PointingHandCursor)
        raw_buttons2.addWidget(self._pitch_raw_add_button)

        self._pitch_raw_remove_button = QPushButton("Remove selected")
        self._pitch_raw_remove_button.clicked.connect(self._on_pitch_raw_remove)
        self._pitch_raw_remove_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self._pitch_raw_remove_button.setEnabled(False)
        raw_buttons2.addWidget(self._pitch_raw_remove_button)
        raw_buttons2.addStretch(1)
        raw_layout.addLayout(raw_buttons2)

        layout.addWidget(self._pitch_raw_container)

        self._pitch_mode_segments.toggled.connect(self._on_pitch_mode_changed)

        return group

    def _build_pitch_step2(self) -> QWidget:
        group = QGroupBox("Step 2 — Tune pitch tracking parameters")
        layout = QVBoxLayout(group)
        layout.setSpacing(14)

        grid = QGridLayout()
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(10)

        self._pitch_window_spin = QSpinBox()
        self._pitch_window_spin.setRange(128, 8192)
        self._pitch_window_spin.setSingleStep(64)
        self._pitch_window_spin.setValue(self._pitch_config.window_size)
        self._register_no_wheel(self._pitch_window_spin)

        self._pitch_hop_spin = QSpinBox()
        self._pitch_hop_spin.setRange(10, 1000)
        self._pitch_hop_spin.setSingleStep(10)
        self._pitch_hop_spin.setValue(self._pitch_config.hop_length)
        self._register_no_wheel(self._pitch_hop_spin)

        self._pitch_min_freq_spin = QSpinBox()
        self._pitch_min_freq_spin.setRange(0, 20000)
        self._pitch_min_freq_spin.setSingleStep(100)
        self._pitch_min_freq_spin.setValue(int(self._pitch_config.freq_min))
        self._register_no_wheel(self._pitch_min_freq_spin)

        self._pitch_max_freq_spin = QSpinBox()
        self._pitch_max_freq_spin.setRange(0, 24000)
        self._pitch_max_freq_spin.setSingleStep(100)
        self._pitch_max_freq_spin.setValue(int(self._pitch_config.freq_max))
        self._register_no_wheel(self._pitch_max_freq_spin)

        self._pitch_threshold_spin = QSpinBox()
        self._pitch_threshold_spin.setRange(0, 100)
        self._pitch_threshold_spin.setSingleStep(5)
        self._pitch_threshold_spin.setValue(int(self._pitch_config.amplitude_threshold_percent))
        self._register_no_wheel(self._pitch_threshold_spin)

        self._pitch_range_spin = QSpinBox()
        self._pitch_range_spin.setRange(0, 5000)
        self._pitch_range_spin.setSingleStep(50)
        self._pitch_range_spin.setValue(int(self._pitch_config.max_range_hz))
        self._register_no_wheel(self._pitch_range_spin)

        grid.addWidget(QLabel("Window size (samples)"), 0, 0)
        grid.addWidget(self._pitch_window_spin, 1, 0)
        grid.addWidget(QLabel("Hop length (samples)"), 0, 1)
        grid.addWidget(self._pitch_hop_spin, 1, 1)
        grid.addWidget(QLabel("Min frequency (Hz)"), 0, 2)
        grid.addWidget(self._pitch_min_freq_spin, 1, 2)
        grid.addWidget(QLabel("Max frequency (Hz)"), 2, 0)
        grid.addWidget(self._pitch_max_freq_spin, 3, 0)
        grid.addWidget(QLabel("Amplitude threshold (%)"), 2, 1)
        grid.addWidget(self._pitch_threshold_spin, 3, 1)
        grid.addWidget(QLabel("Max contour range (Hz)"), 2, 2)
        grid.addWidget(self._pitch_range_spin, 3, 2)
        layout.addLayout(grid)

        preview_row = QHBoxLayout()
        preview_row.setSpacing(12)
        self._pitch_preview_update_button = QPushButton("Refresh preview")
        self._pitch_preview_update_button.clicked.connect(self._on_refresh_preview_clicked)
        self._pitch_preview_update_button.setCursor(Qt.CursorShape.PointingHandCursor)
        preview_row.addWidget(self._pitch_preview_update_button)

        nav_row = QHBoxLayout()
        nav_row.setSpacing(12)
        self._pitch_prev_button = QPushButton("◀ Previous")
        self._pitch_prev_button.clicked.connect(self._show_previous_preview)
        self._pitch_prev_button.setCursor(Qt.CursorShape.PointingHandCursor)
        nav_row.addWidget(self._pitch_prev_button)
        self._pitch_next_button = QPushButton("Next ▶")
        self._pitch_next_button.clicked.connect(self._show_next_preview)
        self._pitch_next_button.setCursor(Qt.CursorShape.PointingHandCursor)
        nav_row.addWidget(self._pitch_next_button)
        nav_row.addStretch(1)

        preview_container = QVBoxLayout()
        preview_container.addLayout(preview_row)
        preview_container.addLayout(nav_row)
        layout.addLayout(preview_container)

        self._pitch_preview_status = QLabel("No preview loaded yet.")
        self._pitch_preview_status.setStyleSheet("color: #a7abc2;")
        layout.addWidget(self._pitch_preview_status)

        self._pitch_preview_image = QLabel()
        self._pitch_preview_image.setFixedHeight(220)
        self._pitch_preview_image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._pitch_preview_image.setStyleSheet(
            "border: 1px solid rgba(255,255,255,0.08); border-radius: 12px; background-color: #10131d;"
        )
        layout.addWidget(self._pitch_preview_image)

        for spin in (
            self._pitch_window_spin,
            self._pitch_hop_spin,
            self._pitch_min_freq_spin,
            self._pitch_max_freq_spin,
            self._pitch_threshold_spin,
            self._pitch_range_spin,
        ):
            spin.valueChanged.connect(self._update_pitch_config)

        return group

    def _build_pitch_step3(self) -> QWidget:
        group = QGroupBox("Step 3 — Batch processing")
        layout = QVBoxLayout(group)
        layout.setSpacing(12)

        self._pitch_contours_selector = PathSelector(
            "Contours CSV",
            Path("reports/pitch_contours.csv").resolve(),
            file_mode=True,
            existing_only=False,
        )
        layout.addWidget(self._pitch_contours_selector)

        self._pitch_segments_output_selector = PathSelector(
            "Segments CSV (with pitch)",
            Path("reports/pitch_segments_with_pitch.csv").resolve(),
            file_mode=True,
            existing_only=False,
        )
        layout.addWidget(self._pitch_segments_output_selector)
        self._pitch_segments_output_selector.setVisible(False)

        self._pitch_run_button = QPushButton("Run pitch tracking")
        self._pitch_run_button.clicked.connect(self._on_pitch_run_clicked)
        self._pitch_run_button.setCursor(Qt.CursorShape.PointingHandCursor)
        layout.addWidget(self._pitch_run_button, 0, Qt.AlignmentFlag.AlignLeft)

        self._pitch_progress = QProgressBar()
        self._pitch_progress.setRange(0, 100)
        self._pitch_progress.setTextVisible(False)
        layout.addWidget(self._pitch_progress)

        self._pitch_log = QListWidget()
        self._pitch_log.setMaximumHeight(200)
        layout.addWidget(self._pitch_log)

        self._update_pitch_controls_enabled()
        return group

    def _collect_list_items(self, widget: QListWidget) -> List[Tuple[str, Optional[Path]]]:
        items: List[Tuple[str, Optional[Path]]] = []
        for row in range(widget.count()):
            item = widget.item(row)
            data = item.data(Qt.ItemDataRole.UserRole) or {}
            label = data.get("label", item.text())
            path_text = data.get("path", "")
            try:
                path = Path(path_text).expanduser().resolve() if path_text else None
            except Exception:
                path = None
            items.append((label, path))
        return items

    def _refresh_pitch_segment_items(self) -> None:
        if not hasattr(self, "_pitch_segment_list"):
            return
        if not self._pitch_mode_segments.isChecked():
            return
        dataset_files: List[Tuple[str, List[Path]]] = []
        for label, path in self._collect_list_items(self._pitch_segment_list):
            if path and path.exists():
                files = sorted([p for p in path.rglob("*.wav")])
                if files:
                    dataset_files.append((label, files))
        if not dataset_files:
            self._set_pitch_preview_items([])
            return
        label, files = random.choice(dataset_files)
        selected_files = files[:10]
        items: List[Dict[str, object]] = [
            {"type": "file", "dataset": label, "path": f, "start_time": 0.0}
            for f in selected_files
        ]
        self._set_pitch_preview_items(items)

    def _refresh_pitch_preview_from_raw(self) -> None:
        if self._pitch_mode_segments.isChecked():
            return
        datasets = self._collect_list_items(self._pitch_raw_list)
        audio_candidates: List[Tuple[str, List[Path]]] = []
        for label, path in datasets:
            if path and path.exists():
                files = sorted(
                    [
                        p
                        for p in path.rglob("*")
                        if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
                    ]
                )
                if files:
                    audio_candidates.append((label, files))
        if not audio_candidates:
            self._set_pitch_preview_items([])
            return
        label, files = random.choice(audio_candidates)
        audio_path = random.choice(files)
        try:
            detector_config_path = self._pitch_detector_selector.path()
            base_config = DetectorConfig.from_json(detector_config_path)
            detector_config, _ = self._pitch_detection_dialog.apply_to_config(base_config)
            segments, _ = detect_whistles(
                audio_path,
                threshold=detector_config.threshold,
                **detector_config.to_kwargs(),
            )
        except ValueError:
            self._pitch_append_log("Preview: set detector configuration path to preview raw recordings.")
            self._set_pitch_preview_items([])
            return
        except Exception as exc:
            self._pitch_append_log(f"Preview: failed to prepare raw segments ({exc})")
            self._set_pitch_preview_items([])
            return
        if not segments:
            self._pitch_append_log("Preview: no segments detected for preview.")
            self._set_pitch_preview_items([])
            return
        segments_sorted = sorted(segments, key=lambda s: s.start_sample)
        items: List[Dict[str, object]] = [
            {
                "type": "detected",
                "dataset": label,
                "audio_path": audio_path,
                "start": seg.start_sample,
                "end": seg.end_sample,
                "sample_rate": seg.sample_rate,
                "start_time": seg.start_time,
            }
            for seg in segments_sorted[:10]
        ]
        self._set_pitch_preview_items(items)

    def _build_preview_items_from_segments_df(self, df: Optional[pd.DataFrame]) -> List[Dict[str, object]]:
        if df is None or df.empty:
            return []
        if "population" in df.columns:
            grouped = df.groupby(["population", "audio_path"])
            dataset_label, audio_path = random.choice(list(grouped.groups.keys()))
            subset = grouped.get_group((dataset_label, audio_path))
        else:
            grouped = df.groupby("audio_path")
            audio_path = random.choice(list(grouped.groups.keys()))
            subset = grouped.get_group(audio_path)
            dataset_label = "dataset"
        time_column = "start_time_s" if "start_time_s" in subset.columns else "start_time"
        subset = subset.sort_values(time_column).head(10)
        items: List[Dict[str, object]] = []
        for row in subset.itertuples(index=False):
            items.append(
                {
                    "type": "detected",
                    "dataset": getattr(row, "population", dataset_label),
                    "audio_path": Path(row.audio_path),
                    "start": int(row.start_sample),
                    "end": int(row.end_sample),
                    "sample_rate": int(row.sample_rate),
                    "start_time": float(getattr(row, time_column, 0.0)),
                }
            )
        return items

    def _set_pitch_preview_items(self, items: List[Dict[str, object]]) -> None:
        items = items[:10]
        self._pitch_preview_items = items
        self._pitch_preview_index = 0
        self._pitch_audio_cache.clear()
        if items:
            self._generate_pitch_preview()
        else:
            if hasattr(self, "_pitch_preview_image"):
                self._pitch_preview_image.clear()
            if hasattr(self, "_pitch_preview_status"):
                self._pitch_preview_status.setText("No preview loaded yet.")
            self._update_pitch_nav_buttons()
        self._update_pitch_controls_enabled()

    def _update_pitch_controls_enabled(self) -> None:
        if not hasattr(self, "_pitch_mode_segments"):
            return
        has_items = bool(getattr(self, "_pitch_preview_items", []))
        for attr in [
            "_pitch_preview_update_button",
            "_pitch_prev_button",
            "_pitch_next_button",
        ]:
            if hasattr(self, attr):
                getattr(self, attr).setEnabled(has_items)
        if hasattr(self, "_pitch_run_button"):
            if self._pitch_mode_segments.isChecked():
                has_segments = bool([path for _, path in self._collect_list_items(self._pitch_segment_list) if path])
                self._pitch_run_button.setEnabled(has_segments)
            else:
                has_raw = bool([path for _, path in self._collect_list_items(self._pitch_raw_list) if path])
                self._pitch_run_button.setEnabled(has_raw)
        self._update_pitch_nav_buttons()

    def _update_pitch_nav_buttons(self) -> None:
        total = len(getattr(self, "_pitch_preview_items", []))
        if total == 0:
            prev_enabled = next_enabled = False
        else:
            prev_enabled = self._pitch_preview_index > 0
            next_enabled = self._pitch_preview_index < total - 1
        if hasattr(self, "_pitch_prev_button"):
            self._pitch_prev_button.setEnabled(prev_enabled)
        if hasattr(self, "_pitch_next_button"):
            self._pitch_next_button.setEnabled(next_enabled)

    def _show_previous_preview(self) -> None:
        if self._pitch_preview_index > 0:
            self._pitch_preview_index -= 1
            self._generate_pitch_preview()

    def _show_next_preview(self) -> None:
        if self._pitch_preview_index + 1 < len(self._pitch_preview_items):
            self._pitch_preview_index += 1
            self._generate_pitch_preview()

    def _get_cached_audio(self, audio_path: Path) -> Tuple[np.ndarray, int]:
        if audio_path not in self._pitch_audio_cache:
            samples, sr = load_audio_mono(audio_path)
            self._pitch_audio_cache[audio_path] = (samples, sr)
        return self._pitch_audio_cache[audio_path]

    def _on_refresh_preview_clicked(self) -> None:
        if self._pitch_mode_segments.isChecked():
            self._refresh_pitch_segment_items()
        else:
            self._refresh_pitch_preview_from_raw()

    def _on_pitch_mode_changed(self, segments_mode: bool) -> None:
        self._pitch_segments_container.setVisible(segments_mode)
        self._pitch_raw_container.setVisible(not segments_mode)
        if hasattr(self, "_pitch_segments_output_selector"):
            self._pitch_segments_output_selector.setVisible(not segments_mode)
            self._pitch_segments_output_selector.setEnabled(not segments_mode)
        self._pitch_segments_df = None
        if segments_mode:
            self._refresh_pitch_segment_items()
        else:
            self._set_pitch_preview_items([])
            self._refresh_pitch_preview_from_raw()
        self._update_pitch_controls_enabled()

    def _on_pitch_segment_selection_changed(self) -> None:
        self._pitch_segment_remove_button.setEnabled(bool(self._pitch_segment_list.selectedItems()))

    def _on_pitch_segment_add(self) -> None:
        dialog = QFileDialog(self, "Select segment folders")
        dialog.setFileMode(QFileDialog.FileMode.Directory)
        dialog.setOption(QFileDialog.Option.ShowDirsOnly, True)
        dialog.setOption(QFileDialog.Option.DontUseNativeDialog, True)
        if dialog.exec():
            for selected in dialog.selectedFiles():
                path = Path(selected)
                if not path.exists() or not path.is_dir():
                    self._pitch_append_log(f"Skipped invalid folder: {selected}")
                    continue
                label = path.name or str(path)
                data = {"label": label, "path": str(path)}
                item = QListWidgetItem(label)
                item.setData(Qt.ItemDataRole.UserRole, data)
                item.setToolTip(str(path))
                self._pitch_segment_list.addItem(item)
                self._pitch_append_log(f"Added segment folder: {label}")
                self._refresh_pitch_segment_items()

    def _on_pitch_segment_remove(self) -> None:
        for item in self._pitch_segment_list.selectedItems():
            row = self._pitch_segment_list.row(item)
            removed = item.text()
            self._pitch_segment_list.takeItem(row)
            self._pitch_append_log(f"Removed segment folder: {removed}")
        self._refresh_pitch_segment_items()

    def _on_pitch_segment_rename(self, item: QListWidgetItem) -> None:
        data = item.data(Qt.ItemDataRole.UserRole) or {}
        current = data.get("label", item.text())
        new_label, ok = QInputDialog.getText(self, "Rename segment dataset", "Display name", text=current)
        if ok and new_label.strip():
            data["label"] = new_label.strip()
            item.setText(new_label.strip())
            item.setData(Qt.ItemDataRole.UserRole, data)
            self._refresh_pitch_segment_items()

    def _on_pitch_raw_selection_changed(self) -> None:
        self._pitch_raw_remove_button.setEnabled(bool(self._pitch_raw_list.selectedItems()))

    def _on_pitch_raw_add(self) -> None:
        dialog = QFileDialog(self, "Select raw audio folders")
        dialog.setFileMode(QFileDialog.FileMode.Directory)
        dialog.setOption(QFileDialog.Option.ShowDirsOnly, True)
        dialog.setOption(QFileDialog.Option.DontUseNativeDialog, True)
        if dialog.exec():
            for selected in dialog.selectedFiles():
                path = Path(selected)
                if not path.exists() or not path.is_dir():
                    self._pitch_append_log(f"Skipped invalid folder: {selected}")
                    continue
                label = path.name or str(path)
                data = {"label": label, "path": str(path)}
                item = QListWidgetItem(label)
                item.setData(Qt.ItemDataRole.UserRole, data)
                item.setToolTip(str(path))
                self._pitch_raw_list.addItem(item)
                self._pitch_append_log(f"Added raw dataset: {label}")
        if not self._pitch_mode_segments.isChecked():
            self._refresh_pitch_preview_from_raw()

    def _on_pitch_raw_remove(self) -> None:
        for item in self._pitch_raw_list.selectedItems():
            row = self._pitch_raw_list.row(item)
            removed = item.text()
            self._pitch_raw_list.takeItem(row)
            self._pitch_append_log(f"Removed raw dataset: {removed}")
        if not self._pitch_mode_segments.isChecked():
            self._refresh_pitch_preview_from_raw()

    def _on_pitch_raw_rename(self, item: QListWidgetItem) -> None:
        data = item.data(Qt.ItemDataRole.UserRole) or {}
        current = data.get("label", item.text())
        new_label, ok = QInputDialog.getText(self, "Rename raw dataset", "Display name", text=current)
        if ok and new_label.strip():
            data["label"] = new_label.strip()
            item.setText(new_label.strip())
            item.setData(Qt.ItemDataRole.UserRole, data)

    def _open_pitch_detection_options(self) -> None:
        try:
            config_path = self._pitch_detector_selector.path()
        except ValueError:
            self._show_error("Select a detector configuration for raw recordings first.")
            return
        try:
            config = DetectorConfig.from_json(config_path)
        except Exception as exc:
            self._show_error("Failed to load detector configuration", details=str(exc))
            return
        self._pitch_detection_dialog.reset_state()
        self._pitch_detection_dialog.sync_with_config(config)
        self._pitch_detection_dialog.exec()
        self._refresh_pitch_preview_from_raw()

    def _update_pitch_config(self) -> None:
        if self._pitch_min_freq_spin.value() >= self._pitch_max_freq_spin.value():
            self._pitch_max_freq_spin.setValue(self._pitch_min_freq_spin.value() + 100)
        self._pitch_config = PitchTrackingConfig(
            window_size=self._pitch_window_spin.value(),
            hop_length=self._pitch_hop_spin.value(),
            freq_min=float(self._pitch_min_freq_spin.value()),
            freq_max=float(self._pitch_max_freq_spin.value()),
            amplitude_threshold_percent=float(self._pitch_threshold_spin.value()),
            max_range_hz=float(self._pitch_range_spin.value()),
        )
        if self._pitch_preview_items:
            self._generate_pitch_preview()

    def _generate_pitch_preview(self) -> None:
        if not self._pitch_preview_items:
            self._pitch_preview_status.setText("No preview loaded yet.")
            self._pitch_preview_image.clear()
            self._update_pitch_nav_buttons()
            return
        item = self._pitch_preview_items[self._pitch_preview_index]
        try:
            if item.get("type") == "file":
                path = item["path"]
                samples, sr = self._get_cached_audio(path)
                clip = samples
                descriptor = f"{item['dataset']} • {Path(path).name}"
            else:
                audio_path = item["audio_path"]
                start = int(item["start"])
                end = int(item["end"])
                samples, sr = self._get_cached_audio(audio_path)
                clip = samples[start:end]
                descriptor = f"{item['dataset']} • {Path(audio_path).name} @ {item['start_time']:.2f}s"
            if clip.size == 0:
                raise ValueError("Empty segment")
            preview_bytes = render_pitch_preview(clip, sr, self._pitch_config)
        except Exception as exc:
            self._show_error("Failed to generate preview", details=str(exc))
            return
        if preview_bytes is None:
            # Remove segment exceeding contour range and move to next
            if self._pitch_preview_items:
                self._pitch_preview_items.pop(self._pitch_preview_index)
                if self._pitch_preview_index >= len(self._pitch_preview_items) and self._pitch_preview_items:
                    self._pitch_preview_index = len(self._pitch_preview_items) - 1
            if self._pitch_preview_items:
                self._generate_pitch_preview()
            else:
                self._pitch_preview_image.clear()
                self._pitch_preview_status.setText("No preview loaded yet.")
                self._update_pitch_nav_buttons()
                self._update_pitch_controls_enabled()
            return
        pixmap = QPixmap()
        pixmap.loadFromData(preview_bytes)
        self._pitch_preview_image.setPixmap(
            pixmap.scaled(500, 260, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        )
        self._pitch_preview_status.setText(
            f"{descriptor}  ({self._pitch_preview_index + 1}/{len(self._pitch_preview_items)})"
        )
        self._update_pitch_nav_buttons()
        self._update_pitch_controls_enabled()

    def _on_pitch_run_clicked(self) -> None:
        mode = "segments" if self._pitch_mode_segments.isChecked() else "raw"
        try:
            contours_path = self._pitch_contours_selector.path()
        except ValueError:
            self._show_error("Set an output path for contours.")
            return

        if mode == "segments":
            datasets = [
                (label, path)
                for label, path in self._collect_list_items(self._pitch_segment_list)
                if path and path.exists()
            ]
            if not datasets:
                self._show_error("Add at least one segment folder before running pitch tracking.")
                return
            pitch_worker = PitchTrackingWorker(
                mode="segments",
                segment_datasets=datasets,
                raw_datasets=[],
                detection_config=None,
                detection_options={},
                pitch_config=self._pitch_config,
                contours_output=contours_path,
                segments_output=None,
            )
        else:
            raw_datasets = [
                (label, path)
                for label, path in self._collect_list_items(self._pitch_raw_list)
                if path and path.exists()
            ]
            if not raw_datasets:
                self._show_error("Add at least one raw recording folder before running pitch tracking.")
                return
            self._pitch_segments_df = None
            self._set_pitch_preview_items([])
            try:
                detector_config_path = self._pitch_detector_selector.path()
            except ValueError:
                self._show_error("Select a detector configuration for raw recordings.")
                return
            try:
                detector_config = DetectorConfig.from_json(detector_config_path)
            except Exception as exc:
                self._show_error("Failed to load detector configuration", details=str(exc))
                return
            detector_config, extras = self._pitch_detection_dialog.apply_to_config(detector_config)
            try:
                segments_output = self._pitch_segments_output_selector.path()
            except ValueError:
                self._show_error("Set an output path for segments with pitch.")
                return
            pitch_worker = PitchTrackingWorker(
                mode="raw",
                segment_datasets=[],
                raw_datasets=raw_datasets,
                detection_config=detector_config,
                detection_options=extras,
                pitch_config=self._pitch_config,
                contours_output=contours_path,
                segments_output=segments_output,
            )

        self._pitch_run_button.setEnabled(False)
        self._pitch_progress.setValue(0)
        self._pitch_progress_totals = {}
        self._pitch_progress_counts = {}
        self._pitch_append_log("Starting pitch tracking…")

        self._pitch_thread = QThread(self)
        self._pitch_worker = pitch_worker
        self._pitch_worker.moveToThread(self._pitch_thread)
        self._pitch_thread.started.connect(self._pitch_worker.run)
        self._pitch_worker.progress.connect(self._on_pitch_worker_progress)
        self._pitch_worker.finished.connect(self._on_pitch_worker_finished)
        self._pitch_worker.error.connect(self._on_pitch_worker_error)
        self._pitch_worker.finished.connect(self._pitch_thread.quit)
        self._pitch_worker.finished.connect(self._pitch_worker.deleteLater)
        self._pitch_thread.finished.connect(self._pitch_thread.deleteLater)
        self._pitch_thread.start()

    def _pitch_append_log(self, message: str) -> None:
        timestamp = dt.datetime.now().strftime("%H:%M:%S")
        self._pitch_log.addItem(f"[{timestamp}] {message}")
        self._pitch_log.scrollToBottom()

    @pyqtSlot(str, str, int, int)
    def _on_pitch_worker_progress(self, dataset: str, name: str, index: int, total: int) -> None:
        self._pitch_progress_totals[dataset] = total
        self._pitch_progress_counts[dataset] = index
        total_items = sum(self._pitch_progress_totals.values()) or 1
        completed = sum(
            min(count, self._pitch_progress_totals.get(label, 0))
            for label, count in self._pitch_progress_counts.items()
        )
        self._pitch_progress.setValue(int((completed / total_items) * 100))
        self._pitch_append_log(f"{dataset}: {name} ({index}/{total})")

    @pyqtSlot(object, object)
    def _on_pitch_worker_finished(self, contours_path: Path, segments_path: Optional[Path]) -> None:
        contours_path = Path(contours_path)
        segments_path = Path(segments_path) if segments_path else None
        self._pitch_append_log(f"Contours saved to {contours_path}")
        if segments_path:
            self._pitch_append_log(f"Segments with pitch saved to {segments_path}")
        if self._pitch_worker and getattr(self._pitch_worker, "segments_df", None) is not None:
            self._pitch_segments_df = self._pitch_worker.segments_df
            items = self._build_preview_items_from_segments_df(self._pitch_segments_df)
            self._set_pitch_preview_items(items)
        elif self._pitch_mode_segments.isChecked():
            self._refresh_pitch_segment_items()
        self._pitch_run_button.setEnabled(True)
        self._pitch_progress.setValue(100)
        self._pitch_worker = None
        self._pitch_thread = None
        self._update_pitch_controls_enabled()

    @pyqtSlot(str)
    def _on_pitch_worker_error(self, trace: str) -> None:
        self._pitch_append_log("ERROR: " + trace.splitlines()[-1])
        self._show_error("Pitch tracking failed", details=trace)
        self._pitch_run_button.setEnabled(True)
        self._pitch_worker = None
        self._pitch_thread = None
        self._update_pitch_controls_enabled()

    def _on_synth_mode_changed(self, manual: bool) -> None:
        manual = self._synth_mode_manual.isChecked()
        if self._synth_manual_group is not None:
            self._synth_manual_group.setVisible(manual)
        if self._synth_auto_group is not None:
            self._synth_auto_group.setVisible(not manual)
        self._synth_run_button.setEnabled(True)
        self._synth_run_button.setText("Generate manual song" if manual else "Run auto synthesis")
        if manual:
            self._update_synth_defaults(self._synth_blend_slider.value() / 100.0)
        else:
            self._update_auto_blend_state()

    def _on_sequence_count_changed(self, value: int) -> None:
        for spin in self._synth_sequence_gap_spins:
            spin.deleteLater()
        self._synth_sequence_gap_spins = []
        if self._synth_sequence_gap_spins_placeholder is not None:
            self._synth_sequence_gap_spins_placeholder.deleteLater()
            self._synth_sequence_gap_spins_placeholder = None
        while self._synth_sequence_gap_layout.count():
            item = self._synth_sequence_gap_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        value = max(1, value)
        gaps_needed = value - 1
        for idx in range(gaps_needed):
            spin = QDoubleSpinBox()
            spin.setRange(0.0, 10.0)
            spin.setDecimals(3)
            spin.setSingleStep(0.05)
            spin.setValue(0.5)
            self._register_no_wheel(spin)
            self._synth_sequence_gap_layout.addWidget(QLabel(f"Gap after sequence {idx + 1}"))
            self._synth_sequence_gap_layout.addWidget(spin)
            self._synth_sequence_gap_spins.append(spin)
        if gaps_needed == 0:
            placeholder = QLabel("Single sequence — no inter-sequence silence")
            placeholder.setStyleSheet("color: #9aa0b5;")
            self._synth_sequence_gap_layout.addWidget(placeholder)
            self._synth_sequence_gap_spins_placeholder = placeholder
        else:
            self._synth_sequence_gap_spins_placeholder = None

    def _collect_distribution_spec(self, key: str) -> DistributionSpec:
        field = self._synth_distribution_fields[key]
        base_value = float(field["base"].value())
        is_int = field["is_int"]
        if is_int:
            base_value = max(1, int(round(base_value)))
        std_dev = None
        if field["vary"].isChecked():
            std_dev = float(field["std"].value())
            if std_dev < 0:
                std_dev = 0.0
            if is_int:
                std_dev = float(max(0.0, std_dev))
        return DistributionSpec(base=base_value, std_dev=std_dev, is_int=is_int)

    def _collect_sequence_gaps(self, count: int) -> List[float]:
        gaps = [spin.value() for spin in self._synth_sequence_gap_spins[: max(0, count - 1)]]
        while len(gaps) < max(0, count - 1):
            gaps.append(0.0)
        return gaps

    def _append_synth_log(self, message: str) -> None:
        timestamp = dt.datetime.now().strftime("%H:%M:%S")
        self._synth_log.addItem(f"[{timestamp}] {message}")
        self._synth_log.scrollToBottom()

    def _default_export_path(self, filename: str) -> Path:
        try:
            base_dir = self._synth_output_selector.path()
        except ValueError:
            base_dir = None
        if base_dir:
            return Path(base_dir) / filename
        return Path(filename)

    def _cleanup_preview_file(self) -> None:
        if self._preview_temp_file and self._preview_is_temp and self._preview_temp_file.exists():
            try:
                self._preview_temp_file.unlink()
            except Exception:
                pass
        self._preview_temp_file = None
        self._preview_is_temp = False

    def _prepare_preview_audio(self, waveform: np.ndarray, sample_rate: int) -> Optional[Path]:
        self._cleanup_preview_file()
        try:
            tmp = tempfile.NamedTemporaryFile(prefix="tinkerbirds_preview_", suffix=".wav", delete=False)
            tmp_path = Path(tmp.name)
            tmp.close()
            sf.write(str(tmp_path), waveform, sample_rate, subtype="PCM_16")
        except Exception as exc:
            self._append_synth_log(f"Preview write error: {exc}")
            return None
        self._preview_temp_file = tmp_path
        self._preview_is_temp = True
        return tmp_path

    def _set_last_synth_result(
        self,
        waveform: np.ndarray,
        sample_rate: int,
        suggested_path: Path,
        metadata: Optional[pd.DataFrame],
    ) -> None:
        suggested_path = suggested_path.with_suffix(".wav")
        self._last_waveform = waveform
        self._last_waveform_sr = sample_rate
        self._last_synth_path = suggested_path
        self._last_synth_metadata = metadata
        preview_path = self._prepare_preview_audio(waveform, sample_rate)
        if preview_path:
            self._play_audio(preview_path)
        self._update_synth_preview_from_waveform(waveform, sample_rate)
        self._synth_play_button.setEnabled(preview_path is not None)
        self._synth_save_button.setEnabled(True)

    def _play_audio(self, path: Path) -> None:
        if not path.exists():
            self._append_synth_log(f"Audio file missing: {path}")
            return
        self._synth_player.stop()
        self._synth_player.setSource(QUrl.fromLocalFile(str(path)))
        self._synth_audio_output.setVolume(1.0)
        self._synth_player.play()

    def _play_last_synth(self) -> None:
        if self._preview_temp_file is None or not self._preview_temp_file.exists():
            self._append_synth_log("No synthesized song to play yet.")
            return
        self._play_audio(self._preview_temp_file)

    def _save_last_synth_as_wav(self) -> None:
        if self._last_waveform is None or self._last_waveform_sr is None:
            self._append_synth_log("No synthesized song to save yet.")
            self._show_error("Generate a song before saving.")
            return
        default_path = self._last_synth_path if self._last_synth_path is not None else Path("manual_song")
        suggested = str(default_path.with_suffix(".wav"))
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save synthesized song",
            suggested,
            "WAV files (*.wav)",
        )
        if not file_path:
            self._append_synth_log("Save as WAV cancelled.")
            return
        target_path = Path(file_path)
        if target_path.suffix.lower() != ".wav":
            target_path = target_path.with_suffix(".wav")
        old_preview = self._preview_temp_file if self._preview_is_temp else None
        try:
            sf.write(str(target_path), self._last_waveform, self._last_waveform_sr, subtype="PCM_16")
        except Exception as exc:
            self._append_synth_log(f"Failed to save WAV: {exc}")
            self._show_error("Failed to save WAV file.", details=str(exc))
            return
        if old_preview and old_preview.exists():
            try:
                old_preview.unlink()
            except Exception:
                pass
        self._preview_temp_file = target_path
        self._preview_is_temp = False
        metadata_df = self._last_synth_metadata
        if metadata_df is not None and not metadata_df.empty:
            try:
                meta_path = target_path.with_suffix(".csv")
                metadata_df.to_csv(meta_path, index=False)
                self._append_synth_log(f"Saved metadata to {meta_path}")
            except Exception as exc:
                self._append_synth_log(f"Failed to save metadata CSV: {exc}")
                self._show_error("Failed to save metadata CSV.", details=str(exc))
        self._last_synth_path = target_path
        self._synth_play_button.setEnabled(True)
        self._append_synth_log(f"Saved WAV to {target_path}")

    def _update_synth_preview_from_waveform(self, waveform: np.ndarray, sample_rate: int) -> None:
        try:
            if waveform.size == 0:
                raise ValueError("Empty waveform")
            snippet = waveform[: int(sample_rate * 8)]
            freq_field = self._synth_distribution_fields.get("frequency")
            if freq_field:
                base_freq = float(freq_field["base"].value())
            else:
                base_freq = 1200.0
            freq_min = max(50.0, base_freq - 1000.0)
            freq_max = min(sample_rate / 2 - 100.0, base_freq + 1000.0)
            preview_cfg = PitchTrackingConfig(
                window_size=1024,
                hop_length=256,
                freq_min=freq_min,
                freq_max=freq_max,
                amplitude_threshold_percent=5.0,
                max_range_hz=0.0,
            )
            preview_bytes = render_pitch_preview(snippet, sample_rate, preview_cfg)
            if preview_bytes:
                pixmap = QPixmap()
                pixmap.loadFromData(preview_bytes)
                self._synth_preview_label.setPixmap(
                    pixmap.scaled(500, 220, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
                )
                self._synth_preview_status.setText("Latest synthetic song preview")
            else:
                self._synth_preview_label.clear()
                self._synth_preview_status.setText("Preview unavailable for this song.")
        except Exception as exc:
            self._synth_preview_label.clear()
            self._synth_preview_status.setText("Preview unavailable.")
            self._append_synth_log(f"Preview error: {exc}")

    def _on_synth_run_clicked(self) -> None:
        if self._synth_mode_manual.isChecked():
            self._run_manual_synthesis()
        else:
            self._run_auto_synthesis()

    def _run_manual_synthesis(self) -> None:
        sequence_count = self._synth_sequence_count_spin.value()
        settings = ManualSynthesisSettings(
            sample_rate=self._synth_sample_rate_spin.value(),
            window_size=self._synth_window_spin.value(),
            fade_length=self._synth_fade_spin.value(),
            volume=float(self._synth_volume_spin.value()),
            target_dbfs=float(self._synth_target_db_spin.value()),
            sequence_count=sequence_count,
            sequence_gaps=self._collect_sequence_gaps(sequence_count),
            notes_spec=self._collect_distribution_spec("notes"),
            duration_spec=self._collect_distribution_spec("duration"),
            silence_spec=self._collect_distribution_spec("silence"),
            frequency_spec=self._collect_distribution_spec("frequency"),
        )

        waveform, metadata = synthesize_manual_song(settings)
        if waveform.size == 0:
            self._append_synth_log("No audio generated. Check parameter ranges.")
            return
        timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        default_path = self._default_export_path(f"manual_song_{timestamp}.wav")
        metadata_df = pd.DataFrame(metadata) if metadata else None
        if metadata_df is not None and not metadata_df.empty:
            self._append_synth_log(f"Generated {len(metadata_df)} notes; metadata ready for export.")
        self._set_last_synth_result(waveform, settings.sample_rate, default_path, metadata_df)
        self._append_synth_log("Generated synthetic song. Use 'Save as WAV…' to export.")

    def _run_auto_synthesis(self) -> None:
        if self._synth_auto_tabs is None:
            self._show_error("Auto synthesis controls are not available yet.")
            return
        try:
            if self._synth_auto_tabs.currentIndex() == 0:
                self._run_auto_resynthesis()
            else:
                self._run_auto_generate_from_samples()
        except Exception as exc:
            self._append_synth_log(f"Auto synth error: {exc}")
            self._show_error("Auto synthesis failed.", details=str(exc))

    def _run_auto_resynthesis(self) -> None:
        datasets = self._collect_valid_datasets(self._auto_raw_list)
        if not datasets:
            self._show_error("Add at least one raw recording folder before running auto synthesis.")
            return
        segments_df, alias = self._auto_run_detection_and_pitch(datasets)
        if segments_df.empty:
            self._append_synth_log("Auto synth: no whistles detected in the provided recordings.")
            self._show_error("No whistles detected in the provided recordings.")
            return

        sample_rate = self._synth_sample_rate_spin.value()
        fade_length = self._synth_fade_spin.value()
        volume = float(self._synth_volume_spin.value())
        target_dbfs = float(self._synth_target_db_spin.value())
        timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")

        generated_results: List[Tuple[np.ndarray, Optional[pd.DataFrame], Path]] = []

        grouped = segments_df.groupby(["population", "audio_path"])
        for (population_key, audio_path_str), group in grouped:
            group = group.sort_values("start_time_s")
            events: List[NoteEvent] = []
            for row in group.itertuples(index=False):
                freq = float(getattr(row, "pitch_mean_hz", np.nan))
                if np.isnan(freq) or freq <= 0:
                    continue
                duration = float(row.duration_ms) / 1000.0
                if duration <= 0:
                    continue
                start_time = float(row.start_time_s)
                events.append(NoteEvent(start_time=start_time, duration=duration, frequency=freq))
            if not events:
                continue
            waveform, metadata = synthesize_note_events(
                events,
                sample_rate=sample_rate,
                fade_length=fade_length,
                volume=volume,
                target_dbfs=target_dbfs,
            )
            if waveform.size == 0:
                continue
            population_label = alias.get(population_key, population_key)
            source_stem = Path(audio_path_str).stem
            slug = self._slugify(f"resynth_{population_label}_{source_stem}_{timestamp}")
            if metadata:
                for meta in metadata:
                    meta["population"] = population_label
                    meta["source_audio"] = str(audio_path_str)
            metadata_df = pd.DataFrame(metadata) if metadata else None
            default_path = self._default_export_path(f"{slug}.wav")
            generated_results.append((waveform, metadata_df, default_path))
            self._append_synth_log(f"Auto synth: prepared resynthesized song '{slug}' (not saved)")

        if not generated_results:
            self._append_synth_log("Auto synth: no usable segments after filtering.")
            self._show_error("No usable segments remained after filtering wide-range contours.")
            return

        first_waveform, first_metadata, first_path = generated_results[0]
        self._set_last_synth_result(first_waveform, sample_rate, first_path, first_metadata)
        self._append_synth_log(
            f"Auto synth: generated {len(generated_results)} resynthesized song(s). "
            "Previewing the first — use 'Save as WAV…' to export."
        )

    def _run_auto_generate_from_samples(self) -> None:
        primary_datasets = self._collect_valid_datasets(self._auto_primary_list)
        if not primary_datasets:
            self._show_error("Add at least one primary sample set before generating songs.")
            return
        secondary_datasets = self._collect_valid_datasets(self._auto_secondary_list)

        primary_segments, _ = self._auto_run_detection_and_pitch(primary_datasets)
        primary_stats = self._auto_compute_population_stats(primary_segments)
        if primary_stats is None:
            self._append_synth_log("Auto synth: primary samples yielded no usable segments.")
            self._show_error("No usable whistles detected in the primary sample set.")
            return

        secondary_stats: Optional[Dict[str, float]] = None
        if secondary_datasets:
            secondary_segments, _ = self._auto_run_detection_and_pitch(secondary_datasets)
            secondary_stats = self._auto_compute_population_stats(secondary_segments)
            if secondary_stats is None:
                self._append_synth_log("Auto synth: secondary samples yielded no usable segments.")
                secondary_stats = None

        alpha = 0.0
        if secondary_stats and self._auto_blend_slider is not None:
            alpha = max(0.0, min(1.0, self._auto_blend_slider.value() / 100.0))

        def blend(key: str) -> float:
            primary_value = primary_stats[key]
            if not secondary_stats:
                return primary_value
            return (1.0 - alpha) * primary_value + alpha * secondary_stats[key]

        notes_spec = DistributionSpec(
            base=max(1.0, blend("notes_mean")),
            std_dev=max(0.0, blend("notes_std")),
            is_int=True,
        )
        duration_spec = DistributionSpec(
            base=max(1e-3, blend("duration_mean")),
            std_dev=max(0.0, blend("duration_std")),
        )
        silence_spec = DistributionSpec(
            base=max(0.0, blend("silence_mean")),
            std_dev=max(0.0, blend("silence_std")),
        )
        frequency_spec = DistributionSpec(
            base=max(20.0, blend("freq_mean")),
            std_dev=max(0.0, blend("freq_std")),
        )

        # Sync manual controls with learned defaults for transparency
        self._set_distribution_defaults("notes", notes_spec.base, spread=notes_spec.std_dev or 0.0)
        self._set_distribution_defaults("duration", duration_spec.base, spread=duration_spec.std_dev or 0.0)
        self._set_distribution_defaults("silence", silence_spec.base, spread=silence_spec.std_dev or 0.0)
        self._set_distribution_defaults("frequency", frequency_spec.base, spread=frequency_spec.std_dev or 0.0)

        sequence_count = self._auto_sequence_count_spin.value() if self._auto_sequence_count_spin else 1
        gaps_value = self._auto_sequence_gap_spin.value() if self._auto_sequence_gap_spin else 0.0
        sequence_gaps = [gaps_value] * max(0, sequence_count - 1)
        song_total = self._auto_song_count_spin.value() if self._auto_song_count_spin else 1

        sample_rate = self._synth_sample_rate_spin.value()
        fade_length = self._synth_fade_spin.value()
        volume = float(self._synth_volume_spin.value())
        target_dbfs = float(self._synth_target_db_spin.value())
        window_size = self._synth_window_spin.value()
        timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        primary_label = primary_datasets[0][0] if primary_datasets else "primary"
        secondary_label = secondary_datasets[0][0] if secondary_datasets else ""

        first_waveform: Optional[np.ndarray] = None
        first_path: Optional[Path] = None
        first_metadata: Optional[pd.DataFrame] = None
        generated_count = 0

        for idx in range(song_total):
            settings = ManualSynthesisSettings(
                sample_rate=sample_rate,
                window_size=window_size,
                fade_length=fade_length,
                volume=volume,
                target_dbfs=target_dbfs,
                sequence_count=sequence_count,
                sequence_gaps=sequence_gaps,
                notes_spec=notes_spec,
                duration_spec=duration_spec,
                silence_spec=silence_spec,
                frequency_spec=frequency_spec,
                seed=int(dt.datetime.now().timestamp()) + idx,
            )
            waveform, metadata = synthesize_manual_song(settings)
            if waveform.size == 0:
                continue
            blend_pct = int(round(alpha * 100))
            slug = self._slugify(f"samples_{primary_label}_{secondary_label}_{blend_pct}pct_{timestamp}_{idx+1:02d}")
            if metadata:
                for meta in metadata:
                    meta["population"] = primary_label
                    meta["blend_alpha"] = alpha
                    meta["mode"] = "samples"
            metadata_df = pd.DataFrame(metadata) if metadata else None
            default_path = self._default_export_path(f"{slug}.wav")
            generated_count += 1
            self._append_synth_log(f"Auto synth: prepared generated song '{slug}' (not saved)")
            if first_waveform is None:
                first_waveform = waveform
                first_metadata = metadata_df
                first_path = default_path

        if first_waveform is None or first_path is None:
            self._append_synth_log("Auto synth: generation produced no audio (check parameters).")
            self._show_error("Auto synthesis did not produce any audio. Try adjusting the learned parameters.")
            return

        self._set_last_synth_result(first_waveform, sample_rate, first_path, first_metadata)
        self._append_synth_log(
            f"Auto synth: generated {generated_count} song(s) from sample statistics. "
            "Previewing the first — use 'Save as WAV…' to export."
        )

    def _create_placeholder_page(self, title: str, description: str) -> QWidget:
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(40, 40, 40, 40)
        layout.setSpacing(24)
        back = QPushButton("← Landing")
        back.setFixedWidth(140)
        back.clicked.connect(self._show_landing_page)
        layout.addWidget(back, 0, Qt.AlignmentFlag.AlignLeft)

        header = QLabel(title)
        header.setObjectName("SectionTitle")
        layout.addWidget(header)

        subtitle = QLabel(description)
        subtitle.setObjectName("SectionSubtitle")
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)
        layout.addStretch(1)
        return container

    def _create_synthesis_page(self) -> QWidget:
        wrapper = QWidget()
        wrapper_layout = QVBoxLayout(wrapper)
        wrapper_layout.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        wrapper_layout.addWidget(scroll)

        content = QWidget()
        scroll.setWidget(content)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(32, 28, 32, 28)
        layout.setSpacing(20)

        header_row = QHBoxLayout()
        back_button = QPushButton("← Landing")
        back_button.setFixedWidth(140)
        back_button.clicked.connect(self._show_landing_page)
        header_row.addWidget(back_button, 0, Qt.AlignmentFlag.AlignLeft)
        header_row.addStretch(1)
        layout.addLayout(header_row)

        title = QLabel("Song synthesis")
        title.setObjectName("SectionTitle")
        layout.addWidget(title)
        subtitle = QLabel(
            "Craft synthetic whistles manually or automatically, with fine control over rhythm and variability."
        )
        subtitle.setWordWrap(True)
        subtitle.setObjectName("SectionSubtitle")
        layout.addWidget(subtitle)

        layout.addWidget(self._build_synth_step1())
        self._synth_manual_group = self._build_synth_step2_manual()
        layout.addWidget(self._synth_manual_group)
        self._synth_auto_group = self._build_synth_step2_auto()
        layout.addWidget(self._synth_auto_group)
        layout.addWidget(self._build_synth_step3())
        layout.addStretch(1)

        if self._synth_auto_group is not None:
            self._synth_auto_group.setVisible(False)
        self._on_synth_mode_changed(True)
        return wrapper

    def _build_synth_step1(self) -> QWidget:
        group = QGroupBox("Step 1 — Synthesis mode & output")
        layout = QVBoxLayout(group)
        layout.setSpacing(12)

        self._synth_mode_manual = QRadioButton("Manual synthesis")
        self._synth_mode_auto = QRadioButton("Auto synthesis")
        self._synth_mode_manual.setChecked(True)

        self._synth_mode_manual.toggled.connect(self._on_synth_mode_changed)
        self._synth_mode_auto.toggled.connect(self._on_synth_mode_changed)

        layout.addWidget(self._synth_mode_manual)
        layout.addWidget(self._synth_mode_auto)

        self._synth_output_selector = PathSelector(
            "Output folder",
            Path("synthesized_songs").resolve(),
            file_mode=False,
            existing_only=False,
        )
        layout.addWidget(self._synth_output_selector)

        grid = QGridLayout()
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(10)

        self._synth_sample_rate_spin = QSpinBox()
        self._synth_sample_rate_spin.setRange(8000, 192000)
        self._synth_sample_rate_spin.setSingleStep(1000)
        self._synth_sample_rate_spin.setValue(44100)
        self._register_no_wheel(self._synth_sample_rate_spin)
        grid.addWidget(QLabel("Sample rate (Hz)"), 0, 0)
        grid.addWidget(self._synth_sample_rate_spin, 1, 0)

        self._synth_window_spin = QSpinBox()
        self._synth_window_spin.setRange(16, 4096)
        self._synth_window_spin.setSingleStep(16)
        self._synth_window_spin.setValue(180)
        self._register_no_wheel(self._synth_window_spin)
        grid.addWidget(QLabel("Window size"), 0, 1)
        grid.addWidget(self._synth_window_spin, 1, 1)

        self._synth_fade_spin = QSpinBox()
        self._synth_fade_spin.setRange(0, 5000)
        self._synth_fade_spin.setValue(500)
        self._register_no_wheel(self._synth_fade_spin)
        grid.addWidget(QLabel("Fade length (samples)"), 0, 2)
        grid.addWidget(self._synth_fade_spin, 1, 2)

        self._synth_volume_spin = QDoubleSpinBox()
        self._synth_volume_spin.setRange(0.0, 1.0)
        self._synth_volume_spin.setSingleStep(0.01)
        self._synth_volume_spin.setDecimals(2)
        self._synth_volume_spin.setValue(0.1)
        self._register_no_wheel(self._synth_volume_spin)
        grid.addWidget(QLabel("Volume"), 2, 0)
        grid.addWidget(self._synth_volume_spin, 3, 0)

        self._synth_target_db_spin = QDoubleSpinBox()
        self._synth_target_db_spin.setRange(-60.0, 0.0)
        self._synth_target_db_spin.setSingleStep(1.0)
        self._synth_target_db_spin.setDecimals(1)
        self._synth_target_db_spin.setValue(-20.0)
        self._register_no_wheel(self._synth_target_db_spin)
        grid.addWidget(QLabel("Target level (dBFS)"), 2, 1)
        grid.addWidget(self._synth_target_db_spin, 3, 1)

        layout.addLayout(grid)
        return group

    def _create_distribution_field(
        self,
        label: str,
        key: str,
        *,
        is_int: bool,
        base: float,
        minimum: float,
        maximum: float,
        step: float,
        decimals: int = 2,
        enable_variability: bool = True,
    ) -> QWidget:
        frame = QFrame()
        layout = QHBoxLayout(frame)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        label_widget = QLabel(label)
        layout.addWidget(label_widget)

        if is_int:
            base_spin = QSpinBox()
            base_spin.setRange(int(minimum), int(maximum))
            base_spin.setSingleStep(int(step))
            base_spin.setValue(int(base))
        else:
            base_spin = QDoubleSpinBox()
            base_spin.setDecimals(decimals)
            base_spin.setRange(minimum, maximum)
            base_spin.setSingleStep(step)
            base_spin.setValue(base)
        self._register_no_wheel(base_spin)
        layout.addWidget(base_spin)

        variability_cb = QCheckBox("Variability")
        variability_cb.setChecked(False)
        layout.addWidget(variability_cb)

        std_spin = QDoubleSpinBox()
        std_spin.setDecimals(max(decimals, 3) if not is_int else 3)
        std_spin.setRange(0.0, max(1.0, maximum - minimum if maximum > minimum else maximum))
        std_step = max(step * 0.5, 0.001)
        std_spin.setSingleStep(std_step)
        std_spin.setValue(0.0)
        std_spin.setEnabled(False)
        self._register_no_wheel(std_spin)
        layout.addWidget(QLabel("Std dev"))
        layout.addWidget(std_spin)

        def toggle_variability(checked: bool) -> None:
            std_spin.setEnabled(checked)

        variability_cb.toggled.connect(toggle_variability)

        self._synth_distribution_fields[key] = {
            "base": base_spin,
            "vary": variability_cb,
            "std": std_spin,
            "is_int": is_int,
        }
        if not enable_variability:
            variability_cb.setEnabled(False)
            std_spin.setEnabled(False)

        return frame

    def _blend_population_defaults(self, alpha: float) -> Dict[str, float]:
        allo = self._population_defaults.get("allopatric", {})
        hybrid = self._population_defaults.get("hybrid", {})

        def get(pop: Dict[str, float], key: str, default: float) -> float:
            return float(pop.get(key, default))

        def blend(key: str, default: float) -> float:
            a = get(allo, key, default)
            b = get(hybrid, key, default)
            return (1.0 - alpha) * a + alpha * b

        return {
            "notes": blend("notes", 10.0),
            "duration_s": blend("duration_s", 0.07),
            "silence_s": blend("silence_s", 0.08),
            "frequency_hz": blend("frequency_hz", 1200.0),
        }

    def _set_distribution_defaults(self, key: str, base: float, spread: float, *, min_floor: float = 0.0) -> None:
        field = self._synth_distribution_fields.get(key)
        if not field:
            return
        is_int = field["is_int"]
        base_spin = field["base"]
        base_spin.blockSignals(True)
        if is_int:
            base_value = max(1, int(round(base)))
            base_spin.setValue(base_value)
        else:
            base_value = max(min_floor, float(base))
            base_spin.setValue(base_value)
        base_spin.blockSignals(False)

        if not field["vary"].isChecked():
            std_spin = field["std"]
            std_spin.blockSignals(True)
            std_value = max(0.0, float(spread))
            std_spin.setValue(std_value)
            std_spin.blockSignals(False)

    def _update_blend_label(self, alpha: float) -> None:
        allo_pct = int(round((1.0 - alpha) * 100))
        hyb_pct = 100 - allo_pct
        self._synth_blend_label.setText(f"{allo_pct}% allopatric / {hyb_pct}% hybrid")

    def _update_synth_defaults(self, alpha: float) -> None:
        defaults = self._blend_population_defaults(alpha)
        self._update_blend_label(alpha)
        self._set_distribution_defaults("notes", defaults["notes"], spread=2, min_floor=1.0)
        self._set_distribution_defaults("duration", defaults["duration_s"], spread=0.005, min_floor=0.001)
        self._set_distribution_defaults("silence", defaults["silence_s"], spread=0.01, min_floor=0.0)
        self._set_distribution_defaults("frequency", defaults["frequency_hz"], spread=40.0, min_floor=50.0)

    def _on_synth_blend_changed(self, value: int) -> None:
        alpha = max(0.0, min(1.0, value / 100.0))
        self._update_synth_defaults(alpha)

    def _build_synth_step2_manual(self) -> QWidget:
        group = QGroupBox("Step 2 — Manual synthesis parameters")
        layout = QVBoxLayout(group)
        layout.setSpacing(14)

        blend_layout = QHBoxLayout()
        blend_layout.setSpacing(12)
        blend_layout.addWidget(QLabel("Population blend"))
        self._synth_blend_slider = QSlider(Qt.Orientation.Horizontal)
        self._synth_blend_slider.setRange(0, 100)
        self._synth_blend_slider.setValue(0)
        self._register_no_wheel(self._synth_blend_slider)
        self._synth_blend_slider.valueChanged.connect(self._on_synth_blend_changed)
        blend_layout.addWidget(self._synth_blend_slider, 1)
        self._synth_blend_label = QLabel()
        blend_layout.addWidget(self._synth_blend_label)
        layout.addLayout(blend_layout)

        notes_widget = self._create_distribution_field(
            "Notes per sequence",
            "notes",
            is_int=True,
            base=5,
            minimum=1,
            maximum=100,
            step=1,
        )
        layout.addWidget(notes_widget)

        duration_widget = self._create_distribution_field(
            "Note duration (s)",
            "duration",
            is_int=False,
            base=0.25,
            minimum=0.02,
            maximum=5.0,
            step=0.01,
            decimals=3,
        )
        layout.addWidget(duration_widget)

        silence_widget = self._create_distribution_field(
            "Silence between notes (s)",
            "silence",
            is_int=False,
            base=0.15,
            minimum=0.0,
            maximum=5.0,
            step=0.01,
            decimals=3,
        )
        layout.addWidget(silence_widget)

        freq_widget = self._create_distribution_field(
            "Dominant frequency (Hz)",
            "frequency",
            is_int=False,
            base=1200.0,
            minimum=200.0,
            maximum=8000.0,
            step=10.0,
        )
        layout.addWidget(freq_widget)

        sequence_row = QHBoxLayout()
        sequence_row.setSpacing(12)
        self._synth_sequence_count_spin = QSpinBox()
        self._synth_sequence_count_spin.setRange(1, 3)
        self._synth_sequence_count_spin.setValue(1)
        self._register_no_wheel(self._synth_sequence_count_spin)
        self._synth_sequence_count_spin.valueChanged.connect(self._on_sequence_count_changed)
        sequence_row.addWidget(QLabel("Number of sequences"))
        sequence_row.addWidget(self._synth_sequence_count_spin)
        sequence_row.addStretch(1)
        layout.addLayout(sequence_row)

        self._synth_sequence_gap_container = QGroupBox("Silence between sequences (s)")
        self._synth_sequence_gap_layout = QVBoxLayout(self._synth_sequence_gap_container)
        self._synth_sequence_gap_layout.setSpacing(8)
        layout.addWidget(self._synth_sequence_gap_container)
        self._on_sequence_count_changed(self._synth_sequence_count_spin.value())

        self._update_synth_defaults(self._synth_blend_slider.value() / 100.0)

        return group

    def _build_synth_step2_auto(self) -> QWidget:
        group = QGroupBox("Step 2 — Auto synthesis parameters")
        layout = QVBoxLayout(group)
        layout.setSpacing(14)

        default_detector = Path("config/flat_whistle_detector.json").resolve()
        self._auto_detector_selector = PathSelector("Detector JSON", default_detector, file_mode=True)
        layout.addWidget(self._auto_detector_selector)

        detector_buttons = QHBoxLayout()
        auto_options_button = QPushButton("Segmentation options…")
        auto_options_button.clicked.connect(self._open_auto_detection_options)
        auto_options_button.setCursor(Qt.CursorShape.PointingHandCursor)
        detector_buttons.addWidget(auto_options_button)
        detector_buttons.addStretch(1)
        layout.addLayout(detector_buttons)

        pitch_grid = QGridLayout()
        pitch_grid.setHorizontalSpacing(16)
        pitch_grid.setVerticalSpacing(10)

        self._auto_pitch_window_spin = QSpinBox()
        self._auto_pitch_window_spin.setRange(128, 8192)
        self._auto_pitch_window_spin.setSingleStep(64)
        self._auto_pitch_window_spin.setValue(int(self._auto_pitch_config.window_size))
        self._register_no_wheel(self._auto_pitch_window_spin)

        self._auto_pitch_hop_spin = QSpinBox()
        self._auto_pitch_hop_spin.setRange(10, 2000)
        self._auto_pitch_hop_spin.setSingleStep(10)
        self._auto_pitch_hop_spin.setValue(int(self._auto_pitch_config.hop_length))
        self._register_no_wheel(self._auto_pitch_hop_spin)

        self._auto_pitch_min_spin = QSpinBox()
        self._auto_pitch_min_spin.setRange(0, 20000)
        self._auto_pitch_min_spin.setSingleStep(50)
        self._auto_pitch_min_spin.setValue(int(self._auto_pitch_config.freq_min))
        self._register_no_wheel(self._auto_pitch_min_spin)

        self._auto_pitch_max_spin = QSpinBox()
        self._auto_pitch_max_spin.setRange(0, 24000)
        self._auto_pitch_max_spin.setSingleStep(50)
        self._auto_pitch_max_spin.setValue(int(self._auto_pitch_config.freq_max))
        self._register_no_wheel(self._auto_pitch_max_spin)

        self._auto_pitch_threshold_spin = QSpinBox()
        self._auto_pitch_threshold_spin.setRange(0, 100)
        self._auto_pitch_threshold_spin.setSingleStep(5)
        self._auto_pitch_threshold_spin.setValue(int(self._auto_pitch_config.amplitude_threshold_percent))
        self._register_no_wheel(self._auto_pitch_threshold_spin)

        self._auto_pitch_range_spin = QSpinBox()
        self._auto_pitch_range_spin.setRange(0, 5000)
        self._auto_pitch_range_spin.setSingleStep(50)
        self._auto_pitch_range_spin.setValue(int(self._auto_pitch_config.max_range_hz))
        self._register_no_wheel(self._auto_pitch_range_spin)

        pitch_grid.addWidget(QLabel("Pitch window (samples)"), 0, 0)
        pitch_grid.addWidget(self._auto_pitch_window_spin, 1, 0)
        pitch_grid.addWidget(QLabel("Pitch hop (samples)"), 0, 1)
        pitch_grid.addWidget(self._auto_pitch_hop_spin, 1, 1)
        pitch_grid.addWidget(QLabel("Pitch min (Hz)"), 0, 2)
        pitch_grid.addWidget(self._auto_pitch_min_spin, 1, 2)
        pitch_grid.addWidget(QLabel("Pitch max (Hz)"), 2, 0)
        pitch_grid.addWidget(self._auto_pitch_max_spin, 3, 0)
        pitch_grid.addWidget(QLabel("Amplitude threshold (%)"), 2, 1)
        pitch_grid.addWidget(self._auto_pitch_threshold_spin, 3, 1)
        pitch_grid.addWidget(QLabel("Max contour range (Hz)"), 2, 2)
        pitch_grid.addWidget(self._auto_pitch_range_spin, 3, 2)
        layout.addLayout(pitch_grid)

        for spin in (
            self._auto_pitch_window_spin,
            self._auto_pitch_hop_spin,
            self._auto_pitch_min_spin,
            self._auto_pitch_max_spin,
            self._auto_pitch_threshold_spin,
            self._auto_pitch_range_spin,
        ):
            spin.valueChanged.connect(self._update_auto_pitch_config)

        self._synth_auto_tabs = QTabWidget()
        self._synth_auto_tabs.setTabPosition(QTabWidget.TabPosition.North)
        self._synth_auto_tabs.setDocumentMode(True)
        self._synth_auto_tabs.addTab(self._build_auto_resynthesis_tab(), "Re-synthesize recordings")
        self._synth_auto_tabs.addTab(self._build_auto_samples_tab(), "Generate from samples")
        layout.addWidget(self._synth_auto_tabs)

        self._update_auto_pitch_config()
        return group

    def _build_auto_resynthesis_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(10)

        hint = QLabel(
            "Select raw recordings. We'll detect whistles, track pitch, drop segments with >200 Hz range, then rebuild flat-note versions with matching timing."
        )
        hint.setWordWrap(True)
        layout.addWidget(hint)

        self._auto_raw_list = QListWidget()
        self._auto_raw_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._auto_raw_list.itemSelectionChanged.connect(self._on_auto_raw_selection_changed)
        self._auto_raw_list.itemDoubleClicked.connect(self._on_auto_raw_rename)
        layout.addWidget(self._auto_raw_list, 1)

        button_row = QHBoxLayout()
        add_button = QPushButton("Add folder")
        add_button.clicked.connect(self._on_auto_raw_add)
        add_button.setCursor(Qt.CursorShape.PointingHandCursor)
        button_row.addWidget(add_button)

        self._auto_raw_remove_button = QPushButton("Remove selected")
        self._auto_raw_remove_button.clicked.connect(self._on_auto_raw_remove)
        self._auto_raw_remove_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self._auto_raw_remove_button.setEnabled(False)
        button_row.addWidget(self._auto_raw_remove_button)
        button_row.addStretch(1)
        layout.addLayout(button_row)
        layout.addStretch(1)
        return tab

    def _build_auto_samples_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(10)

        intro = QLabel(
            "Provide sample recordings to learn timing and pitch statistics. Optionally add a second population to blend between during synthesis."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        primary_group = QGroupBox("Primary sample set")
        primary_layout = QVBoxLayout(primary_group)
        primary_layout.setSpacing(10)
        primary_hint = QLabel("Add folders of raw recordings representing the target population.")
        primary_hint.setWordWrap(True)
        primary_layout.addWidget(primary_hint)
        self._auto_primary_list = QListWidget()
        self._auto_primary_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._auto_primary_list.itemSelectionChanged.connect(self._on_auto_primary_selection_changed)
        self._auto_primary_list.itemDoubleClicked.connect(self._on_auto_primary_rename)
        primary_layout.addWidget(self._auto_primary_list, 1)
        primary_buttons = QHBoxLayout()
        primary_add = QPushButton("Add folder")
        primary_add.clicked.connect(self._on_auto_primary_add)
        primary_add.setCursor(Qt.CursorShape.PointingHandCursor)
        primary_buttons.addWidget(primary_add)
        self._auto_primary_remove_button = QPushButton("Remove selected")
        self._auto_primary_remove_button.clicked.connect(self._on_auto_primary_remove)
        self._auto_primary_remove_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self._auto_primary_remove_button.setEnabled(False)
        primary_buttons.addWidget(self._auto_primary_remove_button)
        primary_buttons.addStretch(1)
        primary_layout.addLayout(primary_buttons)
        layout.addWidget(primary_group)

        secondary_group = QGroupBox("Secondary sample set (optional)")
        secondary_layout = QVBoxLayout(secondary_group)
        secondary_layout.setSpacing(10)
        secondary_hint = QLabel("Add folders for a second population to enable blending between learned templates.")
        secondary_hint.setWordWrap(True)
        secondary_layout.addWidget(secondary_hint)
        self._auto_secondary_list = QListWidget()
        self._auto_secondary_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._auto_secondary_list.itemSelectionChanged.connect(self._on_auto_secondary_selection_changed)
        self._auto_secondary_list.itemDoubleClicked.connect(self._on_auto_secondary_rename)
        secondary_layout.addWidget(self._auto_secondary_list, 1)
        secondary_buttons = QHBoxLayout()
        secondary_add = QPushButton("Add folder")
        secondary_add.clicked.connect(self._on_auto_secondary_add)
        secondary_add.setCursor(Qt.CursorShape.PointingHandCursor)
        secondary_buttons.addWidget(secondary_add)
        self._auto_secondary_remove_button = QPushButton("Remove selected")
        self._auto_secondary_remove_button.clicked.connect(self._on_auto_secondary_remove)
        self._auto_secondary_remove_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self._auto_secondary_remove_button.setEnabled(False)
        secondary_buttons.addWidget(self._auto_secondary_remove_button)
        secondary_buttons.addStretch(1)
        secondary_layout.addLayout(secondary_buttons)
        layout.addWidget(secondary_group)

        blend_row = QHBoxLayout()
        blend_row.setSpacing(12)
        blend_row.addWidget(QLabel("Blend populations"))
        self._auto_blend_slider = QSlider(Qt.Orientation.Horizontal)
        self._auto_blend_slider.setRange(0, 100)
        self._auto_blend_slider.setValue(0)
        self._auto_blend_slider.setEnabled(False)
        self._auto_blend_slider.valueChanged.connect(self._on_auto_blend_changed)
        self._register_no_wheel(self._auto_blend_slider)
        blend_row.addWidget(self._auto_blend_slider, 1)
        self._auto_blend_label = QLabel("100% primary / 0% secondary")
        blend_row.addWidget(self._auto_blend_label)
        layout.addLayout(blend_row)

        control_row = QHBoxLayout()
        control_row.setSpacing(12)
        self._auto_song_count_spin = QSpinBox()
        self._auto_song_count_spin.setRange(1, 20)
        self._auto_song_count_spin.setValue(1)
        self._register_no_wheel(self._auto_song_count_spin)
        control_row.addWidget(QLabel("Songs to generate"))
        control_row.addWidget(self._auto_song_count_spin)

        self._auto_sequence_count_spin = QSpinBox()
        self._auto_sequence_count_spin.setRange(1, 5)
        self._auto_sequence_count_spin.setValue(1)
        self._register_no_wheel(self._auto_sequence_count_spin)
        control_row.addWidget(QLabel("Sequences per song"))
        control_row.addWidget(self._auto_sequence_count_spin)

        self._auto_sequence_gap_spin = QDoubleSpinBox()
        self._auto_sequence_gap_spin.setRange(0.0, 10.0)
        self._auto_sequence_gap_spin.setDecimals(3)
        self._auto_sequence_gap_spin.setSingleStep(0.05)
        self._auto_sequence_gap_spin.setValue(0.5)
        self._register_no_wheel(self._auto_sequence_gap_spin)
        control_row.addWidget(QLabel("Gap between sequences (s)"))
        control_row.addWidget(self._auto_sequence_gap_spin)
        control_row.addStretch(1)
        layout.addLayout(control_row)

        layout.addStretch(1)
        self._update_auto_blend_state()
        return tab

    def _build_synth_step3(self) -> QWidget:
        group = QGroupBox("Step 3 — Generate song")
        layout = QVBoxLayout(group)
        layout.setSpacing(12)

        self._synth_run_button = QPushButton("Generate manual song")
        self._synth_run_button.clicked.connect(self._on_synth_run_clicked)
        self._synth_run_button.setCursor(Qt.CursorShape.PointingHandCursor)
        layout.addWidget(self._synth_run_button, 0, Qt.AlignmentFlag.AlignLeft)

        controls_row = QHBoxLayout()
        controls_row.setSpacing(12)
        self._synth_play_button = QPushButton("Play latest")
        self._synth_play_button.setEnabled(False)
        self._synth_play_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self._synth_play_button.clicked.connect(self._play_last_synth)
        controls_row.addWidget(self._synth_play_button)
        self._synth_save_button = QPushButton("Save as WAV…")
        self._synth_save_button.setEnabled(False)
        self._synth_save_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self._synth_save_button.clicked.connect(self._save_last_synth_as_wav)
        controls_row.addWidget(self._synth_save_button)
        controls_row.addStretch(1)
        layout.addLayout(controls_row)

        self._synth_preview_status = QLabel("No song synthesized yet.")
        self._synth_preview_status.setStyleSheet("color: #a7abc2;")
        layout.addWidget(self._synth_preview_status)

        self._synth_preview_label = QLabel()
        self._synth_preview_label.setFixedHeight(200)
        self._synth_preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._synth_preview_label.setStyleSheet(
            "border: 1px solid rgba(255,255,255,0.08); border-radius: 12px; background-color: #10131d;"
        )
        layout.addWidget(self._synth_preview_label)

        self._synth_log = QListWidget()
        self._synth_log.setMaximumHeight(200)
        layout.addWidget(self._synth_log)
        return group

    def _open_auto_detection_options(self) -> None:
        if self._auto_detector_selector is None:
            self._show_error("Configure a detector JSON before adjusting auto-synthesis options.")
            return
        try:
            config_path = self._auto_detector_selector.path()
        except ValueError:
            self._show_error("Select a detector configuration for auto synthesis.")
            return
        try:
            config = DetectorConfig.from_json(config_path)
        except Exception as exc:
            self._show_error("Failed to load detector configuration", details=str(exc))
            return
        self._options_dialog.sync_with_config(config)
        self._options_dialog.exec()

    def _update_auto_pitch_config(self) -> None:
        if not all(
            [
                self._auto_pitch_window_spin,
                self._auto_pitch_hop_spin,
                self._auto_pitch_min_spin,
                self._auto_pitch_max_spin,
                self._auto_pitch_threshold_spin,
                self._auto_pitch_range_spin,
            ]
        ):
            return
        self._auto_pitch_config = PitchTrackingConfig(
            window_size=int(self._auto_pitch_window_spin.value()),
            hop_length=int(self._auto_pitch_hop_spin.value()),
            freq_min=float(self._auto_pitch_min_spin.value()),
            freq_max=float(self._auto_pitch_max_spin.value()),
            amplitude_threshold_percent=float(self._auto_pitch_threshold_spin.value()),
            max_range_hz=float(self._auto_pitch_range_spin.value()),
        )

    def _collect_valid_datasets(self, list_widget: Optional[QListWidget]) -> List[Tuple[str, Path]]:
        if list_widget is None:
            return []
        datasets: List[Tuple[str, Path]] = []
        for label, path in self._collect_list_items(list_widget):
            if path and path.exists() and path.is_dir():
                datasets.append((label, path))
        return datasets

    def _auto_dataset_mapping(
        self, datasets: List[Tuple[str, Path]]
    ) -> Tuple[Dict[str, Path], Dict[str, str]]:
        mapping: Dict[str, Path] = {}
        alias: Dict[str, str] = {}
        for label, directory in datasets:
            key = label or directory.name
            base = key
            counter = 2
            while key in mapping:
                key = f"{base}_{counter}"
                counter += 1
            mapping[key] = directory
            alias[key] = label
        return mapping, alias

    def _prepare_auto_detection(self) -> Tuple[DetectorConfig, Dict[str, object]]:
        if self._auto_detector_selector is None:
            raise ValueError("Select a detector configuration for auto synthesis.")
        config_path = self._auto_detector_selector.path()
        config = DetectorConfig.from_json(config_path)
        config, extras = self._options_dialog.apply_to_config(config)
        return config, extras

    def _auto_run_detection_and_pitch(
        self, datasets: List[Tuple[str, Path]]
    ) -> Tuple[pd.DataFrame, Dict[str, str]]:
        if not datasets:
            return pd.DataFrame(), {}
        config, extras = self._prepare_auto_detection()
        mapping, alias = self._auto_dataset_mapping(datasets)
        df = run_detection(
            mapping,
            config,
            output_csv=None,
            progress_callback=None,
            use_multiprocessing=bool(extras.get("use_multiprocessing")),
            max_workers=extras.get("max_workers"),
            export_segments_dir=extras.get("export_segments_dir"),
        )
        if df.empty:
            return pd.DataFrame(), alias
        _, segments_with_pitch = batch_pitch_for_detected_segments(df, self._auto_pitch_config)
        return segments_with_pitch, alias

    def _auto_compute_population_stats(
        self, df: pd.DataFrame, *, max_gap_s: float = 1.0
    ) -> Optional[Dict[str, float]]:
        if df.empty:
            return None

        durations = (df["duration_ms"].astype(float) / 1000.0).to_numpy()
        duration_mean = float(np.mean(durations)) if durations.size else 0.0
        duration_std = float(np.std(durations)) if durations.size else 0.0

        freq_series = df.get("pitch_mean_hz")
        if freq_series is None or freq_series.isna().all():
            freq_series = df.get("dominant_freq_hz")
        if freq_series is not None:
            freq_values = freq_series.dropna().astype(float).to_numpy()
        else:
            freq_values = np.array([], dtype=float)
        freq_mean = float(np.mean(freq_values)) if freq_values.size else 1200.0
        freq_std = float(np.std(freq_values)) if freq_values.size else 0.0

        silence_values: List[float] = []
        sequence_counts: List[int] = []
        for _, group in df.groupby("audio_path"):
            group = group.sort_values("start_time_s")
            last_end = None
            current_count = 0
            for row in group.itertuples(index=False):
                start = float(row.start_time_s)
                end = float(row.end_time_s)
                if last_end is None or start - last_end > max_gap_s:
                    if current_count:
                        sequence_counts.append(current_count)
                    current_count = 1
                else:
                    gap = start - last_end
                    if 0.0 <= gap <= max_gap_s:
                        silence_values.append(gap)
                    current_count += 1
                last_end = end
            if current_count:
                sequence_counts.append(current_count)

        if silence_values:
            silence_array = np.array(silence_values, dtype=float)
            silence_mean = float(np.mean(silence_array))
            silence_std = float(np.std(silence_array))
        else:
            silence_mean = 0.0
            silence_std = 0.0

        if sequence_counts:
            counts_array = np.array(sequence_counts, dtype=float)
            notes_mean = float(np.mean(counts_array))
            notes_std = float(np.std(counts_array))
        else:
            per_audio = df.groupby("audio_path").size().astype(float)
            notes_mean = float(per_audio.mean()) if not per_audio.empty else 1.0
            notes_std = float(per_audio.std()) if not per_audio.empty else 0.0

        return {
            "duration_mean": max(1e-3, duration_mean),
            "duration_std": max(0.0, duration_std),
            "silence_mean": max(0.0, silence_mean),
            "silence_std": max(0.0, silence_std),
            "freq_mean": max(20.0, freq_mean),
            "freq_std": max(0.0, freq_std),
            "notes_mean": max(1.0, notes_mean),
            "notes_std": max(0.0, notes_std),
        }

    def _slugify(self, text: str) -> str:
        text = text.strip().replace(" ", "_")
        allowed = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in text)
        cleaned = allowed.strip("_")
        return cleaned or "song"

    def _compute_dominant_frequency(
        self, samples: np.ndarray, sample_rate: int, band: Tuple[float, float] = (1000.0, 1500.0)
    ) -> float:
        if samples.size == 0:
            return float("nan")
        window = np.hanning(samples.size)
        spectrum = np.fft.rfft(samples * window)
        freqs = np.fft.rfftfreq(samples.size, 1.0 / sample_rate)
        mask = (freqs >= band[0]) & (freqs <= band[1])
        if not np.any(mask):
            return float("nan")
        magnitudes = np.abs(spectrum[mask])
        if magnitudes.size == 0:
            return float("nan")
        return float(freqs[mask][np.argmax(magnitudes)])

    def _extract_sequences_for_metrics(
        self, df: pd.DataFrame, *, max_gap_s: float = 1.0
    ) -> Tuple[List[Dict[str, object]], List[Tuple[str, float]]]:
        sequences: List[Dict[str, object]] = []
        silences: List[Tuple[str, float]] = []

        grouped = df.groupby(["population", "audio_path"]) if "population" in df.columns else [("dataset", df)]
        for (population, audio_path), group in grouped:
            group = group.sort_values("start_time_s")
            current_start: Optional[float] = None
            current_end: Optional[float] = None
            current_count = 0

            for row in group.itertuples(index=False):
                start = float(row.start_time_s)
                end = float(row.end_time_s)
                if current_start is None or current_end is None or start - current_end > max_gap_s:
                    if current_start is not None and current_end is not None and current_count:
                        duration = max(current_end - current_start, 1e-6)
                        sequences.append(
                            {
                                "population": population,
                                "audio_path": Path(getattr(row, "audio_path", "")),
                                "duration": duration,
                                "segment_count": current_count,
                            }
                        )
                    current_start = start
                    current_end = end
                    current_count = 1
                else:
                    gap = start - current_end
                    if 0.0 <= gap <= max_gap_s:
                        silences.append((population, gap))
                    current_count += 1
                    current_end = max(current_end, end)

            if current_start is not None and current_end is not None and current_count:
                duration = max(current_end - current_start, 1e-6)
                sequences.append(
                    {
                        "population": population,
                        "audio_path": Path(group.iloc[0]["audio_path"]) if "audio_path" in group.columns else Path(),
                        "duration": duration,
                        "segment_count": current_count,
                    }
                )

        return sequences, silences

    def _compute_detection_metrics(
        self, df: pd.DataFrame, *, max_gap_s: float = 1.0
    ) -> Optional[Dict[str, object]]:
        if df.empty:
            return None

        categories = getattr(self, "_metrics_categories", [])
        if categories:
            df = df.copy()
            norm_categories = [(cat["label"], cat["pattern"].lower()) for cat in categories if cat.get("pattern")]
            assigned: List[str] = []
            for row in df.itertuples(index=False):
                parts = [
                    str(getattr(row, "population", "")).lower(),
                    str(getattr(row, "audio_path", "")).lower(),
                    str(getattr(row, "audio_relative_path", "")).lower(),
                ]
                text_blob = " ".join(part for part in parts if part and part != "nan")
                chosen: Optional[str] = None
                for label, pattern in norm_categories:
                    if pattern and pattern in text_blob:
                        chosen = label
                        break
                if chosen is None:
                    original = getattr(row, "population", None)
                    if original is None or (isinstance(original, float) and np.isnan(original)):
                        chosen = "dataset"
                    else:
                        chosen = str(original)
                assigned.append(chosen)
            df["population"] = assigned
        elif "population" not in df.columns:
            df = df.copy()
            df["population"] = "dataset"

        sequences, silences = self._extract_sequences_for_metrics(df, max_gap_s=max_gap_s)
        silences_by_pop: Dict[str, List[float]] = {}
        for population, gap in silences:
            silences_by_pop.setdefault(population, []).append(gap)

        audio_cache: Dict[Path, Tuple[np.ndarray, int]] = {}
        dominant_freqs: Dict[str, List[float]] = {}

        for row in df.itertuples(index=False):
            population = getattr(row, "population", "dataset")
            audio_value = getattr(row, "audio_path", "")
            if not audio_value:
                continue
            audio_path = Path(audio_value)
            if not audio_path.exists():
                continue
            if audio_path not in audio_cache:
                try:
                    samples, sr = load_audio_mono(audio_path)
                except Exception:
                    continue
                audio_cache[audio_path] = (samples, sr)
            else:
                samples, sr = audio_cache[audio_path]
            start_sample = int(getattr(row, "start_sample", 0))
            end_sample = int(getattr(row, "end_sample", start_sample))
            segment = samples[start_sample:end_sample]
            freq = self._compute_dominant_frequency(segment, sr)
            if not np.isnan(freq):
                dominant_freqs.setdefault(population, []).append(freq)

        summary: Dict[str, Dict[str, float]] = {}
        durations_by_pop: Dict[str, np.ndarray] = {}
        silence_arrays: Dict[str, np.ndarray] = {}
        seq_rate_arrays: Dict[str, np.ndarray] = {}
        categories_order = [cat["label"] for cat in self._metrics_categories]
        categories_active = bool(categories_order)

        for population, pop_df in df.groupby("population"):
            durations = (pop_df["duration_ms"].astype(float) / 1000.0).to_numpy()
            durations_by_pop[population] = durations
            duration_mean = float(np.mean(durations)) if durations.size else float("nan")

            silence_array = np.array(silences_by_pop.get(population, []), dtype=float)
            silence_arrays[population] = silence_array
            silence_mean = float(np.mean(silence_array)) if silence_array.size else float("nan")

            seq_subset = [seq for seq in sequences if seq["population"] == population]
            if seq_subset:
                seq_counts = np.array([seq["segment_count"] for seq in seq_subset], dtype=float)
                seq_durations = np.array([seq["duration"] for seq in seq_subset], dtype=float)
                valid = seq_durations > 0
                seq_rates = np.divide(seq_counts[valid], seq_durations[valid], out=np.zeros_like(seq_counts[valid]), where=valid)
                seq_rate_arrays[population] = seq_rates
                notes_per_seq_mean = float(np.mean(seq_counts))
                seg_rate_mean = float(np.mean(seq_rates)) if seq_rates.size else float("nan")
            else:
                seq_rate_arrays[population] = np.array([], dtype=float)
                notes_per_seq_mean = float("nan")
                seg_rate_mean = float("nan")

            freqs = np.array(dominant_freqs.get(population, []), dtype=float)
            freq_mean = float(np.mean(freqs)) if freqs.size else float("nan")

            summary[population] = {
                "duration_mean": duration_mean,
                "silence_mean": silence_mean,
                "segments_per_second": seg_rate_mean,
                "notes_per_sequence": notes_per_seq_mean,
                "dominant_freq": freq_mean,
            }

        if categories_active:
            ordered = []
            seen = set()
            for label in categories_order:
                if label in summary and label not in seen:
                    ordered.append(label)
                    seen.add(label)
            for pop in summary:
                if pop not in seen:
                    ordered.append(pop)
                    seen.add(pop)
        else:
            ordered = list(summary.keys())

        summary = {pop: summary[pop] for pop in ordered if pop in summary}
        durations_by_pop = {pop: durations_by_pop.get(pop, np.array([], dtype=float)) for pop in ordered}
        silence_arrays = {pop: silence_arrays.get(pop, np.array([], dtype=float)) for pop in ordered}
        seq_rate_arrays = {pop: seq_rate_arrays.get(pop, np.array([], dtype=float)) for pop in ordered}
        frequencies = {pop: np.array(dominant_freqs.get(pop, []), dtype=float) for pop in ordered}

        return {
            "summary": summary,
            "durations": durations_by_pop,
            "silences": silence_arrays,
            "seq_rates": seq_rate_arrays,
            "frequencies": frequencies,
            "order": ordered,
        }

    def _render_metrics_plot(self, metrics: Dict[str, object]) -> Optional[QPixmap]:
        durations = metrics.get("durations", {})
        silences = metrics.get("silences", {})
        seq_rates = metrics.get("seq_rates", {})
        frequencies = metrics.get("frequencies", {})
        order = metrics.get("order")
        if not durations:
            return None

        pops = list(order) if order else list(durations.keys())
        colors = plt.cm.magma(np.linspace(0.25, 0.9, len(pops)))

        fig, axes = plt.subplots(2, 2, figsize=(12, 8), facecolor="#0f111a")
        axes = axes.flatten()
        for ax in axes:
            ax.set_facecolor("#151826")

        # Segment durations
        ax = axes[0]
        for color, pop in zip(colors, pops):
            raw = durations.get(pop)
            data = np.array(raw if raw is not None else [], dtype=float) * 1000.0
            if data.size:
                ax.hist(
                    data,
                    bins=30,
                    alpha=0.55,
                    edgecolor="white",
                    linewidth=0.6,
                    color=color,
                    label=self._format_population_label(pop),
                )
        ax.set_title("Segment duration (ms)", color="#f5f6ff")
        ax.set_ylabel("Count", color="#d2d4ea")
        ax.tick_params(colors="#c0c3dd")
        ax.legend(facecolor="#1b1f2d", edgecolor="none", fontsize=9)

        # Silence between notes
        ax = axes[1]
        for color, pop in zip(colors, pops):
            raw = silences.get(pop)
            data = np.array(raw if raw is not None else [], dtype=float) * 1000.0
            if data.size:
                ax.hist(
                    data,
                    bins=30,
                    alpha=0.55,
                    edgecolor="white",
                    linewidth=0.6,
                    color=color,
                    label=self._format_population_label(pop),
                )
        ax.set_title("Inter-note silence (ms)", color="#f5f6ff")
        ax.set_ylabel("Count", color="#d2d4ea")
        ax.tick_params(colors="#c0c3dd")

        # Segments per second
        ax = axes[2]
        for color, pop in zip(colors, pops):
            raw = seq_rates.get(pop)
            data = np.array(raw if raw is not None else [], dtype=float)
            if data.size:
                ax.hist(
                    data,
                    bins=30,
                    alpha=0.55,
                    edgecolor="white",
                    linewidth=0.6,
                    color=color,
                    label=self._format_population_label(pop),
                )
        ax.set_title("Segments per second", color="#f5f6ff")
        ax.set_xlabel("Segments / s", color="#d2d4ea")
        ax.set_ylabel("Count", color="#d2d4ea")
        ax.tick_params(colors="#c0c3dd")

        # Dominant frequency
        ax = axes[3]
        for color, pop in zip(colors, pops):
            raw = frequencies.get(pop)
            data = np.array(raw if raw is not None else [], dtype=float)
            if data.size:
                ax.hist(
                    data,
                    bins=30,
                    alpha=0.55,
                    edgecolor="white",
                    linewidth=0.6,
                    color=color,
                    label=self._format_population_label(pop),
                )
        ax.set_title("Dominant frequency (Hz)", color="#f5f6ff")
        ax.set_xlabel("Frequency (Hz)", color="#d2d4ea")
        ax.set_ylabel("Count", color="#d2d4ea")
        ax.tick_params(colors="#c0c3dd")

        fig.tight_layout(pad=2.2)

        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=150, facecolor=fig.get_facecolor())
        plt.close(fig)
        buffer.seek(0)

        pixmap = QPixmap()
        pixmap.loadFromData(buffer.getvalue())
        return pixmap

    def _format_population_label(self, key: str) -> str:
        if not key or key == "dataset":
            return "Dataset"
        return key.replace("_", " ").title()

    def _reset_metrics_view(self, message: str) -> None:
        if self._metrics_text_label is not None:
            self._metrics_text_label.setText(message)
        if self._metrics_plot_label is not None:
            self._metrics_plot_label.clear()

    def _update_detection_metrics(self, csv_path: Path) -> None:
        if self._metrics_group is None or self._metrics_text_label is None or self._metrics_plot_label is None:
            return
        if not csv_path.exists():
            self._reset_metrics_view("Metrics unavailable — detection CSV missing.")
            return
        try:
            df = pd.read_csv(csv_path)
        except Exception as exc:
            self._reset_metrics_view(f"Failed to load metrics: {exc}")
            return
        self._metrics_df = df
        metrics = self._compute_detection_metrics(df)
        if not metrics:
            self._reset_metrics_view("No segments detected — metrics unavailable.")
            return

        summary = metrics["summary"]
        lines: List[str] = []
        for pop, stats in summary.items():
            label = self._format_population_label(pop)
            duration_ms = stats["duration_mean"] * 1000 if np.isfinite(stats["duration_mean"]) else float("nan")
            silence_mean = stats["silence_mean"]
            silence_ms = silence_mean * 1000 if np.isfinite(silence_mean) else float("nan")
            seg_rate = stats["segments_per_second"] if np.isfinite(stats["segments_per_second"]) else float("nan")
            notes_per_seq = stats["notes_per_sequence"] if np.isfinite(stats["notes_per_sequence"]) else float("nan")
            dom_freq = stats["dominant_freq"] if np.isfinite(stats["dominant_freq"]) else float("nan")
            lines.append(
                f"{label}: duration {duration_ms:.1f} ms | silence {silence_ms:.1f} ms | "
                f"{seg_rate:.2f} seg/s | notes/seq {notes_per_seq:.1f} | dom freq {dom_freq:.1f} Hz"
            )
        self._metrics_text_label.setText("\n".join(lines))

        pixmap = self._render_metrics_plot(metrics)
        if pixmap is not None:
            self._metrics_plot_label.setPixmap(
                pixmap.scaled(900, 420, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            )
        else:
            self._metrics_plot_label.clear()

    def _on_metrics_add_category(self) -> None:
        if self._metrics_category_input is None:
            return
        text = self._metrics_category_input.text().strip()
        if not text:
            return
        label = text
        pattern = text.lower()
        if any(cat["pattern"] == pattern for cat in self._metrics_categories):
            self._metrics_category_input.clear()
            return
        entry = {"label": label, "pattern": pattern}
        self._metrics_categories.append(entry)
        if self._metrics_category_list is not None:
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, entry)
            item.setToolTip(f"Matches audio paths containing “{text}”")
            self._metrics_category_list.addItem(item)
        self._metrics_category_input.clear()
        self._refresh_metrics_if_possible()

    def _on_metrics_remove_category(self) -> None:
        if self._metrics_category_list is None:
            return
        selected = self._metrics_category_list.selectedItems()
        if not selected:
            return
        patterns_to_remove = set()
        for item in selected:
            data = item.data(Qt.ItemDataRole.UserRole) or {}
            pattern = str(data.get("pattern", "")).lower()
            patterns_to_remove.add(pattern)
            row = self._metrics_category_list.row(item)
            self._metrics_category_list.takeItem(row)
        if patterns_to_remove:
            self._metrics_categories = [
                cat for cat in self._metrics_categories if cat["pattern"] not in patterns_to_remove
            ]
        self._on_metrics_category_selection_changed()
        self._refresh_metrics_if_possible()

    def _on_metrics_category_selection_changed(self) -> None:
        if self._metrics_category_remove_button is None or self._metrics_category_list is None:
            return
        self._metrics_category_remove_button.setEnabled(bool(self._metrics_category_list.selectedItems()))

    def _refresh_metrics_if_possible(self) -> None:
        if self._latest_output and Path(self._latest_output).exists():
            self._update_detection_metrics(self._latest_output)
        else:
            self._reset_metrics_view("Metrics will appear after the next detection run.")

    def _on_auto_raw_selection_changed(self) -> None:
        if self._auto_raw_remove_button is not None and self._auto_raw_list is not None:
            self._auto_raw_remove_button.setEnabled(bool(self._auto_raw_list.selectedItems()))

    def _on_auto_raw_add(self) -> None:
        dialog = QFileDialog(self, "Select raw audio folders")
        dialog.setFileMode(QFileDialog.FileMode.Directory)
        dialog.setOption(QFileDialog.Option.ShowDirsOnly, True)
        dialog.setOption(QFileDialog.Option.DontUseNativeDialog, True)
        if dialog.exec():
            for selected in dialog.selectedFiles():
                path = Path(selected)
                if not path.exists() or not path.is_dir():
                    self._append_synth_log(f"Auto synth: skipped invalid folder {selected}")
                    continue
                label = path.name or str(path)
                item = QListWidgetItem(label)
                item.setData(Qt.ItemDataRole.UserRole, {"label": label, "path": str(path)})
                item.setToolTip(str(path))
                if self._auto_raw_list is not None:
                    self._auto_raw_list.addItem(item)
                self._append_synth_log(f"Auto synth: added raw dataset {label}")

    def _on_auto_raw_remove(self) -> None:
        if self._auto_raw_list is None:
            return
        for item in self._auto_raw_list.selectedItems():
            row = self._auto_raw_list.row(item)
            removed = item.text()
            self._auto_raw_list.takeItem(row)
            self._append_synth_log(f"Auto synth: removed raw dataset {removed}")
        self._on_auto_raw_selection_changed()

    def _on_auto_raw_rename(self, item: QListWidgetItem) -> None:
        data = item.data(Qt.ItemDataRole.UserRole) or {}
        current = data.get("label", item.text())
        new_label, ok = QInputDialog.getText(self, "Rename raw dataset", "Display name", text=current)
        if ok and new_label.strip():
            data["label"] = new_label.strip()
            item.setText(new_label.strip())
            item.setData(Qt.ItemDataRole.UserRole, data)

    def _on_auto_primary_selection_changed(self) -> None:
        if self._auto_primary_remove_button is not None and self._auto_primary_list is not None:
            self._auto_primary_remove_button.setEnabled(bool(self._auto_primary_list.selectedItems()))

    def _on_auto_primary_add(self) -> None:
        dialog = QFileDialog(self, "Select primary sample folders")
        dialog.setFileMode(QFileDialog.FileMode.Directory)
        dialog.setOption(QFileDialog.Option.ShowDirsOnly, True)
        dialog.setOption(QFileDialog.Option.DontUseNativeDialog, True)
        if dialog.exec():
            for selected in dialog.selectedFiles():
                path = Path(selected)
                if not path.exists() or not path.is_dir():
                    self._append_synth_log(f"Auto synth: skipped invalid primary folder {selected}")
                    continue
                label = path.name or str(path)
                item = QListWidgetItem(label)
                item.setData(Qt.ItemDataRole.UserRole, {"label": label, "path": str(path)})
                item.setToolTip(str(path))
                if self._auto_primary_list is not None:
                    self._auto_primary_list.addItem(item)
                self._append_synth_log(f"Auto synth: added primary sample set {label}")
        self._update_auto_blend_state()

    def _on_auto_primary_remove(self) -> None:
        if self._auto_primary_list is None:
            return
        for item in self._auto_primary_list.selectedItems():
            row = self._auto_primary_list.row(item)
            removed = item.text()
            self._auto_primary_list.takeItem(row)
            self._append_synth_log(f"Auto synth: removed primary sample set {removed}")
        self._on_auto_primary_selection_changed()
        self._update_auto_blend_state()

    def _on_auto_primary_rename(self, item: QListWidgetItem) -> None:
        data = item.data(Qt.ItemDataRole.UserRole) or {}
        current = data.get("label", item.text())
        new_label, ok = QInputDialog.getText(self, "Rename primary set", "Display name", text=current)
        if ok and new_label.strip():
            data["label"] = new_label.strip()
            item.setText(new_label.strip())
            item.setData(Qt.ItemDataRole.UserRole, data)
            self._update_auto_blend_state()

    def _on_auto_secondary_selection_changed(self) -> None:
        if self._auto_secondary_remove_button is not None and self._auto_secondary_list is not None:
            self._auto_secondary_remove_button.setEnabled(bool(self._auto_secondary_list.selectedItems()))

    def _on_auto_secondary_add(self) -> None:
        dialog = QFileDialog(self, "Select secondary sample folders")
        dialog.setFileMode(QFileDialog.FileMode.Directory)
        dialog.setOption(QFileDialog.Option.ShowDirsOnly, True)
        dialog.setOption(QFileDialog.Option.DontUseNativeDialog, True)
        if dialog.exec():
            for selected in dialog.selectedFiles():
                path = Path(selected)
                if not path.exists() or not path.is_dir():
                    self._append_synth_log(f"Auto synth: skipped invalid secondary folder {selected}")
                    continue
                label = path.name or str(path)
                item = QListWidgetItem(label)
                item.setData(Qt.ItemDataRole.UserRole, {"label": label, "path": str(path)})
                item.setToolTip(str(path))
                if self._auto_secondary_list is not None:
                    self._auto_secondary_list.addItem(item)
                self._append_synth_log(f"Auto synth: added secondary sample set {label}")
        self._update_auto_blend_state()

    def _on_auto_secondary_remove(self) -> None:
        if self._auto_secondary_list is None:
            return
        for item in self._auto_secondary_list.selectedItems():
            row = self._auto_secondary_list.row(item)
            removed = item.text()
            self._auto_secondary_list.takeItem(row)
            self._append_synth_log(f"Auto synth: removed secondary sample set {removed}")
        self._on_auto_secondary_selection_changed()
        self._update_auto_blend_state()

    def _on_auto_secondary_rename(self, item: QListWidgetItem) -> None:
        data = item.data(Qt.ItemDataRole.UserRole) or {}
        current = data.get("label", item.text())
        new_label, ok = QInputDialog.getText(self, "Rename secondary set", "Display name", text=current)
        if ok and new_label.strip():
            data["label"] = new_label.strip()
            item.setText(new_label.strip())
            item.setData(Qt.ItemDataRole.UserRole, data)
            self._update_auto_blend_state()

    def _update_auto_blend_state(self) -> None:
        has_secondary = bool(self._collect_valid_datasets(self._auto_secondary_list))
        if self._auto_blend_slider is not None:
            block = self._auto_blend_slider.blockSignals(True)
            if not has_secondary:
                self._auto_blend_slider.setValue(0)
            self._auto_blend_slider.setEnabled(has_secondary)
            self._auto_blend_slider.blockSignals(block)
        self._update_auto_blend_label()

    def _update_auto_blend_label(self) -> None:
        if self._auto_blend_label is None:
            return
        if not self._collect_valid_datasets(self._auto_secondary_list):
            self._auto_blend_label.setText("100% primary / 0% secondary")
            return
        if self._auto_blend_slider is None:
            return
        secondary_pct = int(self._auto_blend_slider.value())
        primary_pct = 100 - secondary_pct
        self._auto_blend_label.setText(f"{primary_pct}% primary / {secondary_pct}% secondary")

    def _on_auto_blend_changed(self, value: int) -> None:
        _ = value
        self._update_auto_blend_label()

    def _build_paths_group(self, default_config: Path | None) -> QWidget:
        group = QGroupBox("Detector configuration")
        layout = QVBoxLayout(group)
        layout.setSpacing(14)

        default_config_path = (
            default_config if default_config is not None else Path("config/flat_whistle_detector.json").resolve()
        )
        self._config_selector = PathSelector("Detector JSON", default_config_path, file_mode=True)
        layout.addWidget(self._config_selector)

        reload_row = QHBoxLayout()
        reload_row.addStretch(1)
        refresh_button = QPushButton("Reload parameters")
        refresh_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_BrowserReload))
        refresh_button.clicked.connect(self._reload_options_from_config)
        reload_row.addWidget(refresh_button)
        layout.addLayout(reload_row)
        return group

    def _build_datasets_group(self) -> QWidget:
        group = QGroupBox("Datasets")
        layout = QVBoxLayout(group)
        layout.setSpacing(12)

        instructions = QLabel(
            "Add one or more folder roots. We recursively scan for supported audio files. Double-click a row to rename it."
        )
        instructions.setWordWrap(True)
        layout.addWidget(instructions)

        self._dataset_list = QListWidget()
        self._dataset_list.setAlternatingRowColors(True)
        self._dataset_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._dataset_list.itemSelectionChanged.connect(self._on_dataset_selection_changed)
        self._dataset_list.itemDoubleClicked.connect(self._on_rename_dataset)
        layout.addWidget(self._dataset_list, 1)

        button_row = QHBoxLayout()
        button_row.setSpacing(12)
        add_button = QPushButton("Add folder")
        add_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_DialogOpenButton))
        add_button.clicked.connect(self._on_add_dataset)
        add_button.setCursor(Qt.CursorShape.PointingHandCursor)
        button_row.addWidget(add_button)

        self._remove_dataset_button = QPushButton("Remove selected")
        self._remove_dataset_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self._remove_dataset_button.clicked.connect(self._on_remove_datasets)
        self._remove_dataset_button.setEnabled(False)
        button_row.addWidget(self._remove_dataset_button)
        button_row.addStretch(1)
        layout.addLayout(button_row)

        return group

    def _build_actions_group(self) -> QWidget:
        group = QGroupBox("Execution")
        layout = QVBoxLayout(group)
        layout.setSpacing(12)

        button_row = QHBoxLayout()
        button_row.setSpacing(12)

        self._run_button = QPushButton("Run detector")
        self._run_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_MediaPlay))
        self._run_button.clicked.connect(self._on_run_clicked)
        self._run_button.setCursor(Qt.CursorShape.PointingHandCursor)
        button_row.addWidget(self._run_button)

        options_button = QPushButton("Options…")
        options_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_FileDialogDetailedView))
        options_button.clicked.connect(self._open_options_dialog)
        options_button.setCursor(Qt.CursorShape.PointingHandCursor)
        button_row.addWidget(options_button)

        self._open_output_button = QPushButton("Open latest CSV")
        self._open_output_button.setEnabled(False)
        self._open_output_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self._open_output_button.clicked.connect(self._open_output)
        button_row.addWidget(self._open_output_button)

        button_row.addStretch(1)
        layout.addLayout(button_row)

        self._output_selector = PathSelector(
            "Output CSV",
            Path("reports/gui_detected_segments.csv").resolve().with_name(
                f"detected_segments_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            ),
            file_mode=True,
            existing_only=False,
        )
        layout.addWidget(self._output_selector)

        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setTextVisible(False)
        layout.addWidget(self._progress_bar)
        return group

    def _build_log_group(self) -> QWidget:
        group = QGroupBox("Activity log & highlights")
        layout = QVBoxLayout(group)
        layout.setSpacing(14)

        self._log = QListWidget()
        self._log.setMaximumHeight(200)
        layout.addWidget(self._log)

        preview_title = QLabel("Recent detection snapshots")
        preview_title.setStyleSheet("font-weight: 600; color: #d8daeb;")
        layout.addWidget(preview_title)

        self._preview_scroll = QScrollArea()
        self._preview_scroll.setWidgetResizable(True)
        self._preview_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._preview_container = QWidget()
        self._preview_layout = QHBoxLayout(self._preview_container)
        self._preview_layout.setSpacing(16)
        self._preview_layout.setContentsMargins(0, 0, 0, 0)
        self._preview_scroll.setWidget(self._preview_container)
        layout.addWidget(self._preview_scroll)
        self._set_preview_placeholder()
        return group

    def _build_metrics_group(self) -> QWidget:
        self._metrics_group = QGroupBox("Step 4 — Segment metrics snapshot")
        layout = QVBoxLayout(self._metrics_group)
        layout.setSpacing(14)

        description = QLabel(
            "After each detection run we summarise timing and pitch characteristics used for later synthesis presets."
        )
        description.setWordWrap(True)
        description.setStyleSheet("color: #c3c8db;")
        layout.addWidget(description)

        categories_caption = QLabel("Category keywords (optional)")
        categories_caption.setStyleSheet("font-weight: 600; color: #d8daeb;")
        layout.addWidget(categories_caption)

        category_row = QHBoxLayout()
        category_row.setSpacing(10)
        self._metrics_category_input = QLineEdit()
        self._metrics_category_input.setPlaceholderText("Type a keyword (e.g., hybrid) and press Enter")
        self._metrics_category_input.returnPressed.connect(self._on_metrics_add_category)
        category_row.addWidget(self._metrics_category_input, 1)
        add_button = QPushButton("Add")
        add_button.clicked.connect(self._on_metrics_add_category)
        add_button.setCursor(Qt.CursorShape.PointingHandCursor)
        category_row.addWidget(add_button)
        layout.addLayout(category_row)

        self._metrics_category_list = QListWidget()
        self._metrics_category_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._metrics_category_list.itemSelectionChanged.connect(self._on_metrics_category_selection_changed)
        layout.addWidget(self._metrics_category_list)

        remove_row = QHBoxLayout()
        remove_row.addStretch(1)
        self._metrics_category_remove_button = QPushButton("Remove selected")
        self._metrics_category_remove_button.setEnabled(False)
        self._metrics_category_remove_button.clicked.connect(self._on_metrics_remove_category)
        self._metrics_category_remove_button.setCursor(Qt.CursorShape.PointingHandCursor)
        remove_row.addWidget(self._metrics_category_remove_button)
        layout.addLayout(remove_row)

        self._metrics_text_label = QLabel("Run the detector to compute metrics.")
        self._metrics_text_label.setWordWrap(True)
        self._metrics_text_label.setStyleSheet("font-family: 'Source Code Pro', monospace; color: #e3e5ff;")
        layout.addWidget(self._metrics_text_label)

        self._metrics_plot_label = QLabel()
        self._metrics_plot_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._metrics_plot_label.setMinimumHeight(240)
        self._metrics_plot_label.setStyleSheet(
            "border: 1px solid rgba(255,255,255,0.08); border-radius: 16px; background-color: #10131d;"
        )
        layout.addWidget(self._metrics_plot_label)

        return self._metrics_group

    def _set_preview_placeholder(self) -> None:
        self._clear_preview()
        placeholder = QLabel("Run the detector to view spectrogram thumbnails of recent detections.")
        placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        placeholder.setStyleSheet("color: #a7abc2;")
        self._preview_layout.addWidget(placeholder)

    def _clear_preview(self) -> None:
        while self._preview_layout.count():
            item = self._preview_layout.takeAt(0)
            widget = item.widget()
            if widget:
                widget.deleteLater()

    def _append_log(self, message: str) -> None:
        timestamp = dt.datetime.now().strftime("%H:%M:%S")
        self._log.addItem(f"[{timestamp}] {message}")
        self._log.scrollToBottom()

    def _collect_datasets(self) -> List[Tuple[str, Optional[Path]]]:
        datasets: List[Tuple[str, Optional[Path]]] = []
        for row in range(self._dataset_list.count()):
            item = self._dataset_list.item(row)
            data = item.data(Qt.ItemDataRole.UserRole) or {}
            label = data.get("label", item.text())
            path_text = data.get("path", "")
            try:
                path = Path(path_text).expanduser().resolve() if path_text else None
            except Exception:
                path = None
            datasets.append((label, path))
        return datasets

    def _on_dataset_selection_changed(self) -> None:
        self._remove_dataset_button.setEnabled(bool(self._dataset_list.selectedItems()))

    def _on_add_dataset(self) -> None:
        dialog = QFileDialog(self, "Select audio folders")
        dialog.setFileMode(QFileDialog.FileMode.Directory)
        dialog.setOption(QFileDialog.Option.ShowDirsOnly, True)
        dialog.setOption(QFileDialog.Option.DontUseNativeDialog, True)
        if dialog.exec():
            for selected in dialog.selectedFiles():
                self._add_dataset_entry(Path(selected))

    def _add_dataset_entry(self, path: Path) -> None:
        path = path.resolve()
        if not path.exists() or not path.is_dir():
            self._append_log(f"Skipped invalid folder: {path}")
            return
        label = path.name or str(path)
        existing = {self._dataset_list.item(i).text() for i in range(self._dataset_list.count())}
        base = label
        counter = 2
        while label in existing:
            label = f"{base} ({counter})"
            counter += 1
        item = QListWidgetItem(label)
        item.setToolTip(str(path))
        item.setData(Qt.ItemDataRole.UserRole, {"label": label, "path": str(path)})
        self._dataset_list.addItem(item)
        self._append_log(f"Added dataset: {label}")

    def _on_remove_datasets(self) -> None:
        for item in self._dataset_list.selectedItems():
            row = self._dataset_list.row(item)
            removed = item.text()
            self._dataset_list.takeItem(row)
            self._append_log(f"Removed dataset: {removed}")

    def _on_rename_dataset(self, item: QListWidgetItem) -> None:
        data = item.data(Qt.ItemDataRole.UserRole) or {}
        current = data.get("label", item.text())
        new_label, ok = QInputDialog.getText(self, "Rename dataset", "Display name", text=current)
        if ok and new_label.strip():
            new_label = new_label.strip()
            data["label"] = new_label
            item.setText(new_label)
            item.setData(Qt.ItemDataRole.UserRole, data)
            self._append_log(f"Renamed dataset to {new_label}")

    def _reload_options_from_config(self) -> None:
        try:
            config_path = self._config_selector.path()
        except ValueError:
            self._show_error("Select a detector configuration file first.")
            return
        try:
            config = DetectorConfig.from_json(config_path)
        except Exception as exc:
            self._show_error("Failed to load configuration", details=str(exc))
            return
        self._options_dialog.reset_state()
        self._options_dialog.sync_with_config(config)
        self._append_log("Reloaded detector parameters from JSON")

    def _open_options_dialog(self) -> None:
        try:
            config_path = self._config_selector.path()
        except ValueError:
            self._show_error("Select a detector configuration file first.")
            return
        try:
            config = DetectorConfig.from_json(config_path)
        except Exception as exc:
            self._show_error("Failed to load configuration", details=str(exc))
            return
        self._options_dialog.sync_with_config(config)
        self._options_dialog.exec()

    def _validate(self) -> bool:
        try:
            config_path = self._config_selector.path()
        except ValueError:
            self._show_error("Select a detector configuration file before running the detector.")
            return False
        if not config_path.exists() or not config_path.is_file():
            self._show_error("Detector configuration file not found.")
            return False

        datasets = self._collect_datasets()
        if not datasets:
            self._show_error("Add at least one dataset folder before running the detector.")
            return False
        missing = [str(path) if path is not None else "<unspecified>" for _, path in datasets if path is None or not path.exists() or not path.is_dir()]
        if missing:
            self._show_error("These dataset folders are invalid:\n" + "\n".join(missing))
            return False
        try:
            _ = self._output_selector.path()
        except ValueError:
            self._show_error("Set an output CSV path before running the detector.")
            return False
        return True

    def _on_run_clicked(self) -> None:
        if self._worker is not None:
            QMessageBox.warning(self, "Detection running", "Please wait for the current job to finish.")
            return
        if not self._validate():
            return

        config_path = self._config_selector.path()
        config = DetectorConfig.from_json(config_path)
        datasets = [(label, path) for label, path in self._collect_datasets() if path is not None]

        config, extras = self._options_dialog.apply_to_config(config)

        output_csv = self._output_selector.path()
        output_csv.parent.mkdir(parents=True, exist_ok=True)

        if extras.get("export_segments_dir"):
            export_dir = Path(extras["export_segments_dir"]).expanduser().resolve()
            export_dir.mkdir(parents=True, exist_ok=True)
        else:
            export_dir = None

        self._run_button.setEnabled(False)
        self._progress_bar.setValue(0)
        self._progress_totals.clear()
        self._progress_counts.clear()
        self._latest_output = output_csv
        self._append_log("Starting detection…")
        self._append_log(
            "Datasets: " + ", ".join(f"{label} ({path})" for label, path in datasets)
        )
        self._append_log(
            f"Options → multiprocessing: {'on' if extras.get('use_multiprocessing') else 'off'}, "
            f"max_workers: {extras.get('max_workers') or 'auto'}, export_segments: {'yes' if export_dir else 'no'}"
        )
        self._clear_preview()
        self._set_preview_placeholder()
        self._reset_metrics_view("Detection running… metrics will appear here.")

        self._thread = QThread(self)
        self._worker = SegmentDetectionWorker(
            datasets=datasets,
            config=config,
            output_path=output_csv,
            use_multiprocessing=bool(extras.get("use_multiprocessing")),
            max_workers=extras.get("max_workers"),
            export_segments_dir=export_dir,
        )
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._on_worker_progress)
        self._worker.spectrograms_ready.connect(self._on_worker_spectrograms)
        self._worker.finished.connect(self._on_worker_finished)
        self._worker.error.connect(self._on_worker_error)
        self._worker.finished.connect(self._thread.quit)
        self._worker.finished.connect(self._worker.deleteLater)
        self._thread.finished.connect(self._thread.deleteLater)
        self._thread.start()

    @pyqtSlot(str, str, int, int, int)
    def _on_worker_progress(self, label: str, audio: str, index: int, total: int, detected: int) -> None:
        self._progress_totals[label] = total
        self._progress_counts[label] = index
        total_files = sum(self._progress_totals.values()) or 1
        completed = sum(min(count, self._progress_totals.get(key, 0)) for key, count in self._progress_counts.items())
        self._progress_bar.setValue(int((completed / total_files) * 100))
        self._append_log(f"{label}: {audio} ({index}/{total}) → {detected} segments")

    @pyqtSlot(dict, Path)
    def _on_worker_finished(self, counts: Dict[str, int], csv_path: Path) -> None:
        self._append_log(f"Detection complete. Segments per dataset: {counts}. CSV saved to {csv_path}")
        self._progress_bar.setValue(100)
        self._run_button.setEnabled(True)
        self._open_output_button.setEnabled(csv_path.exists())
        self._update_detection_metrics(csv_path)
        self._worker = None
        self._thread = None

    @pyqtSlot(list)
    def _on_worker_spectrograms(self, snapshots: List[Dict[str, bytes]]) -> None:
        self._clear_preview()
        if not snapshots:
            self._set_preview_placeholder()
            return
        for snap in snapshots:
            frame = QFrame()
            frame.setStyleSheet(
                "border-radius: 14px; background-color: rgba(255,255,255,0.04); "
                "border: 1px solid rgba(255,255,255,0.06);"
            )
            frame_layout = QVBoxLayout(frame)
            frame_layout.setContentsMargins(12, 12, 12, 12)
            label = QLabel()
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            pixmap = QPixmap()
            pixmap.loadFromData(snap["image"])
            label.setPixmap(
                pixmap.scaled(260, 170, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            )
            frame_layout.addWidget(label)
            caption = QLabel(snap["title"])
            caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
            caption.setWordWrap(True)
            caption.setStyleSheet("color: #cfd1e5; font-size: 11px;")
            frame_layout.addWidget(caption)
            self._preview_layout.addWidget(frame)

        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self._preview_layout.addWidget(spacer)

    @pyqtSlot(str)
    def _on_worker_error(self, trace: str) -> None:
        self._append_log("ERROR: " + trace.splitlines()[-1])
        self._show_error("Detection failed", details=trace)
        self._run_button.setEnabled(True)
        self._reset_metrics_view("Detection failed — metrics unavailable.")
        self._worker = None
        self._thread = None

    def _open_output(self) -> None:
        target = self._latest_output or Path(self._output_selector.text())
        if target and target.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(target)))
        else:
            self._show_error("Output CSV not found yet.")

    def _show_landing_page(self) -> None:
        self._stack.setCurrentWidget(self._landing_page)

    def _show_segmentation_page(self) -> None:
        self._stack.setCurrentWidget(self._segmentation_page)

    def _show_pitch_page(self) -> None:
        self._stack.setCurrentWidget(self._pitch_page)

    def _show_synthesis_page(self) -> None:
        self._stack.setCurrentWidget(self._synthesis_page)

    def _load_config_into_dialog(self, default_config: Optional[Path]) -> None:
        try:
            config_path = default_config or self._config_selector.path()
            config = DetectorConfig.from_json(config_path)
            self._options_dialog.reset_state()
            self._options_dialog.sync_with_config(config)
        except Exception:
            pass

    def _show_error(self, message: str, *, details: Optional[str] = None) -> None:
        dialog = QMessageBox(self)
        dialog.setIcon(QMessageBox.Icon.Critical)
        dialog.setWindowTitle("Error")
        dialog.setText(message)
        if details:
            dialog.setDetailedText(details)
        dialog.exec()

    def closeEvent(self, event) -> None:  # type: ignore[override]
        if self._thread and self._thread.isRunning():
            QMessageBox.information(self, "Detection running", "A detection job is still running in the background.")
        if self._pitch_thread and self._pitch_thread.isRunning():
            QMessageBox.information(self, "Pitch tracking running", "Pitch tracking is still running in the background.")
        self._cleanup_preview_file()
        super().closeEvent(event)
