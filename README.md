# Tinkerbirds Acoustic Toolkit

## Project Context
- PyQt application in progress to analyse tinkerbird populations (allopatric vs. hybrids).
- Core workflow: load audio, auto-extract flat whistles, resynthesise whistles, and blend populations.
- Detection anchored in the 1–1.5 kHz band (confirmed via `segment_analysis.png`).
- Python environment managed with `uv`; local virtual environment already bootstrapped at `.venv/`.

## Work Log
- 2025-02-14: Added reusable whistle detector (`tinkerbirds/whistle_detection.py`), calibrated amplitude threshold against `allopatric/export/segment_export.csv` via `evaluate_thresholds.py`, saved detector config (`config/flat_whistle_detector.json`), and generated batch detections for all allopatric + hybrid audio (`reports/detected_segments.csv`).
- 2025-02-14 (later): Expanded threshold search range (0.15–0.40), improved best F1 to ≈0.903 at threshold ≈0.188, refreshed detector default and regenerated all detections.
- 2025-02-14 (later): Installed `librosa`, created `visualize_segments.py` to produce diagnostics (envelope, spectrogram, TP/FP/FN snippets) and rendered `figures/whistle_segmentation_diagnostics.png`.
- 2025-02-14 (later): Recalibrated threshold using only the annotated window (≤3m45s) to avoid bias, updated default (≈0.184), regenerated detections, and enhanced the diagnostics figure with multiple TP/FP/FN examples.
- 2025-02-14 (later): Visual diagnostics now list every false positive, built `compare_populations.py` to contrast durations, sequence rhythm, dominant frequency, and exemplar sequences across populations, producing `figures/population_comparison.png` (+ JSON metrics).
- 2025-02-14 (later): Added PyQt backbone (`run_gui.py`, `tinkerbirds/gui/*`) with detection pipeline integration (`tinkerbirds/detection_pipeline.py`); GUI can trigger batch detection and monitor progress.
- 2025-02-14 (later): Upgraded detector UX—multi-folder dataset manager, session overrides for detector parameters, multiprocessing control, and live spectrogram previews of four detections.
- 2025-02-14 (later): Introduced a streamlined landing page and full pitch-tracking flow (input choice, parameter preview, batch export with segment CSV augmentation).
- 2025-02-15: Recomputed inter-note silence statistics from true in-sequence gaps (<=1 s between notes) and propagated them into the manual synthesis defaults so hybrid/allopatric templates now linger ~450 ms between notes.
- 2025-02-15 (later): Manual synthesis variability now uses Gaussian spread controls (std dev) instead of min/max bounds, plus a Save as WAV option for exporting custom songs from the GUI.
- 2025-02-15 (later): Enabled auto-synthesis for (a) resynthesising raw recordings via segmentation+pitch filtering and (b) generating new songs from sample datasets with optional population blending.
- 2025-02-15 (later): Segmentation flow now auto-computes duration, silence, dominant-frequency, and rhythm metrics with refreshed plots immediately after each detection run.

## PyQt Quickstart

- Activate the environment: `source .venv/bin/activate`
- Launch the studio: `python run_gui.py`
- Point the detector to `config/flat_whistle_detector.json`, add one or more audio folders (recursive search), open the **Options…** dialog to adjust session-only parameters, multiprocessing, or segment-export settings, choose an output CSV, then press **Run detector** to monitor progress and view live spectrogram snippets of four detections.
