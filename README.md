# Tinkerbirds Studio

Tinkerbirds Studio is a desktop application for detecting, analysing, and resynthesising tinkerbird whistle songs. The app wraps the research-grade detection pipeline in a PyQt interface so you can explore raw field recordings, inspect pitch contours, and design synthetic songs without writing code.

## Requirements
- macOS or Linux with Python 3.11+
- `ffmpeg` installed on the system path for audio decoding
- A virtual environment manager such as `uv` (recommended) or `pip`
- Field recordings organised in folders by population (e.g. `allopatric/`, `hybrids/`)

## Installation
- Create and activate a virtual environment.
  ```bash
  uv venv
  source .venv/bin/activate
  ```
- Install the project in editable mode with all GUI dependencies.
  ```bash
  uv pip install -e .
  ```
- (Optional) Test your scientific stack.
  ```bash
  python -m soundfile --version
  python -c "import PyQt6, librosa, numpy"
  ```

## Launching The Studio
- Activate the environment and start the GUI.
  ```bash
  source .venv/bin/activate
  python run_gui.py
  ```
- On first run the window loads the dark theme landing page with quick links to each workflow: **Automatic segmentation**, **Pitch tracking**, and **Song synthesis**.

## Dataset Layout
- Place recordings in population-specific folders; nested subfolders are allowed.
- Supported audio formats: `.wav`, `.flac`, `.aiff`, `.aif`, `.mp3`.
- Detector configuration lives in `config/flat_whistle_detector.json`; duplicate and tweak it for new calibration sessions.

## Automatic Segmentation Workflow
- Open the **Automatic segmentation** page and point *Detector JSON* to the configuration file.
- Add one or more dataset folders; rename the labels to match populations if needed.
- Use **Options…** to override threshold, duration, or multiprocessing settings for the current session.
- Choose an output CSV, then click **Run detector** to stream progress, inspect preview spectrograms, and review per-population counts.
- When the run completes, use **Open output CSV** to inspect the exported annotations or explore the metrics panel for summary plots.

## Pitch Tracking Workflow
- Switch to the **Pitch tracking** page and pick either **Existing segments** or **Raw recordings** mode.
- For segments mode, add folders containing pre-cut whistle clips and set the output path for pitch contours.
- For raw mode, supply raw audio folders, select a detector JSON, and set destinations for contours and the optional segments-with-pitch CSV.
- Adjust the pitch window, hop, and frequency limits, then press **Run pitch tracking**; the progress bar mirrors dataset throughput.
- Use the preview carousel to confirm contour quality, and save the CSV outputs alongside your segmentation data.

## Song Synthesis Workflow
- Choose **Manual synthesis** to handcraft songs: set the note, duration, silence, and frequency distributions, then click **Generate manual song**. Use **Play latest** for preview and **Save as WAV…** to export the waveform with its metadata CSV.
- Choose **Auto synthesis** for data-driven songs:
  - **Re-synthesize recordings** detects whistles, filters them by pitch stability, and rebuilds flat-note versions with matching timing.
  - **Generate from samples** learns statistics from primary (and optional secondary) populations, blends them via the slider, and generates new sequences.
- Adjust the pitch tracking parameters, blend percentage, song count, and inter-sequence gaps before running each mode.
- After generation review the log, preview the first result, and export the WAV via **Save as WAV…** for archiving or playback in DAWs.

## Troubleshooting
- If the detector complains about missing folders, verify that each dataset path exists and contains audio files.
- Empty pitch previews usually mean contours exceed the allowed frequency range—widen the min/max controls and rerun.
- `ImportError` for PyQt6 or librosa indicates dependency installation gaps; reinstall with `uv pip install -e .`.
- For crash logs, inspect `~/.config/Tinkerbirds Studio/logs` (macOS) before filing an issue.

## Contributing
- Fork the GitHub repository and open pull requests against `main`.
- Run `python -m py_compile` on touched modules and manually exercise the GUI flow relevant to your change.
- Describe calibration datasets, detector overrides, and expected synthetic-song behaviour in the PR notes so reviewers can reproduce results.
