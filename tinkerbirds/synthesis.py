from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from numpy.random import default_rng, Generator


@dataclass
class DistributionSpec:
    base: float
    std_dev: Optional[float] = None
    is_int: bool = False

    def sample(self, rng: Generator) -> float:
        if self.std_dev is None or self.std_dev <= 0.0:
            return self._cast(self.base)
        value = rng.normal(loc=self.base, scale=self.std_dev)
        return self._cast(value)

    def _cast(self, value: float) -> float:
        if self.is_int:
            return float(max(1, int(round(value))))
        return float(value)


@dataclass
class NoteEvent:
    start_time: float
    duration: float
    frequency: float


def synthesize_note_events(
    events: List[NoteEvent],
    *,
    sample_rate: int,
    fade_length: int,
    volume: float,
    target_dbfs: float,
) -> Tuple[np.ndarray, List[dict]]:
    if not events:
        return np.zeros(0, dtype=np.float32), []

    events = sorted(events, key=lambda ev: ev.start_time)
    volume = float(np.clip(volume, 0.0, 1.0))

    segments: List[np.ndarray] = []
    metadata: List[dict] = []
    current_time = 0.0
    current_phase = 0.0

    for note_index, event in enumerate(events):
        start_time = max(0.0, float(event.start_time))
        duration = max(float(event.duration), 1e-3)
        frequency = max(float(event.frequency), 20.0)

        if start_time > current_time:
            silence = start_time - current_time
            silence_samples = int(round(silence * sample_rate))
            if silence_samples > 0:
                segments.append(np.zeros(silence_samples, dtype=np.float32))
            current_time += silence

        note_wave, current_phase = _generate_flat_note(
            frequency,
            duration,
            sample_rate=sample_rate,
            volume=volume,
            fade_length=fade_length,
            initial_phase=current_phase,
        )
        segments.append(note_wave)
        metadata.append(
            {
                "note_index": note_index,
                "start_time_s": start_time,
                "duration_s": duration,
                "frequency_hz": frequency,
            }
        )
        current_time = start_time + duration

    waveform = np.concatenate(segments).astype(np.float32)
    normalized_waveform = _normalize_waveform(waveform, target_dbfs)
    normalized_waveform = np.clip(normalized_waveform, -1.0, 1.0)
    return normalized_waveform, metadata


@dataclass
class ManualSynthesisSettings:
    sample_rate: int
    window_size: int
    fade_length: int
    volume: float
    target_dbfs: float
    sequence_count: int
    sequence_gaps: List[float]
    notes_spec: DistributionSpec
    duration_spec: DistributionSpec
    silence_spec: DistributionSpec
    frequency_spec: DistributionSpec
    seed: Optional[int] = None


def _normalize_waveform(waveform: np.ndarray, target_dbfs: float) -> np.ndarray:
    if waveform.size == 0:
        return waveform.astype(np.float32)
    rms = np.sqrt(np.mean(waveform**2))
    if rms == 0:
        return np.zeros_like(waveform, dtype=np.float32)
    scale = 10 ** (target_dbfs / 20.0) / rms
    return waveform.astype(np.float32) * scale


def _generate_flat_note(
    freq: float,
    duration_s: float,
    *,
    sample_rate: int,
    volume: float,
    fade_length: int,
    initial_phase: float,
) -> Tuple[np.ndarray, float]:
    duration_s = max(duration_s, 1e-3)
    freq = max(freq, 20.0)
    n_samples = max(int(round(duration_s * sample_rate)), 1)
    t = np.arange(n_samples, dtype=np.float64)
    phase_increment = 2.0 * np.pi * freq / sample_rate
    phases = initial_phase + phase_increment * t
    signal_wave = volume * np.sin(phases)

    if fade_length > 0:
        fade = min(fade_length, n_samples)
        if fade > 0:
            fade_in = np.linspace(0.0, 1.0, fade, dtype=np.float64)
            signal_wave[:fade] *= fade_in
            signal_wave[-fade:] *= fade_in[::-1]

    end_phase = phases[-1] + phase_increment
    return signal_wave.astype(np.float32), float(np.mod(end_phase, 2 * np.pi))


def synthesize_manual_song(
    settings: ManualSynthesisSettings,
) -> Tuple[np.ndarray, List[dict]]:
    rng = default_rng(settings.seed)
    sequence_gaps = list(settings.sequence_gaps)
    if len(sequence_gaps) < max(0, settings.sequence_count - 1):
        sequence_gaps.extend([0.0] * (settings.sequence_count - 1 - len(sequence_gaps)))
    volume = float(np.clip(settings.volume, 0.0, 1.0))

    segments: List[np.ndarray] = []
    metadata: List[dict] = []
    current_time = 0.0
    current_phase = 0.0
    note_index = 0

    for sequence_idx in range(settings.sequence_count):
        notes_in_sequence = int(max(1, settings.notes_spec.sample(rng)))
        for note_pos in range(notes_in_sequence):
            duration = float(max(settings.duration_spec.sample(rng), 1e-3))
            frequency = float(max(settings.frequency_spec.sample(rng), 20.0))
            note_wave, current_phase = _generate_flat_note(
                frequency,
                duration,
                sample_rate=settings.sample_rate,
                volume=volume,
                fade_length=settings.fade_length,
                initial_phase=current_phase,
            )
            segments.append(note_wave)
            metadata.append(
                {
                    "sequence_index": sequence_idx,
                    "note_index": note_index,
                    "start_time_s": current_time,
                    "duration_s": duration,
                    "frequency_hz": frequency,
                }
            )
            note_index += 1
            current_time += duration

            if note_pos < notes_in_sequence - 1:
                silence = float(max(settings.silence_spec.sample(rng), 0.0))
                if silence > 0:
                    silence_samples = int(round(silence * settings.sample_rate))
                    if silence_samples > 0:
                        segments.append(np.zeros(silence_samples, dtype=np.float32))
                    current_time += silence

        if sequence_idx < settings.sequence_count - 1:
            gap = float(max(sequence_gaps[sequence_idx], 0.0))
            if gap > 0:
                gap_samples = int(round(gap * settings.sample_rate))
                if gap_samples > 0:
                    segments.append(np.zeros(gap_samples, dtype=np.float32))
                current_time += gap

    if not segments:
        return np.zeros(0, dtype=np.float32), []

    waveform = np.concatenate(segments).astype(np.float32)
    normalized_waveform = _normalize_waveform(waveform, settings.target_dbfs)
    normalized_waveform = np.clip(normalized_waveform, -1.0, 1.0)
    return normalized_waveform, metadata
