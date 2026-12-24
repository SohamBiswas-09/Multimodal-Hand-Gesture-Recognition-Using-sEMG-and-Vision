"""Standalone loader for NinaPro DB5 (.mat files, 16-channel Myo sEMG @ 200 Hz).

IMPORTANT SCIENTIFIC NOTICE:
NinaPro DB5 contains sEMG, IMU, and CyberGlove kinematic data ONLY. It does NOT
contain synchronized RGB video of the participant's hand. This loader is strictly
for standalone sEMG validation and MUST NEVER be paired with external vision datasets.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.io import loadmat

from src.data.preprocessing import (
    SEMGFilterConfig,
    filter_semg_signal,
    segment_signal_windows,
    validate_semg_signal,
)


@dataclass
class NinaProRecording:
    """Single NinaPro DB5 exercise recording for one subject."""

    subject_id: int
    exercise_id: int
    emg: np.ndarray  # (T, 16)
    stimulus: np.ndarray  # (T,) integer gesture labels (0 = rest)
    repetition: np.ndarray  # (T,) integer repetition index
    fs_hz: float = 200.0


def load_ninapro_db5_mat(mat_path: str | Path, subject_id: int, exercise_id: int) -> NinaProRecording:
    """Load a single NinaPro DB5 MATLAB (.mat) file."""
    path = Path(mat_path)
    if not path.exists():
        raise FileNotFoundError(f"NinaPro DB5 .mat file not found: {path}")

    mat = loadmat(str(path))
    for key in ("emg", "restimulus", "rerepetition"):
        if key not in mat and key.replace("re", "") not in mat:
            raise KeyError(f"Expected key '{key}' in {path}; found {list(mat.keys())}")

    emg = validate_semg_signal(mat["emg"], expected_channels=16)
    stim_key = "restimulus" if "restimulus" in mat else "stimulus"
    rep_key = "rerepetition" if "rerepetition" in mat else "repetition"
    stimulus = np.asarray(mat[stim_key]).reshape(-1).astype(np.int64)
    repetition = np.asarray(mat[rep_key]).reshape(-1).astype(np.int64)

    if not (len(emg) == len(stimulus) == len(repetition)):
        raise ValueError(
            f"Length mismatch in {path}: emg={len(emg)}, stimulus={len(stimulus)}, repetition={len(repetition)}"
        )

    return NinaProRecording(
        subject_id=subject_id,
        exercise_id=exercise_id,
        emg=emg,
        stimulus=stimulus,
        repetition=repetition,
    )


def segment_ninapro_recording(
    rec: NinaProRecording,
    window_size: int = 200,
    stride: int = 100,
    filter_cfg: Optional[SEMGFilterConfig] = None,
    exclude_rest: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Filter and segment a NinaPro recording strictly within contiguous (stimulus, repetition) blocks.

    Segmenting within each repetition prevents overlapping windows from crossing
    gesture transitions or repetition boundaries.

    Returns:
        windows: (N, window_size, 16)
        labels: (N,)
        repetitions: (N,)
    """
    emg = filter_semg_signal(rec.emg, filter_cfg) if filter_cfg is not None else rec.emg
    all_windows: List[np.ndarray] = []
    all_labels: List[int] = []
    all_reps: List[int] = []

    unique_pairs = sorted(set(zip(rec.stimulus.tolist(), rec.repetition.tolist())))
    for stim, rep in unique_pairs:
        if exclude_rest and stim == 0:
            continue
        if rep == 0:
            continue
        idx = np.where((rec.stimulus == stim) & (rec.repetition == rep))[0]
        if len(idx) < window_size:
            continue
        block = emg[idx]
        wins = segment_signal_windows(block, window_size=window_size, stride=stride, pad_if_short=False)
        if len(wins) > 0:
            all_windows.append(wins)
            all_labels.extend([int(stim)] * len(wins))
            all_reps.extend([int(rep)] * len(wins))

    if not all_windows:
        return (
            np.empty((0, window_size, 16), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
        )
    return (
        np.concatenate(all_windows, axis=0),
        np.asarray(all_labels, dtype=np.int64),
        np.asarray(all_reps, dtype=np.int64),
    )


def discover_ninapro_db5(root_dir: str | Path) -> Dict[int, List[Path]]:
    """Discover extracted NinaPro DB5 .mat files grouped by subject ID."""
    root = Path(root_dir)
    if not root.exists():
        return {}
    by_subject: Dict[int, List[Path]] = {}
    for mat_file in sorted(root.rglob("S*_E*_A1.mat")):
        stem = mat_file.stem
        try:
            subj = int(stem.split("_")[0].lstrip("Ss"))
        except ValueError:
            continue
        by_subject.setdefault(subj, []).append(mat_file)
    return by_subject
