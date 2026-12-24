"""Loader for Ceolini et al. (2020) synchronized 8-channel Myo sEMG recordings."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from src.data.preprocessing import SEMGFilterConfig, filter_semg_signal, validate_semg_signal


EMG_FILE_PATTERN = re.compile(r"^subject(\d+)_session(\d+)_emg\.npy$")


@dataclass(frozen=True)
class TrialKey:
    """Unique identifier for a single synchronized gesture trial."""

    subject_id: int
    session_id: int
    gesture: str
    trial_idx: int

    def as_str(self) -> str:
        return f"subject{self.subject_id:02d}_session{self.session_id:02d}_{self.gesture}_{self.trial_idx}"


@dataclass
class SEMGTrial:
    """Contiguous sEMG recording for one gesture trial."""

    key: TrialKey
    signal: np.ndarray  # (T, 8) float32
    start_idx: int
    end_idx: int


def find_emg_directory(raw_data_dir: str | Path) -> Path:
    """Locate the directory containing subjectXX_sessionYY_emg.npy files."""
    root = Path(raw_data_dir)
    candidates = [
        root / "relax21_raw_emg" / "EMG",
        root / "relax21_raw_emg",
        root / "EMG",
        root,
    ]
    for cand in candidates:
        if cand.exists() and any(cand.glob("subject*_session*_emg.npy")):
            return cand
    raise FileNotFoundError(
        f"Could not find Ceolini 2020 sEMG files under {root}. "
        "Run `python -m src.data.download_ceolini` first."
    )


def extract_session_trials(
    emg_path: Path,
    ann_path: Path,
    subject_id: int,
    session_id: int,
    valid_gestures: Sequence[str],
    filter_cfg: SEMGFilterConfig | None = None,
    min_trial_samples: int = 50,
) -> List[SEMGTrial]:
    """Load one session's sEMG & annotation arrays and split into contiguous gesture trials.

    Filtering is applied to the full continuous session recording BEFORE slicing
    individual trials so edge transients do not distort short gesture segments.
    """
    raw_emg = np.load(emg_path, allow_pickle=False)
    ann = np.load(ann_path, allow_pickle=True)

    emg = validate_semg_signal(raw_emg, expected_channels=8)
    if len(ann) != len(emg):
        raise ValueError(f"Length mismatch in {emg_path.name}: emg={len(emg)}, ann={len(ann)}")

    if filter_cfg is not None:
        emg = filter_semg_signal(emg, filter_cfg)

    valid_set = set(valid_gestures)
    gesture_counts: Dict[str, int] = defaultdict(int)
    trials: List[SEMGTrial] = []

    n = len(ann)
    cur_label = str(ann[0]).strip()
    start = 0

    for i in range(1, n + 1):
        label = str(ann[i]).strip() if i < n else "__END__"
        if label != cur_label:
            if cur_label in valid_set and (i - start) >= min_trial_samples:
                t_idx = gesture_counts[cur_label]
                gesture_counts[cur_label] += 1
                key = TrialKey(
                    subject_id=subject_id,
                    session_id=session_id,
                    gesture=cur_label,
                    trial_idx=t_idx,
                )
                trials.append(
                    SEMGTrial(
                        key=key,
                        signal=emg[start:i].copy(),
                        start_idx=start,
                        end_idx=i,
                    )
                )
            cur_label = label
            start = i

    return trials


def load_all_ceolini_semg_trials(
    raw_data_dir: str | Path,
    valid_gestures: Sequence[str],
    filter_cfg: SEMGFilterConfig | None = None,
    subjects: Sequence[int] | None = None,
) -> Dict[TrialKey, SEMGTrial]:
    """Load all Ceolini 2020 sEMG trials indexed by TrialKey."""
    emg_dir = find_emg_directory(raw_data_dir)
    subject_filter = set(subjects) if subjects is not None else None
    all_trials: Dict[TrialKey, SEMGTrial] = {}

    for emg_path in sorted(emg_dir.glob("subject*_session*_emg.npy")):
        if emg_path.name.startswith("._"):
            continue
        m = EMG_FILE_PATTERN.match(emg_path.name)
        if not m:
            continue
        subj_id, sess_id = int(m.group(1)), int(m.group(2))
        if subject_filter is not None and subj_id not in subject_filter:
            continue

        ann_path = emg_path.with_name(f"subject{subj_id:02d}_session{sess_id:02d}_ann.npy")
        if not ann_path.exists():
            raise FileNotFoundError(f"Missing annotation file for {emg_path.name}: {ann_path}")

        session_trials = extract_session_trials(
            emg_path=emg_path,
            ann_path=ann_path,
            subject_id=subj_id,
            session_id=sess_id,
            valid_gestures=valid_gestures,
            filter_cfg=filter_cfg,
        )
        for tr in session_trials:
            if tr.key in all_trials:
                raise ValueError(f"Duplicate TrialKey encountered: {tr.key}")
            all_trials[tr.key] = tr

    return all_trials


def load_single_semg_file(file_path: str | Path, expected_channels: int = 8) -> np.ndarray:
    """Load a standalone sEMG file (.npy or .csv) for inference or Streamlit upload."""
    p = Path(file_path)
    if p.suffix.lower() == ".npy":
        arr = np.load(p, allow_pickle=False)
    elif p.suffix.lower() == ".csv":
        arr = np.loadtxt(p, delimiter=",", dtype=np.float32)
    else:
        raise ValueError(f"Unsupported sEMG file format: {p.suffix} (expected .npy or .csv)")
    return validate_semg_signal(arr, expected_channels=expected_channels)
