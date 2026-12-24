"""Loader and indexer for Ceolini et al. (2020) synchronized DAVIS APS visual frames."""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np

from src.data.semg_loader import TrialKey


APS_FILE_PATTERN = re.compile(r"^subject(\d+)_session(\d+)_([a-z]+)_(\d+)_(\d+)\.tiff$")


def find_aps_directory(raw_data_dir: str | Path) -> Path:
    """Locate the directory containing cropped APS .tiff frames."""
    root = Path(raw_data_dir)
    candidates = [
        root / "relax21_cropped_aps" / "img_cropped",
        root / "relax21_cropped_aps",
        root / "img_cropped",
        root,
    ]
    for cand in candidates:
        if cand.exists() and any(cand.glob("subject*_session*_*.tiff")):
            return cand
    raise FileNotFoundError(
        f"Could not find Ceolini 2020 APS .tiff frames under {root}. "
        "Run `python -m src.data.download_ceolini` first."
    )


def index_ceolini_aps_frames(
    raw_data_dir: str | Path,
    valid_gestures: Sequence[str],
    subjects: Sequence[int] | None = None,
) -> Dict[TrialKey, List[Path]]:
    """Index all APS frame paths grouped by TrialKey and sorted by frame index."""
    aps_dir = find_aps_directory(raw_data_dir)
    valid_set = set(valid_gestures)
    subject_filter = set(subjects) if subjects is not None else None

    grouped: Dict[TrialKey, List[Tuple[int, Path]]] = defaultdict(list)
    for frame_path in aps_dir.iterdir():
        if not frame_path.is_file() or frame_path.name.startswith("._"):
            continue
        m = APS_FILE_PATTERN.match(frame_path.name)
        if not m:
            continue
        subj_id = int(m.group(1))
        if subject_filter is not None and subj_id not in subject_filter:
            continue
        gesture = m.group(3)
        if gesture not in valid_set:
            continue
        sess_id = int(m.group(2))
        trial_idx = int(m.group(4))
        frame_idx = int(m.group(5))

        key = TrialKey(
            subject_id=subj_id,
            session_id=sess_id,
            gesture=gesture,
            trial_idx=trial_idx,
        )
        grouped[key].append((frame_idx, frame_path))

    indexed: Dict[TrialKey, List[Path]] = {}
    for key, pairs in grouped.items():
        pairs.sort(key=lambda x: x[0])
        indexed[key] = [p for _, p in pairs]
    return indexed


def select_aligned_frame_path(frame_paths: Sequence[Path], relative_pos: float) -> Path:
    """Select the APS frame temporally aligned with a fractional position in [0, 1] of a trial."""
    if not frame_paths:
        raise ValueError("Cannot select frame from an empty frame list.")
    pos = float(np.clip(relative_pos, 0.0, 1.0))
    idx = int(round(pos * (len(frame_paths) - 1)))
    return frame_paths[idx]


def load_aps_image(
    image_path: str | Path,
    image_size: int = 48,
    grayscale: bool = True,
) -> np.ndarray:
    """Load an image file, resize to (image_size, image_size), and scale to float32 [0, 1].

    Returns:
        Array of shape (H, W) if grayscale=True else (H, W, 3), dtype float32 in [0.0, 1.0].
    """
    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    img = cv2.imread(str(image_path), flag)
    if img is None:
        raise FileNotFoundError(f"Failed to read image file: {image_path}")
    if not grayscale:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if img.shape[0] != image_size or img.shape[1] != image_size:
        img = cv2.resize(img, (image_size, image_size), interpolation=cv2.INTER_AREA)
    return (img.astype(np.float32) / 255.0)
