"""DVS Event-Camera loader & 2-channel polarity histogram voxelizer for Ceolini et al. (2020).

Converts raw DVS event streams (x, y, timestamp, polarity) from `relax21_raw_dvs.zip`
into 2-channel spatial event histograms (ON-polarity, OFF-polarity) temporally aligned
with each synchronized (subject, session, gesture, trial) sEMG window.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np


def events_to_polarity_frame(
    events: np.ndarray,
    sensor_size: Tuple[int, int] = (128, 128),
    out_size: int = 48,
) -> np.ndarray:
    """Convert an (N, 4) DVS event array [x, y, t, polarity] into a (2, out_size, out_size) tensor.

    Channel 0 accumulates positive (ON) polarity events; Channel 1 accumulates negative (OFF)
    polarity events, followed by log1p compression and per-frame normalization to [0, 1].
    """
    arr = np.asarray(events)
    if arr.ndim != 2 or arr.shape[1] < 4:
        raise ValueError(f"Expected 2D DVS event array (N, 4), got shape {arr.shape}")

    h, w = sensor_size
    frame = np.zeros((2, h, w), dtype=np.float32)

    if len(arr) > 0:
        xs = np.clip(arr[:, 0].astype(np.int64), 0, w - 1)
        ys = np.clip(arr[:, 1].astype(np.int64), 0, h - 1)
        pol = (arr[:, 3] > 0).astype(np.int64)  # 1 -> ON (ch 0), 0 -> OFF (ch 1)
        ch = 1 - pol
        np.add.at(frame, (ch, ys, xs), 1.0)
        frame = np.log1p(frame)
        max_val = float(frame.max())
        if max_val > 0.0:
            frame /= max_val

    if (h, w) != (out_size, out_size):
        resized = np.stack(
            [cv2.resize(frame[c], (out_size, out_size), interpolation=cv2.INTER_AREA) for c in range(2)],
            axis=0,
        )
        return resized.astype(np.float32)
    return frame.astype(np.float32)


def find_dvs_directory(raw_data_dir: str | Path) -> Path:
    """Locate extracted DVS event files under data/raw/ceolini2020."""
    root = Path(raw_data_dir)
    for cand in (root / "relax21_raw_dvs" / "DVS", root / "relax21_raw_dvs", root / "DVS"):
        if cand.exists() and any(cand.glob("subject*_session*")):
            return cand
    raise FileNotFoundError(
        f"DVS event files not found under {root}. Download `relax21_raw_dvs.zip` (~1.52 GB) via:\n"
        "  python -m src.data.download_ceolini --output-dir data/raw/ceolini2020 --files relax21_raw_dvs.zip"
    )
