"""Reusable sEMG signal preprocessing, filtering, normalization, windowing, and TD feature extraction.

All stateful scalers (ChannelStandardScaler) MUST be fit on training-split data only
to prevent data leakage across subjects or sessions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch


@dataclass
class SEMGFilterConfig:
    """Documented sEMG filter configuration."""

    fs_hz: float = 200.0
    bandpass_low_hz: float = 5.0
    bandpass_high_hz: float = 95.0
    bandpass_order: int = 4
    notch_freq_hz: Optional[float] = 50.0
    notch_q: float = 30.0


def validate_semg_signal(signal: np.ndarray, expected_channels: Optional[int] = None) -> np.ndarray:
    """Validate raw multichannel sEMG array shape and numerical integrity.

    Args:
        signal: 2D array of shape (T, C) where T is time samples and C is channels.
        expected_channels: Optional expected channel count.

    Returns:
        Validated float32 array of shape (T, C).

    Raises:
        ValueError: If array has wrong dimensionality, empty length, NaNs/Infs, or channel mismatch.
    """
    arr = np.asarray(signal, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D sEMG array (T, C), got shape {arr.shape}")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"Empty sEMG signal with shape {arr.shape}")
    if expected_channels is not None and arr.shape[1] != expected_channels:
        raise ValueError(f"Expected {expected_channels} channels, got {arr.shape[1]}")
    if not np.all(np.isfinite(arr)):
        n_bad = int(np.size(arr) - np.sum(np.isfinite(arr)))
        raise ValueError(f"sEMG signal contains {n_bad} NaN or Inf values")
    return arr


def filter_semg_signal(signal: np.ndarray, cfg: SEMGFilterConfig) -> np.ndarray:
    """Apply zero-phase Butterworth bandpass and optional powerline notch filtering.

    Args:
        signal: Validated 2D array of shape (T, C).
        cfg: Filter hyperparameters.

    Returns:
        Filtered float32 array of shape (T, C).
    """
    arr = validate_semg_signal(signal)
    nyquist = 0.5 * cfg.fs_hz
    if not (0.0 < cfg.bandpass_low_hz < cfg.bandpass_high_hz < nyquist):
        raise ValueError(
            f"Invalid bandpass [{cfg.bandpass_low_hz}, {cfg.bandpass_high_hz}] Hz "
            f"for fs={cfg.fs_hz} Hz (Nyquist={nyquist} Hz)."
        )

    # Ensure signal is long enough for filtfilt padlen; otherwise gracefully reduce order or skip
    min_len = 3 * (2 * cfg.bandpass_order + 1)
    if arr.shape[0] <= min_len:
        # Signal too short for zero-phase IIR filtering; remove DC offset per channel
        return (arr - arr.mean(axis=0, keepdims=True)).astype(np.float32)

    low = cfg.bandpass_low_hz / nyquist
    high = cfg.bandpass_high_hz / nyquist
    b_bp, a_bp = butter(cfg.bandpass_order, [low, high], btype="band")
    filtered = filtfilt(b_bp, a_bp, arr, axis=0)

    if cfg.notch_freq_hz is not None and 0.0 < cfg.notch_freq_hz < nyquist:
        b_n, a_n = iirnotch(cfg.notch_freq_hz / nyquist, cfg.notch_q)
        if filtered.shape[0] > 3 * max(len(a_n), len(b_n)):
            filtered = filtfilt(b_n, a_n, filtered, axis=0)

    return filtered.astype(np.float32)


class ChannelStandardScaler:
    """Per-channel z-score normalizer fit strictly on training sEMG data."""

    def __init__(self, eps: float = 1e-6) -> None:
        self.eps = eps
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None

    def fit(self, signals: List[np.ndarray] | np.ndarray) -> "ChannelStandardScaler":
        """Compute per-channel mean and std from training signals only.

        Accepts either a list of (T_i, C) arrays or a 3D array (N, T, C) or (N, C, T)
        if channel_axis is last. Here we standardize on time-first (..., T, C).
        """
        if isinstance(signals, np.ndarray):
            if signals.ndim == 2:
                flat = signals
            elif signals.ndim == 3:
                flat = signals.reshape(-1, signals.shape[-1])
            else:
                raise ValueError(f"Unsupported ndarray shape for fit: {signals.shape}")
        else:
            if not signals:
                raise ValueError("Cannot fit ChannelStandardScaler on an empty list.")
            flat = np.concatenate([validate_semg_signal(s) for s in signals], axis=0)

        self.mean_ = flat.mean(axis=0).astype(np.float32)
        self.std_ = np.maximum(flat.std(axis=0), self.eps).astype(np.float32)
        return self

    def transform(self, signal: np.ndarray) -> np.ndarray:
        """Normalize a (T, C) or (N, T, C) array using fitted training statistics."""
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("ChannelStandardScaler must be fit before calling transform().")
        arr = np.asarray(signal, dtype=np.float32)
        return ((arr - self.mean_) / self.std_).astype(np.float32)

    def to_dict(self) -> Dict[str, List[float]]:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Scaler is not fitted.")
        return {"mean": self.mean_.tolist(), "std": self.std_.tolist(), "eps": [self.eps]}

    @classmethod
    def from_dict(cls, data: Dict[str, List[float]]) -> "ChannelStandardScaler":
        scaler = cls(eps=float(data.get("eps", [1e-6])[0]))
        scaler.mean_ = np.asarray(data["mean"], dtype=np.float32)
        scaler.std_ = np.asarray(data["std"], dtype=np.float32)
        return scaler


def segment_signal_windows(
    signal: np.ndarray,
    window_size: int,
    stride: int,
    pad_if_short: bool = True,
) -> np.ndarray:
    """Segment a (T, C) signal into sliding windows of shape (K, window_size, C).

    Note: Call this *within* a single trial/recording AFTER subject-wise splitting
    so overlapping windows never cross train/val/test boundaries.
    """
    arr = validate_semg_signal(signal)
    t_len, n_ch = arr.shape
    if window_size <= 0 or stride <= 0:
        raise ValueError(f"window_size ({window_size}) and stride ({stride}) must be positive.")

    if t_len < window_size:
        if not pad_if_short:
            return np.empty((0, window_size, n_ch), dtype=np.float32)
        pad_len = window_size - t_len
        padded = np.pad(arr, ((0, pad_len), (0, 0)), mode="edge")
        return padded[np.newaxis, :, :].astype(np.float32)

    starts = range(0, t_len - window_size + 1, stride)
    windows = [arr[s : s + window_size] for s in starts]
    return np.stack(windows, axis=0).astype(np.float32)


def extract_td_features(
    window: np.ndarray,
    zc_threshold: float = 0.01,
    ssc_threshold: float = 0.01,
) -> np.ndarray:
    """Extract classic Hudgins time-domain sEMG features per channel.

    Features per channel (5 total):
        1. MAV — Mean Absolute Value
        2. RMS — Root Mean Square
        3. WL  — Waveform Length
        4. ZC  — Zero Crossings (with deadzone threshold)
        5. SSC — Slope Sign Changes (with deadzone threshold)

    Args:
        window: 2D array of shape (T, C).

    Returns:
        1D float32 feature vector of shape (5 * C,).
    """
    w = validate_semg_signal(window)
    # (C,) each
    mav = np.mean(np.abs(w), axis=0)
    rms = np.sqrt(np.mean(w ** 2, axis=0))
    wl = np.sum(np.abs(np.diff(w, axis=0)), axis=0)

    # Zero Crossings
    x1 = w[:-1, :]
    x2 = w[1:, :]
    zc = np.sum(((x1 * x2) < 0.0) & (np.abs(x1 - x2) >= zc_threshold), axis=0).astype(np.float32)

    # Slope Sign Changes
    if w.shape[0] >= 3:
        prev_diff = w[1:-1, :] - w[:-2, :]
        next_diff = w[1:-1, :] - w[2:, :]
        ssc = np.sum(
            ((prev_diff * next_diff) > 0.0)
            & ((np.abs(prev_diff) >= ssc_threshold) | (np.abs(next_diff) >= ssc_threshold)),
            axis=0,
        ).astype(np.float32)
    else:
        ssc = np.zeros(w.shape[1], dtype=np.float32)

    return np.concatenate([mav, rms, wl, zc, ssc], axis=0).astype(np.float32)


def extract_td_features_batch(
    windows: np.ndarray,
    zc_threshold: float = 0.01,
    ssc_threshold: float = 0.01,
) -> np.ndarray:
    """Extract time-domain features for a batch of windows (N, T, C) -> (N, 5 * C)."""
    if windows.ndim != 3:
        raise ValueError(f"Expected 3D array (N, T, C), got {windows.shape}")
    return np.stack(
        [extract_td_features(w, zc_threshold=zc_threshold, ssc_threshold=ssc_threshold) for w in windows],
        axis=0,
    ).astype(np.float32)


def validate_subject_splits(
    train_subjects: List[int],
    val_subjects: List[int],
    test_subjects: List[int],
) -> Tuple[set[int], set[int], set[int]]:
    """Verify strict disjointness of subject-independent train/val/test splits."""
    s_tr, s_va, s_te = set(train_subjects), set(val_subjects), set(test_subjects)
    if (s_tr & s_va) or (s_tr & s_te) or (s_va & s_te):
        raise ValueError(
            f"Data leakage detected! Subject splits overlap: "
            f"tr∩va={s_tr & s_va}, tr∩te={s_tr & s_te}, va∩te={s_va & s_te}"
        )
    return s_tr, s_va, s_te
