"""Realistic visual occlusion simulator for controlled robustness experiments.

Supports:
    - random_rect: Single random rectangular occlusion covering target area fraction.
    - partial_hand: Deterministic or random half/quadrant obstruction (left/right/top/bottom/center).
    - multi_rect: Multiple scattered rectangular occluders summing to target area fraction.
    - complete: 100% occlusion.

Always returns a new array/tensor so the original clean image is preserved for comparison.
"""

from __future__ import annotations

from typing import Literal, Optional, Tuple

import numpy as np


OcclusionMode = Literal["random_rect", "partial_hand", "multi_rect", "complete"]
FillMode = Literal["zero", "noise", "mean"]


def _apply_fill(
    img: np.ndarray,
    mask: np.ndarray,
    fill_mode: FillMode,
    rng: np.random.Generator,
) -> np.ndarray:
    """Fill masked pixels (mask == True) on a copy of img (H, W) or (H, W, C)."""
    out = img.copy()
    if not np.any(mask):
        return out

    if fill_mode == "zero":
        out[mask] = 0.0
    elif fill_mode == "mean":
        mean_val = float(np.mean(img))
        out[mask] = mean_val
    elif fill_mode == "noise":
        lo, hi = (0.0, 255.0) if img.dtype == np.uint8 else (float(img.min()), float(img.max()))
        if hi <= lo:
            lo, hi = 0.0, 1.0
        noise = rng.uniform(lo, hi, size=out.shape).astype(out.dtype)
        out[mask] = noise[mask]
    else:
        raise ValueError(f"Unsupported fill_mode: {fill_mode}")
    return out


def apply_visual_occlusion(
    image: np.ndarray,
    severity: float,
    mode: OcclusionMode = "random_rect",
    fill_mode: FillMode = "zero",
    seed: Optional[int] = None,
    region: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply controlled visual occlusion to an image while preserving the original.

    Args:
        image: 2D (H, W) or 3D (H, W, C) numpy array.
        severity: Fraction of image area to occlude in [0.0, 1.0].
        mode: Occlusion pattern ("random_rect", "partial_hand", "multi_rect", "complete").
        fill_mode: Occluder pixel value strategy ("zero", "noise", "mean").
        seed: Optional integer seed for reproducible occlusion masks.
        region: For "partial_hand", optional side ("left", "right", "top", "bottom", "center").

    Returns:
        Tuple of (occluded_image, boolean_mask) where mask has shape (H, W).
    """
    if not (0.0 <= severity <= 1.0):
        raise ValueError(f"Occlusion severity must be in [0.0, 1.0], got {severity}")
    if image.ndim not in (2, 3):
        raise ValueError(f"Expected 2D (H, W) or 3D (H, W, C) image, got shape {image.shape}")

    h, w = image.shape[:2]
    mask = np.zeros((h, w), dtype=bool)
    rng = np.random.default_rng(seed)

    if severity == 0.0:
        return image.copy(), mask

    if severity >= 1.0 or mode == "complete":
        mask[:, :] = True
        return _apply_fill(image, mask, fill_mode, rng), mask

    if mode == "random_rect":
        target_area = severity * h * w
        aspect = float(rng.uniform(0.5, 2.0))
        occ_h = int(np.clip(round(np.sqrt(target_area * aspect)), 1, h))
        occ_w = int(np.clip(round(target_area / max(occ_h, 1)), 1, w))
        occ_h = int(np.clip(round(target_area / max(occ_w, 1)), 1, h))
        y0 = int(rng.integers(0, max(1, h - occ_h + 1)))
        x0 = int(rng.integers(0, max(1, w - occ_w + 1)))
        mask[y0 : y0 + occ_h, x0 : x0 + occ_w] = True

    elif mode == "partial_hand":
        chosen = region or str(rng.choice(["left", "right", "top", "bottom", "center"]))
        if chosen == "left":
            cut = int(np.clip(round(w * severity), 1, w))
            mask[:, :cut] = True
        elif chosen == "right":
            cut = int(np.clip(round(w * severity), 1, w))
            mask[:, w - cut :] = True
        elif chosen == "top":
            cut = int(np.clip(round(h * severity), 1, h))
            mask[:cut, :] = True
        elif chosen == "bottom":
            cut = int(np.clip(round(h * severity), 1, h))
            mask[h - cut :, :] = True
        elif chosen == "center":
            scale = np.sqrt(severity)
            occ_h = int(np.clip(round(h * scale), 1, h))
            occ_w = int(np.clip(round(w * scale), 1, w))
            y0 = (h - occ_h) // 2
            x0 = (w - occ_w) // 2
            mask[y0 : y0 + occ_h, x0 : x0 + occ_w] = True
        else:
            raise ValueError(f"Unsupported partial_hand region: {chosen}")

    elif mode == "multi_rect":
        n_rects = 3 if severity < 0.5 else 5
        per_rect_area = (severity * h * w) / n_rects
        for _ in range(n_rects):
            aspect = float(rng.uniform(0.6, 1.7))
            occ_h = int(np.clip(round(np.sqrt(per_rect_area * aspect)), 1, h))
            occ_w = int(np.clip(round(per_rect_area / max(occ_h, 1)), 1, w))
            y0 = int(rng.integers(0, max(1, h - occ_h + 1)))
            x0 = int(rng.integers(0, max(1, w - occ_w + 1)))
            mask[y0 : y0 + occ_h, x0 : x0 + occ_w] = True
    else:
        raise ValueError(f"Unsupported occlusion mode: {mode}")

    return _apply_fill(image, mask, fill_mode, rng), mask
