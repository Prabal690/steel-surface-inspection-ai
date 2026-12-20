"""Run-length encoding helpers for Severstal-style annotations.

The Kaggle Severstal Steel Defect Detection format stores each defect mask as
an RLE string in *column-major* (Fortran) order: pairs of
``(start_position_1_indexed, run_length)`` separated by spaces.

This module converts those strings to/from a single multi-class mask where
pixel values are 0=background, 1..4=defect classes (see src/constants.py).
"""

from __future__ import annotations

import numpy as np


def decode_rle(rle: str | None, shape: tuple[int, int]) -> np.ndarray:
    """Decode one RLE string into a binary (0/1) uint8 mask of ``shape`` (h, w)."""
    height, width = shape
    if height <= 0 or width <= 0:
        raise ValueError(f"Mask dimensions must be positive, got {shape}")
    if rle is None or (isinstance(rle, float) and np.isnan(rle)) or str(rle).strip() == "":
        return np.zeros((height, width), dtype=np.uint8)
    try:
        parts = np.array(str(rle).split(), dtype=np.int64)
    except (OverflowError, ValueError) as exc:
        raise ValueError("RLE tokens must be integers representable as int64") from exc
    if parts.size % 2 != 0:
        raise ValueError(f"RLE string must have an even number of values, got {parts.size}")
    starts_1_indexed = parts[0::2]
    lengths = parts[1::2]
    total = height * width
    if (np.any(starts_1_indexed < 1) or np.any(starts_1_indexed > total)
            or np.any(lengths < 1)
            or np.any(lengths > total - (starts_1_indexed - 1))):
        raise ValueError(f"RLE run outside mask bounds for shape {shape}")
    starts = starts_1_indexed - 1  # to 0-indexed
    flat = np.zeros(height * width, dtype=np.uint8)
    for start, length in zip(starts, lengths):
        flat[start:start + length] = 1
    # Column-major: first index changes fastest.
    return flat.reshape((height, width), order="F")


def encode_rle(binary_mask: np.ndarray) -> str:
    """Encode a binary mask back to a column-major RLE string (round-trip safe)."""
    pixels = np.asarray(binary_mask, dtype=np.uint8).flatten(order="F")
    # 1-indexed positions of foreground pixels, grouped into runs.
    fg = np.flatnonzero(pixels)
    if fg.size == 0:
        return ""
    breaks = np.flatnonzero(np.diff(fg) > 1)
    run_starts = np.concatenate([[fg[0]], fg[breaks + 1]])
    run_ends = np.concatenate([fg[breaks], [fg[-1]]])
    runs = []
    for start, end in zip(run_starts, run_ends):
        runs.append(str(int(start) + 1))          # back to 1-indexed
        runs.append(str(int(end - start + 1)))
    return " ".join(runs)


def mask_from_rles(rle_by_class: dict[int, str | None],
                   shape: tuple[int, int]) -> np.ndarray:
    """Build a 5-class mask from ``{class_id: rle}``.

    If defect polygons overlap (rare), the higher class id wins because we
    paint classes in ascending order. This is deterministic and easy to audit.
    """
    mask = np.zeros(shape, dtype=np.uint8)
    for class_id in sorted(rle_by_class):
        if class_id == 0:
            continue
        binary = decode_rle(rle_by_class[class_id], shape)
        mask[binary == 1] = class_id
    return mask
