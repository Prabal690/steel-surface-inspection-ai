"""256x256 tiling + overlap-inference stitching.

Training slices each steel-strip image into non-overlapping 256x256 tiles.
Inference slides the same tile with a smaller stride (192, i.e. 64px overlap)
and blends the per-tile probability maps with a centre-weighted window so
defects crossing a tile boundary are not cut in half (deck: 'Overlap
inference', 49.25% -> 52.54% preliminary Mean Defect Dice).
"""

from __future__ import annotations

import numpy as np


def _axis_shape(value: int | tuple[int, int] | list[int],
                stride: int | tuple[int, int] | list[int] | None = None
                ) -> tuple[int, int]:
    if isinstance(value, int):
        tile = (value, value)
    elif isinstance(value, (tuple, list)) and len(value) == 2:
        tile = (int(value[0]), int(value[1]))
    else:
        raise ValueError("Tile shape must be an integer or (height, width)")
    if stride is None:
        step = tile
    elif isinstance(stride, int):
        step = (stride, stride)
    elif isinstance(stride, (tuple, list)) and len(stride) == 2:
        step = (int(stride[0]), int(stride[1]))
    else:
        raise ValueError("Stride must be an integer or (height, width)")
    if min(tile) <= 0 or min(step) <= 0:
        raise ValueError("Tile dimensions and strides must be positive")
    if step[0] > tile[0] or step[1] > tile[1]:
        raise ValueError("Tile strides cannot exceed their corresponding tile dimensions")
    return tile, step


def get_tile_positions(length: int, tile_size: int, stride: int) -> list[int]:
    """Start offsets along one axis; last tile is flush with the far edge."""
    if length <= tile_size:
        return [0]
    positions = list(range(0, length - tile_size + 1, stride))
    last = length - tile_size
    if positions[-1] != last:
        positions.append(last)
    return positions


def iter_tile_positions(height: int, width: int, tile_size: int,
                        stride: int | tuple[int, int] | list[int]
                        ) -> list[tuple[int, int]]:
    """All (y, x) tile origins covering an image of shape (height, width)."""
    (tile_height, tile_width), (stride_y, stride_x) = _axis_shape(tile_size, stride)
    ys = get_tile_positions(height, tile_height, stride_y)
    xs = get_tile_positions(width, tile_width, stride_x)
    return [(y, x) for y in ys for x in xs]


def extract_tile(array: np.ndarray, y: int, x: int, tile_size: int,
                 pad_value: int = 0) -> np.ndarray:
    """Crop a tile_size x tile_size patch, zero-padding at the borders."""
    return extract_rect_tile(array, y, x, (tile_size, tile_size), pad_value)


def extract_rect_tile(array: np.ndarray, y: int, x: int,
                      tile_shape: int | tuple[int, int] | list[int],
                      pad_value: int = 0) -> np.ndarray:
    """Crop a rectangular tile and pad its bottom/right edges when necessary."""
    (tile_height, tile_width), _ = _axis_shape(tile_shape)
    height, width = array.shape[:2]
    patch = array[y:y + tile_height, x:x + tile_width]
    if patch.shape[0] == tile_height and patch.shape[1] == tile_width:
        return patch
    if array.ndim == 3:
        padded = np.full(
            (tile_height, tile_width, array.shape[2]), pad_value, dtype=array.dtype)
    else:
        padded = np.full((tile_height, tile_width), pad_value, dtype=array.dtype)
    padded[:patch.shape[0], :patch.shape[1]] = patch
    return padded


def weight_window(tile_size: int | tuple[int, int] | list[int],
                  floor: float = 0.05) -> np.ndarray:
    """2D blending window: 1.0 in the centre, ramping down to ``floor`` at edges."""
    (tile_height, tile_width), _ = _axis_shape(tile_size)

    def ramp_for(length: int) -> np.ndarray:
        axis = np.minimum(np.arange(length), np.arange(length)[::-1]).astype(np.float32)
        ramp = np.clip(axis / max(length // 4, 1), 0.0, 1.0)
        return floor + (1.0 - floor) * ramp

    return np.outer(ramp_for(tile_height), ramp_for(tile_width)).astype(np.float32)


def add_tile(canvas: np.ndarray, weight_canvas: np.ndarray,
             prob_tile: np.ndarray, y: int, x: int, window: np.ndarray) -> None:
    """Accumulate one tile's probability map into the full-image canvases."""
    h, w = canvas.shape[:2]
    th, tw = prob_tile.shape[:2]
    y2, x2 = min(y + th, h), min(x + tw, w)
    crop_h, crop_w = y2 - y, x2 - x
    if crop_h <= 0 or crop_w <= 0:
        return
    win = window[:crop_h, :crop_w]
    canvas[y:y2, x:x2] += prob_tile[:crop_h, :crop_w] * win[..., None]
    weight_canvas[y:y2, x:x2] += win


def stitch(prob_tiles_with_pos, height: int, width: int, num_classes: int,
           tile_size: int | tuple[int, int] | list[int]) -> np.ndarray:
    """Blend ``[(prob_tile, y, x), ...]`` into an (h, w, C) probability map."""
    canvas = np.zeros((height, width, num_classes), dtype=np.float32)
    weights = np.zeros((height, width), dtype=np.float32)
    window = weight_window(tile_size)
    for prob_tile, y, x in prob_tiles_with_pos:
        add_tile(canvas, weights, prob_tile, y, x, window)
    weights = np.maximum(weights, 1e-6)
    return canvas / weights[..., None]
