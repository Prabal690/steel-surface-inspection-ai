"""Resumable, versioned uint8 cache for immutable train/validation tiles."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.config import PROJECT_ROOT
from src.experiment_console.selection import select_split, tile_rows_for_selection
from src.tiling import extract_rect_tile

CACHE_VERSION = 2
CLAHE_SETTINGS = {"clip_limit": 2.0, "tile_grid_size": [8, 8]}


def _absolute_path(value: str | Path, root: Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolved_config(config: dict[str, Any] | None = None,
                     root: str | Path = PROJECT_ROOT) -> dict[str, Any]:
    if config is not None:
        return config
    from src.experiment_console.config import resolve_experiment_config
    return resolve_experiment_config("M04", {})


def build_cache_spec(
    config: dict[str, Any] | None = None,
    *,
    tile_shape: tuple[int, int] | None = None,
    stride: tuple[int, int] | None = None,
    clahe: bool | None = None,
    root: str | Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Fingerprint cache settings and only the permitted train/val source files."""
    project_root = Path(root)
    resolved = _resolved_config(config, project_root)
    data = resolved["data"]
    shape = tuple(tile_shape or data["tile_shape"])
    step = tuple(stride or shape)
    if min(shape) <= 0 or min(step) <= 0:
        raise ValueError("Tile and stride dimensions must be positive")
    if shape != step:
        raise ValueError(
            "The training cache requires non-overlapping tiles (stride equal "
            "to tile dimensions) so ground-truth pixel coverage is conserved")
    use_clahe = bool(data["use_clahe"] if clahe is None else clahe)
    splits_path = _absolute_path(
        data.get("splits_csv", "data/processed/splits.csv"), project_root)
    tiles_path = _absolute_path(
        data["tiles_csv"], project_root)
    image_dir = _absolute_path(data["img_dir"], project_root)
    mask_dir = _absolute_path(data["multilabel_mask_dir"], project_root)
    image_shape = tuple(data["image_shape"])
    sources: list[dict[str, Any]] = []
    selections = {}
    rows = []
    for split in ("train", "val"):
        selection = select_split(
            splits_path, split, 100, int(resolved["training"]["seed"]),
            shape, image_shape)
        selections[split] = selection
        rows.extend(tile_rows_for_selection(tiles_path, selection, split))
    for image_id in sorted({
            str(row["image_id"]) for row in rows}):
        image_path = image_dir / image_id
        mask_path = mask_dir / f"{Path(image_id).stem}.png"
        for path in (image_path, mask_path):
            if not path.is_file():
                raise FileNotFoundError(f"Cache source file not found: {path}")
            stat = path.stat()
            sources.append({
                "path": str(path.resolve()),
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            })
    source_manifest = {
        "splits_sha256": _file_sha256(splits_path),
        "tiles_sha256": _file_sha256(tiles_path),
        "source_files": sources,
    }
    source_digest = hashlib.sha256(
        json.dumps(source_manifest, sort_keys=True).encode("utf-8")
    ).hexdigest()
    payload = {
        "cache_version": CACHE_VERSION,
        "tile_shape": list(shape),
        "stride": list(step),
        "clahe_enabled": use_clahe,
        "clahe_settings": CLAHE_SETTINGS if use_clahe else None,
        "source_digest": source_digest,
        "split_counts": {
            split: selection["selected_images"]
            for split, selection in selections.items()
        },
        "tile_count": len(rows),
    }
    key = hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:24]
    return {
        "key": key,
        "spec": payload,
        "source_manifest": source_manifest,
        "rows": rows,
        "selections": selections,
        "image_dir": image_dir,
        "mask_dir": mask_dir,
    }


def cache_directory(spec: dict[str, Any],
                    root: str | Path = PROJECT_ROOT) -> Path:
    return Path(root) / "outputs" / "tile_cache" / spec["key"]


def estimate_cache_bytes(spec: dict[str, Any]) -> int:
    height, width = spec["spec"]["tile_shape"]
    return int(spec["spec"]["tile_count"] * height * width * 5)


def plan_tile_cache(
    config: dict[str, Any] | None = None,
    *,
    tile_shape: tuple[int, int] | None = None,
    stride: tuple[int, int] | None = None,
    clahe: bool | None = None,
    output_root: str | Path = PROJECT_ROOT,
    disk_margin: float = 1.15,
) -> dict[str, Any]:
    if disk_margin < 1:
        raise ValueError("disk_margin must be at least 1")
    info = build_cache_spec(
        config, tile_shape=tile_shape, stride=stride, clahe=clahe,
        root=PROJECT_ROOT)
    destination = cache_directory(info, output_root)
    estimated_bytes = estimate_cache_bytes(info)
    required_bytes = int(estimated_bytes * disk_margin)
    probe = destination.parent
    while not probe.exists():
        probe = probe.parent
    free_bytes = shutil.disk_usage(probe).free
    return {
        "cache_key": info["key"],
        "path": str(destination),
        "tile_shape": info["spec"]["tile_shape"],
        "stride": info["spec"]["stride"],
        "tile_count": info["spec"]["tile_count"],
        "train_images": info["spec"]["split_counts"]["train"],
        "validation_images": info["spec"]["split_counts"]["val"],
        "estimated_array_bytes": estimated_bytes,
        "required_bytes_with_margin": required_bytes,
        "free_bytes": free_bytes,
        "sufficient_space": free_bytes >= required_bytes,
        "test_split_used": False,
    }


def cache_is_complete(path: str | Path, expected_spec: dict[str, Any]) -> bool:
    directory = Path(path)
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    count = int(expected_spec["spec"]["tile_count"])
    shape = expected_spec["spec"]["tile_shape"]
    return (
        manifest.get("state") == "complete"
        and manifest.get("key") == expected_spec["key"]
        and manifest.get("spec") == expected_spec["spec"]
        and manifest.get("tile_count") == count
        and (directory / "images.npy").is_file()
        and (directory / "masks.npy").is_file()
        and (directory / "images.npy").stat().st_size >= count * shape[0] * shape[1]
        and (directory / "masks.npy").stat().st_size >= count * shape[0] * shape[1] * 4
    )


def current_cache_path(
    config: dict[str, Any] | None = None,
    *,
    root: str | Path = PROJECT_ROOT,
) -> Path | None:
    try:
        info = build_cache_spec(config, root=root)
    except (FileNotFoundError, OSError):
        return None
    path = cache_directory(info, root)
    return path if cache_is_complete(path, info) else None


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def _tile_manifest_row(row: dict[str, Any], index: int,
                       mask_tile: np.ndarray) -> dict[str, Any]:
    return {
        "index": index,
        "split": str(row["split"]),
        "image_id": str(row["image_id"]),
        "x": int(row["x"]),
        "y": int(row["y"]),
        "mask_sum": int(mask_tile.sum(dtype=np.uint64)),
        "defect_pixels": int(np.count_nonzero(mask_tile)),
        "empty": not bool(np.any(mask_tile)),
    }


def build_tile_cache(
    config: dict[str, Any] | None = None,
    *,
    tile_shape: tuple[int, int] | None = None,
    stride: tuple[int, int] | None = None,
    clahe: bool | None = None,
    output_root: str | Path = PROJECT_ROOT,
    disk_margin: float = 1.15,
    progress_interval: int = 128,
) -> tuple[Path, dict[str, Any]]:
    """Create/resume cache in a staging directory and publish it atomically."""
    if disk_margin < 1:
        raise ValueError("disk_margin must be at least 1")
    if progress_interval < 1:
        raise ValueError("progress_interval must be positive")
    info = build_cache_spec(
        config, tile_shape=tile_shape, stride=stride, clahe=clahe,
        root=PROJECT_ROOT)
    destination = cache_directory(info, output_root)
    plan = plan_tile_cache(
        config, tile_shape=tile_shape, stride=stride, clahe=clahe,
        output_root=output_root, disk_margin=disk_margin)
    expected_bytes = plan["estimated_array_bytes"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    free_bytes = plan["free_bytes"]
    required_bytes = plan["required_bytes_with_margin"]
    if free_bytes < required_bytes and not cache_is_complete(destination, info):
        raise OSError(
            f"Tile cache needs approximately {required_bytes / 1024 ** 3:.2f} GiB "
            f"including {disk_margin:.0%} safety margin, but only "
            f"{free_bytes / 1024 ** 3:.2f} GiB is free")
    if cache_is_complete(destination, info):
        return destination, {
            "state": "reused",
            "cache_key": info["key"],
            "tile_count": info["spec"]["tile_count"],
            "estimated_bytes": expected_bytes,
            "free_bytes": free_bytes,
        }

    lock_path = destination.parent / f"{info['key']}.lock"
    try:
        lock_descriptor = os.open(
            lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise RuntimeError(
            f"Another cache build appears active for key {info['key']}: "
            f"{lock_path}") from exc
    partial = destination.parent / f"{info['key']}.building"
    try:
        os.write(lock_descriptor, str(os.getpid()).encode("ascii"))
        os.close(lock_descriptor)
        return _build_staging_cache(
            info, partial, destination, expected_bytes,
            progress_interval=progress_interval)
    finally:
        try:
            lock_path.unlink()
        except FileNotFoundError:
            pass


def _build_staging_cache(
    info: dict[str, Any],
    partial: Path,
    destination: Path,
    expected_bytes: int,
    *,
    progress_interval: int,
) -> tuple[Path, dict[str, Any]]:
    rows = info["rows"]
    tile_height, tile_width = info["spec"]["tile_shape"]
    count = len(rows)
    partial.mkdir(parents=True, exist_ok=True)
    image_path = partial / "images.npy"
    mask_path = partial / "masks.npy"
    progress_path = partial / "progress.json"
    if image_path.is_file() and mask_path.is_file():
        images = np.lib.format.open_memmap(image_path, mode="r+")
        masks = np.lib.format.open_memmap(mask_path, mode="r+")
        if (images.shape != (count, tile_height, tile_width)
                or masks.shape != (count, tile_height, tile_width, 4)):
            del images, masks
            image_path.unlink()
            mask_path.unlink()
            progress_path.unlink(missing_ok=True)
            images = np.lib.format.open_memmap(
                image_path, mode="w+", dtype=np.uint8,
                shape=(count, tile_height, tile_width))
            masks = np.lib.format.open_memmap(
                mask_path, mode="w+", dtype=np.uint8,
                shape=(count, tile_height, tile_width, 4))
    else:
        images = np.lib.format.open_memmap(
            image_path, mode="w+", dtype=np.uint8,
            shape=(count, tile_height, tile_width))
        masks = np.lib.format.open_memmap(
            mask_path, mode="w+", dtype=np.uint8,
            shape=(count, tile_height, tile_width, 4))
    state = {}
    if progress_path.is_file():
        try:
            state = json.loads(progress_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            state = {}
    start_index = 0
    if state.get("cache_key") == info["key"]:
        start_index = min(max(int(state.get("next_index", 0)), 0), count)
    entries = []
    if start_index:
        entries_path = partial / "entries.json"
        if entries_path.is_file():
            try:
                entries_document = json.loads(
                    entries_path.read_text(encoding="utf-8"))
                entries = entries_document.get("entries", [])
            except json.JSONDecodeError:
                entries = []
        if len(entries) < start_index:
            start_index = 0
            entries = []
    from src.transforms import apply_clahe

    last_image_id = None
    image = mask = None
    for index in range(start_index, count):
        row = rows[index]
        image_id = str(row["image_id"])
        if image_id != last_image_id:
            image_file = info["image_dir"] / image_id
            mask_file = info["mask_dir"] / f"{Path(image_id).stem}.png"
            image = cv2.imread(str(image_file), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise OSError(f"Could not decode cache source image: {image_file}")
            if info["spec"]["clahe_enabled"]:
                image = apply_clahe(image)
            mask = cv2.imread(str(mask_file), cv2.IMREAD_UNCHANGED)
            if mask is None or mask.ndim != 3 or mask.shape[2] != 4:
                raise ValueError(
                    f"Expected a readable four-channel mask at {mask_file}")
            mask = (mask > 0).astype(np.uint8)
            last_image_id = image_id
        image_tile = extract_rect_tile(
            image, int(row["y"]), int(row["x"]),
            (tile_height, tile_width), pad_value=0)
        mask_tile = extract_rect_tile(
            mask, int(row["y"]), int(row["x"]),
            (tile_height, tile_width), pad_value=0)
        images[index] = image_tile
        masks[index] = mask_tile
        entries.append(_tile_manifest_row(row, index, mask_tile))
        if (index + 1) % progress_interval == 0 or index + 1 == count:
            images.flush()
            masks.flush()
            _write_json_atomic(partial / "entries.json", {"entries": entries})
            _write_json_atomic(progress_path, {
                "cache_key": info["key"],
                "next_index": index + 1,
                "updated_at": time.time(),
            })
            print(f"Cached {index + 1}/{count} train/validation tiles", flush=True)
    images.flush()
    masks.flush()
    del images, masks
    entries_document = json.loads(
        (partial / "entries.json").read_text(encoding="utf-8"))
    manifest = {
        "state": "complete",
        "key": info["key"],
        "cache_version": CACHE_VERSION,
        "spec": info["spec"],
        "source_manifest": info["source_manifest"],
        "tile_count": count,
        "estimated_array_bytes": expected_bytes,
        "image_array": "images.npy",
        "mask_array": "masks.npy",
        "entries": entries_document["entries"],
        "train_selection_sha256": info["selections"]["train"]["image_ids_sha256"],
        "validation_selection_sha256": (
            info["selections"]["val"]["image_ids_sha256"]),
        "test_split_used": False,
    }
    _write_json_atomic(partial / "manifest.json", manifest)
    try:
        (partial / "entries.json").unlink()
        progress_path.unlink()
    except FileNotFoundError:
        pass
    if destination.exists():
        stale = destination.with_name(
            destination.name + f".stale_{int(time.time())}")
        os.replace(destination, stale)
    os.replace(partial, destination)
    return destination, {
        "state": "built",
        "cache_key": info["key"],
        "tile_count": count,
        "estimated_bytes": expected_bytes,
        "free_bytes": shutil.disk_usage(destination.parent).free,
    }
