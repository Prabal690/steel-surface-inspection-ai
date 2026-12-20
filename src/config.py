"""Project paths + config loading (config.yaml at the repo root)."""

from __future__ import annotations

from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Default locations (override in config.yaml / CLI flags).
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def load_config(path: str | Path = "config.yaml") -> dict:
    """Load a YAML config, resolving a relative path against PROJECT_ROOT."""
    cfg_path = Path(path)
    if not cfg_path.is_absolute():
        candidate = PROJECT_ROOT / cfg_path
        cfg_path = candidate if candidate.exists() else cfg_path
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def get_cfg(config: dict, section: str, key: str, default=None):
    return config.get(section, {}).get(key, default)


def resolve_path(path: str | Path, base: Path = PROJECT_ROOT) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (base / p)
