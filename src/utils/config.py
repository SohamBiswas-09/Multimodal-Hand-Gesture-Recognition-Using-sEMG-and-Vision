"""YAML configuration loading and path resolution helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_yaml(path: str | Path) -> Dict[str, Any]:
    """Load a YAML file and return a dictionary."""
    file_path = Path(path)
    if not file_path.is_absolute():
        file_path = PROJECT_ROOT / file_path
    if not file_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {file_path}")
    with file_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in YAML file: {file_path}")
    return data


def load_config(config_path: str | Path = "configs/config.yaml") -> Dict[str, Any]:
    """Load the main project configuration."""
    return load_yaml(config_path)


def load_experiments_config(
    experiments_path: str | Path = "configs/experiments.yaml",
) -> Dict[str, Any]:
    """Load the experimental suite configuration."""
    return load_yaml(experiments_path)


def resolve_path(relative_or_abs: str | Path) -> Path:
    """Resolve a path relative to the repository root."""
    p = Path(relative_or_abs)
    return p if p.is_absolute() else PROJECT_ROOT / p
