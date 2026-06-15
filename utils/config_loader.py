from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_yaml_config(file_path: str | Path) -> dict[str, Any]:
    path = Path(file_path)
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"YAML config at {path} must define a mapping at the top level.")
    return config


def resolve_project_path(project_root: str | Path, target_path: str | Path) -> Path:
    root = Path(project_root)
    path = Path(target_path)
    if path.is_absolute():
        return path
    return (root / path).resolve()
