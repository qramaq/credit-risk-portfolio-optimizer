"""Loader and validator for metadata/data_catalog.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CATALOG_PATH = Path(__file__).resolve().parent / "data_catalog.yaml"


def resolve_project_path(rel_path: str | Path) -> Path:
    """Resolve a path relative to the project root directory."""
    path = Path(rel_path)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def load_catalog(path: str | Path | None = None) -> dict[str, Any]:
    """Load and validate the central metadata data catalog YAML."""
    catalog_path = resolve_project_path(path) if path else DEFAULT_CATALOG_PATH
    if not catalog_path.exists():
        raise FileNotFoundError(f"Data catalog not found: {catalog_path}")

    with catalog_path.open("r", encoding="utf-8") as handle:
        catalog = yaml.safe_load(handle)

    required_sections = {
        "project",
        "datasets",
        "security",
        "features",
        "data_quality",
        "modeling",
        "economics",
        "optimization",
    }
    missing = required_sections - set(catalog.keys())
    if missing:
        raise ValueError(f"Missing required sections in data_catalog.yaml: {sorted(missing)}")

    return catalog
