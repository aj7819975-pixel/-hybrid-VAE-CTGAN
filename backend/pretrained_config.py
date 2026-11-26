"""Load the main system settings and the separate pretrained catalog."""

from __future__ import annotations

import os
from pathlib import Path

import yaml


def pretrained_catalog_path(project_root: Path) -> Path:
    configured = os.environ.get("PRETRAINED_CATALOG_PATH", "pretrained_catalog.yaml")
    path = Path(configured)
    return (path if path.is_absolute() else project_root / path).resolve()


def load_project_config(project_root: Path) -> dict:
    """Return config.yaml merged with the independent pretrained catalog."""
    project_root = Path(project_root).resolve()
    with (project_root / "config.yaml").open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream) or {}
    if not isinstance(config, dict):
        raise ValueError("config.yaml must contain a YAML mapping.")

    catalog_path = pretrained_catalog_path(project_root)
    if not catalog_path.is_file():
        return config

    with catalog_path.open("r", encoding="utf-8") as stream:
        document = yaml.safe_load(stream) or {}
    if not isinstance(document, dict):
        raise ValueError(f"{catalog_path.name} must contain a YAML mapping.")

    catalog = document.get("pretrained_catalog", document)
    if isinstance(catalog, list):
        catalog = {"datasets": catalog}
    if not isinstance(catalog, dict) or not isinstance(catalog.get("datasets", []), list):
        raise ValueError(
            f"{catalog_path.name} must contain pretrained_catalog.datasets as a list."
        )
    config["pretrained_catalog"] = catalog
    return config
