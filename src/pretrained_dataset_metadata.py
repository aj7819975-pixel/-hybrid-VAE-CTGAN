"""Reviewed descriptions and rural/urban context for catalog datasets."""

from __future__ import annotations

import json
from pathlib import Path


def load_pretrained_dataset_metadata(path: str | Path) -> dict[str, dict[str, str]]:
    """Index the reviewed dataset metadata by pretrained template ID."""
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    by_template: dict[str, dict[str, str]] = {}
    for dataset in document["datasets"]:
        metadata = {
            "description": dataset["description"],
            "rural_urban_classification": dataset["rural_urban_classification"],
            "rural_urban_basis": dataset["rural_urban_basis"],
        }
        for template_id in dataset["template_ids"]:
            if template_id in by_template and by_template[template_id] != metadata:
                raise ValueError(f"Conflicting metadata for pretrained template {template_id}")
            by_template[template_id] = metadata
    return by_template
