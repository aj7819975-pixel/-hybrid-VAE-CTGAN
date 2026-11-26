"""Prepare the fixed model, visible training rows, and private holdout."""

import argparse
import os
from pathlib import Path

try:
    from backend._project import PROJECT_ROOT
except ModuleNotFoundError:
    from _project import PROJECT_ROOT

import pandas as pd
import yaml

from backend.pretrained_config import load_project_config
from src.csv_reader import read_csv_safe
from src.data_preprocessor import clean_dataset
from src.hybrid_engine import HybridNeuralEngine
from src.reproducibility import get_config_seed, set_global_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-only",
        action="store_true",
        help="Refresh the deterministic training/holdout CSV files without retraining the model.",
    )
    parser.add_argument(
        "--template-id",
        help="Catalog template ID to prepare (defaults to the first enabled entry).",
    )
    args = parser.parse_args()
    project_root = PROJECT_ROOT
    config = load_project_config(project_root)

    catalog = config.get("pretrained_catalog", {})
    entries = catalog.get("datasets", []) if isinstance(catalog, dict) else catalog
    if not isinstance(entries, list) or not entries:
        entries = [config.get("pretrained_evaluation", {})]
    enabled_entries = [entry for entry in entries if entry.get("enabled", True)]
    deployment = next(
        (
            entry for entry in enabled_entries
            if args.template_id and str(entry.get("id")) == args.template_id
        ),
        enabled_entries[0] if not args.template_id and enabled_entries else None,
    )
    if deployment is None:
        raise RuntimeError("The requested pretrained catalog template is not configured.")
    model_dir = (
        project_root
        / deployment.get("model_dir", "pretrained_models/student_performance")
    ).resolve()
    training_path = (
        project_root
        / deployment.get(
            "training_data", "training_datasets/student_performance_train.csv"
        )
    ).resolve()
    test_path = (
        project_root
        / deployment.get("test_data", "test_datasets/student_performance_test.csv")
    ).resolve()
    raw_path = project_root / config["paths"]["raw_data"] / config["paths"].get("dataset_file", "dataset.csv")

    set_global_seed(get_config_seed(config))
    cleaned, _ = clean_dataset(read_csv_safe(raw_path), config)
    engine = HybridNeuralEngine(config, device=config.get("model", {}).get("hybrid_device", "auto"))
    training, validation, test, target = engine.training_validation_test_split(cleaned)
    if target is None:
        raise RuntimeError("A valid configured classification split could not be created.")

    configured_target = deployment.get("target_column")
    if configured_target and configured_target != target:
        raise RuntimeError(f"Configured target {configured_target!r} does not match selected target {target!r}.")

    training_path.parent.mkdir(parents=True, exist_ok=True)
    test_path.parent.mkdir(parents=True, exist_ok=True)
    training.to_csv(training_path, index=False)
    test.to_csv(test_path, index=False)
    print(f"Saved {len(training)} visible training rows to {training_path}")
    print(f"Saved {len(test)} private test rows to {test_path}")
    print(f"Target column: {target}")
    if args.data_only:
        return

    engine.fit(training, validation_df=validation)
    os.makedirs(model_dir, exist_ok=True)
    engine.save(str(model_dir))
    print(f"Saved pretrained model to {model_dir}")


if __name__ == "__main__":
    main()
