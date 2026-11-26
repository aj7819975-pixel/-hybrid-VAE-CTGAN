"""Resumable batch trainer for the pretrained dataset catalog.

Designed for Google Colab with ``--output-root`` pointing at Google Drive.
Every source CSV is sampled to at most ``--max-rows`` before cleaning. A valid
classification target and stratified 80/20 holdout are required; files that do
not meet those requirements are recorded instead of producing invalid TSTR
bundles.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_preprocessor import clean_dataset, is_blacklisted_target_column, PREFERRED_TARGET_KEYWORDS
from src.evaluator import evaluate_tstr
from src.hybrid_engine import HybridNeuralEngine
from src.reproducibility import get_config_seed, set_global_seed


REQUIRED_MODEL_FILES = {
    "config_state.yaml",
    "columns.pkl",
    "ctgan_model.pkl",
    "num_scaler.pkl",
    "vae_weights.pth",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    parser.add_argument("--max-rows", type=int, default=2000)
    parser.add_argument("--max-target-classes", type=int, default=12)
    parser.add_argument("--min-rows-per-class", type=int, default=15)
    parser.add_argument("--vae-epochs", type=int)
    parser.add_argument("--ctgan-epochs", type=int)
    parser.add_argument("--sample-multiplier", type=int, default=5)
    parser.add_argument("--max-datasets", type=int)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--skip-evaluation", action="store_true")
    return parser.parse_args()


def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    for attempt in range(6):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 5:
                # Google Drive Desktop and antivirus scanners may temporarily lock
                # the destination. A direct write is safer than losing progress.
                path.write_text(temporary.read_text(encoding="utf-8"), encoding="utf-8")
                temporary.unlink(missing_ok=True)
                return
            time.sleep(0.25 * (attempt + 1))


def slugify(value: str):
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return slug or "dataset"


def dataset_identity(path: Path, data_root: Path):
    relative = path.relative_to(data_root).as_posix()
    digest = hashlib.sha256(relative.encode("utf-8")).hexdigest()[:8]
    parent_name = path.parent.name if path.parent != data_root else path.stem
    dataset_id = f"{slugify(parent_name)[:48]}-{digest}"
    return relative, dataset_id, parent_name.replace("_", " ").strip()


def category_for(path: Path, data_root: Path):
    top = path.relative_to(data_root).parts[0].lower()
    if "agri" in top:
        return "agriculture"
    if "education" in top:
        return "education"
    if "medical" in top or "health" in top:
        return "healthcare"
    if "cyber" in top:
        return "cybersecurity"
    if "commerce" in top:
        return "ecommerce"
    if "loan" in top:
        return "finance"
    if "entertainment" in top:
        return "entertainment"
    if "government" in top or "legal" in top:
        return "government_legal"
    if "socioeconomic" in top or "world development" in top:
        return "socioeconomic"
    if "weather" in top or "environment" in top:
        return "weather_environment"
    return "other"


def sampled_csv(path: Path, max_rows: int, seed: int):
    """Uniformly sample rows using random priorities without loading huge CSVs."""
    last_error = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            rng = np.random.default_rng(seed)
            selected = []
            total_rows = 0
            for chunk in pd.read_csv(
                path,
                chunksize=10000,
                encoding=encoding,
                on_bad_lines="skip",
                low_memory=False,
            ):
                if chunk.empty:
                    continue
                total_rows += len(chunk)
                chunk = chunk.copy()
                chunk["__batch_sample_priority__"] = rng.random(len(chunk))
                selected.append(chunk.nsmallest(min(max_rows, len(chunk)), "__batch_sample_priority__"))
                if len(selected) >= 8:
                    combined = pd.concat(selected, ignore_index=True)
                    selected = [combined.nsmallest(max_rows, "__batch_sample_priority__")]
            if not selected:
                raise ValueError("CSV has no readable rows")
            sampled = pd.concat(selected, ignore_index=True).nsmallest(
                max_rows, "__batch_sample_priority__"
            )
            sampled = sampled.drop(columns="__batch_sample_priority__").reset_index(drop=True)
            return sampled, total_rows, encoding
        except (UnicodeDecodeError, pd.errors.ParserError) as error:
            last_error = error
    raise ValueError(f"CSV could not be parsed: {last_error}")


def validate_target(cleaned: pd.DataFrame, target: str | None, max_classes: int, min_rows_per_class: int = 15):
    if not target or target not in cleaned.columns:
        raise ValueError("no valid classification target was detected")
    if is_blacklisted_target_column(target):
        raise ValueError(f"target {target!r} is a non-target/metadata/date column")
    counts = cleaned[target].fillna("Missing").astype(str).value_counts()
    if not 2 <= len(counts) <= max_classes:
        raise ValueError(f"target {target!r} has {len(counts)} classes; expected 2-{max_classes}")
    if counts.min() < min_rows_per_class:
        raise ValueError(f"target {target!r} contains a class with fewer than {min_rows_per_class} rows (min: {counts.min()})")
    return counts


def semantic_target(df: pd.DataFrame, max_classes: int, min_rows_per_class: int = 15):
    """Prefer outcome-like fields with sufficient support per class before falling back."""
    candidates = []
    for column in df.columns:
        if is_blacklisted_target_column(column):
            continue
        normalized = re.sub(r"[^a-z0-9]", "", str(column).lower())
        matched_rank = None
        for index, key in enumerate(PREFERRED_TARGET_KEYWORDS):
            if key in normalized:
                matched_rank = index
                break
        counts = df[column].dropna().astype(str).value_counts()
        n_classes = len(counts)
        if 2 <= n_classes <= max_classes and counts.min() >= min_rows_per_class:
            if matched_rank is not None:
                candidates.append((matched_rank, n_classes, -df.columns.get_loc(column), column))
            elif df[column].dtype == object or str(df[column].dtype) == "category":
                candidates.append((100, n_classes, -df.columns.get_loc(column), column))
    if candidates:
        candidates.sort()
        return candidates[0][3]
    return None


def deployment_paths(output_root: Path, dataset_id: str):
    safe_id = dataset_id.replace("-", "_")
    return {
        "model": output_root / "pretrained_models" / safe_id,
        "training": output_root / "training_datasets" / f"{safe_id}_train.csv",
        "test": output_root / "test_datasets" / f"{safe_id}_test.csv",
        "results": output_root / "results" / "pretrained" / safe_id,
    }


def completed_bundle(paths):
    if not paths["model"].is_dir() or not paths["training"].is_file() or not paths["test"].is_file():
        return False
    names = {path.name for path in paths["model"].iterdir() if path.is_file()}
    return REQUIRED_MODEL_FILES.issubset(names)


def write_catalog(output_root: Path, entries, base_config):
    name_counts = pd.Series([str(entry.get("name", "")) for entry in entries]).value_counts()
    for entry in entries:
        name = str(entry.get("name", "")).strip() or str(entry.get("id", "Dataset"))
        if int(name_counts.get(name, 0)) > 1:
            source_stem = Path(str(entry.get("source_file", ""))).stem.replace("_", " ").strip()
            entry["name"] = f"{name} — {source_stem or entry.get('id', 'dataset')}"
    entries = sorted(entries, key=lambda item: (item["category"], item["name"], item["id"]))
    catalog = {"pretrained_catalog": {"datasets": entries}}
    (output_root / "pretrained_catalog.yaml").write_text(
        yaml.safe_dump(catalog, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )


def relative_output(path: Path, output_root: Path):
    return path.relative_to(output_root).as_posix()


def train_one(path, data_root, output_root, base_config, args, working_root):
    relative, dataset_id, display_name = dataset_identity(path, data_root)
    paths = deployment_paths(output_root, dataset_id)
    seed = int(base_config.get("model", {}).get("random_seed", 42))
    raw, source_rows, encoding = sampled_csv(path, args.max_rows, seed)

    run_config = copy.deepcopy(base_config)
    run_config.setdefault("model", {}).pop("target_column", None)
    run_config["model"].pop("tstr_target_column", None)
    run_config["model"]["max_target_classes"] = int(args.max_target_classes)
    if args.vae_epochs is not None:
        run_config["model"]["hybrid_vae_epochs"] = int(args.vae_epochs)
    if args.ctgan_epochs is not None:
        run_config["model"]["hybrid_ctgan_epochs"] = int(args.ctgan_epochs)

    min_rows_per_class = int(getattr(args, "min_rows_per_class", 15))
    run_config["model"]["min_rows_per_class"] = min_rows_per_class
    detected_target = semantic_target(raw, int(args.max_target_classes), min_rows_per_class)
    if detected_target:
        run_config["model"]["target_column"] = detected_target
    set_global_seed(get_config_seed(run_config))
    cleaned, cleaning_report = clean_dataset(raw, run_config)
    target = cleaning_report.get("target_column")
    validate_target(cleaned, target, int(run_config["model"].get("max_target_classes", 12)), min_rows_per_class)
    if len(cleaned) < 20:
        raise ValueError("fewer than 20 cleaned rows remain")

    run_config["model"]["target_column"] = target
    device = run_config["model"].get("hybrid_device", "auto")
    engine = HybridNeuralEngine(run_config, device=device)
    training_df, validation_df, test_df, selected_target = engine.training_validation_test_split(cleaned)
    if selected_target != target:
        raise ValueError("a valid 70/15/15 split could not be created")
    if len(training_df) < 400:
        raise ValueError("fewer than 400 training rows remain")

    preflight = {
        "id": dataset_id,
        "source": relative,
        "name": display_name,
        "category": category_for(path, data_root),
        "source_rows": int(source_rows),
        "sampled_rows": int(len(raw)),
        "cleaned_rows": int(len(cleaned)),
        "columns": int(len(cleaned.columns)),
        "target_column": target,
        "target_detection": "semantic" if detected_target == target else "automatic_fallback",
        "target_classes": int(cleaned[target].nunique(dropna=False)),
        "encoding": encoding,
    }
    if args.preflight_only:
        return preflight, None

    work = working_root / dataset_id
    if work.exists():
        shutil.rmtree(work)
    local_model = work / "model"
    local_results = work / "results"
    local_model.mkdir(parents=True)
    local_results.mkdir(parents=True)

    started = time.perf_counter()
    engine.fit(training_df, validation_df=validation_df)
    training_seconds = time.perf_counter() - started
    engine.save(str(local_model))
    pd.DataFrame(engine.history).to_csv(local_model / "training_history.csv", index=False)
    missing = REQUIRED_MODEL_FILES - {item.name for item in local_model.iterdir() if item.is_file()}
    if missing:
        raise RuntimeError(f"model save is incomplete: {sorted(missing)}")

    evaluation_metrics = {}
    if not args.skip_evaluation:
        verifier = HybridNeuralEngine(run_config, device=device)
        verifier.load(str(local_model))
        synthetic = verifier.generate(max(1, len(test_df) * args.sample_multiplier))
        categoricals = [
            column for column in cleaned.select_dtypes(exclude=[np.number]).columns
            if column != target
        ]
        evaluation = evaluate_tstr(
            test_df,
            synthetic,
            target_column=target,
            categoricals=categoricals,
            training_reference_df=training_df,
        )
        evaluation.to_csv(local_results / "evaluation_report.csv", index=False)
        evaluation_metrics = {
            str(metric): float(score)
            for metric, score in zip(evaluation["Metric"], evaluation["Score"])
        }

    summary = {
        **preflight,
        "training_rows": int(len(training_df)),
        "validation_rows": int(len(validation_df)),
        "hidden_test_rows": int(len(test_df)),
        "training_seconds": round(float(training_seconds), 3),
        "device": engine.device_name,
        "metrics": evaluation_metrics,
    }
    (local_results / "training_run_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    for key in ("model", "results"):
        paths[key].parent.mkdir(parents=True, exist_ok=True)
        if paths[key].exists():
            shutil.rmtree(paths[key])
    shutil.copytree(local_model, paths["model"])
    shutil.copytree(local_results, paths["results"])
    paths["training"].parent.mkdir(parents=True, exist_ok=True)
    paths["test"].parent.mkdir(parents=True, exist_ok=True)
    training_df.to_csv(paths["training"], index=False)
    test_df.to_csv(paths["test"], index=False)

    entry = {
        "enabled": True,
        "id": dataset_id,
        "name": display_name,
        "source_file": relative,
        "category": preflight["category"],
        "model_dir": relative_output(paths["model"], output_root),
        "training_data": relative_output(paths["training"], output_root),
        "test_data": relative_output(paths["test"], output_root),
        "target_columns": [target],
        "target_column": target,
        "synthetic_sample_count": None,
        "synthetic_sample_multiplier": int(args.sample_multiplier),
    }
    return summary, entry


def main():
    args = parse_args()
    data_root = args.data_root.resolve()
    output_root = args.output_root.resolve()
    if not data_root.is_dir():
        raise FileNotFoundError(data_root)
    if args.max_rows < 20 or args.max_rows > 2000:
        raise ValueError("--max-rows must be between 20 and 2000")
    output_root.mkdir(parents=True, exist_ok=True)
    with args.config.open("r", encoding="utf-8") as stream:
        base_config = yaml.safe_load(stream)

    csv_files = sorted(
        (path for path in data_root.rglob("*.csv") if path.name != "dataset_pack_manifest.csv"),
        key=lambda item: item.as_posix().lower(),
    )
    if args.max_datasets is not None:
        csv_files = csv_files[: max(0, args.max_datasets)]
    print(f"Discovered {len(csv_files)} CSV files under {data_root}")
    print(f"Outputs will be checkpointed to {output_root}")

    state_path = output_root / "batch_training_state.json"
    if state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
    else:
        state = {"version": 1, "datasets": {}}
    catalog_path = output_root / "pretrained_catalog.yaml"
    if catalog_path.is_file():
        loaded = yaml.safe_load(catalog_path.read_text(encoding="utf-8")) or {}
        entries = loaded.get("pretrained_catalog", {}).get("datasets", [])
    else:
        entries = []
    entry_by_id = {entry["id"]: entry for entry in entries if isinstance(entry, dict) and entry.get("id")}
    working_root = Path("/content/batch_pretrained_work") if Path("/content").is_dir() else output_root / ".batch_work"
    working_root.mkdir(parents=True, exist_ok=True)

    for index, path in enumerate(csv_files, start=1):
        relative, dataset_id, _ = dataset_identity(path, data_root)
        previous = state["datasets"].get(dataset_id, {})
        if args.preflight_only and previous.get("status") == "preflight_ready":
            print(f"[{index}/{len(csv_files)}] RESUME skip preflight-ready: {relative}")
            continue
        if previous.get("status") == "completed" and completed_bundle(deployment_paths(output_root, dataset_id)):
            print(f"[{index}/{len(csv_files)}] RESUME skip completed: {relative}")
            continue
        if previous.get("status") in {"failed", "skipped"} and not args.retry_failed:
            print(f"[{index}/{len(csv_files)}] RESUME skip previous {previous['status']}: {relative}")
            continue

        print(f"\n[{index}/{len(csv_files)}] Processing: {relative}")
        state["datasets"][dataset_id] = {"status": "running", "source": relative, "started_at": time.time()}
        atomic_json(state_path, state)
        try:
            summary, entry = train_one(
                path, data_root, output_root, base_config, args, working_root
            )
            status = "preflight_ready" if args.preflight_only else "completed"
            state["datasets"][dataset_id] = {"status": status, **summary, "finished_at": time.time()}
            if entry:
                entry_by_id[dataset_id] = entry
                write_catalog(output_root, list(entry_by_id.values()), base_config)
            print(f"{status.upper()}: target={summary['target_column']!r}, rows={summary['cleaned_rows']}")
        except ValueError as error:
            state["datasets"][dataset_id] = {
                "status": "skipped",
                "source": relative,
                "reason": str(error),
                "finished_at": time.time(),
            }
            print(f"SKIPPED: {error}")
        except Exception as error:
            state["datasets"][dataset_id] = {
                "status": "failed",
                "source": relative,
                "reason": str(error),
                "traceback": traceback.format_exc(limit=8),
                "finished_at": time.time(),
            }
            print(f"FAILED: {error}")
        finally:
            atomic_json(state_path, state)
            rows = [
                {"dataset_id": key, **value}
                for key, value in state["datasets"].items()
            ]
            pd.DataFrame(rows).to_csv(output_root / "batch_training_status.csv", index=False)

    write_catalog(output_root, list(entry_by_id.values()), base_config)
    counts = pd.Series(
        [item.get("status", "unknown") for item in state["datasets"].values()]
    ).value_counts().to_dict()
    print("\nBATCH FINISHED", counts)
    print("Catalog:", output_root / "pretrained_catalog.yaml")
    print("Status report:", output_root / "batch_training_status.csv")


if __name__ == "__main__":
    main()
