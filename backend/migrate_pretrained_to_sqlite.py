"""Move the pretrained catalog's model and data assets into one SQLite file."""

from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.pretrained_config import load_project_config


def project_path(root: Path, value: str) -> Path:
    path = Path(value)
    return (path if path.is_absolute() else root / path).resolve()


def migrate(root: Path, database: Path, remove_source: bool = False) -> tuple[int, int]:
    config = load_project_config(root)
    entries = config.get("pretrained_catalog", {}).get("datasets", [])
    if not entries:
        raise RuntimeError("No pretrained_catalog.datasets entries were found.")
    if database.exists():
        raise FileExistsError(f"Database already exists: {database}")

    source_roots = [root / "pretrained_models", root / "training_datasets", root / "test_datasets"]
    connection = sqlite3.connect(database)
    try:
        connection.executescript(
            """
            PRAGMA journal_mode = DELETE;
            CREATE TABLE pretrained_bundles (
                template_id TEXT PRIMARY KEY,
                display_order INTEGER NOT NULL,
                metadata_json TEXT NOT NULL
            );
            CREATE TABLE pretrained_assets (
                template_id TEXT NOT NULL REFERENCES pretrained_bundles(template_id),
                asset_role TEXT NOT NULL,
                relative_path TEXT NOT NULL,
                content BLOB NOT NULL,
                PRIMARY KEY (template_id, relative_path)
            );
            """
        )
        asset_count = 0
        for index, entry in enumerate(entries):
            template_id = str(entry["id"])
            model_dir = project_path(root, entry["model_dir"])
            training_path = project_path(root, entry["training_data"])
            test_path = project_path(root, entry["test_data"])
            if not model_dir.is_dir() or not training_path.is_file() or not test_path.is_file():
                raise FileNotFoundError(f"Bundle {template_id!r} has missing source assets.")
            connection.execute(
                "INSERT INTO pretrained_bundles VALUES (?, ?, ?)",
                (template_id, index, json.dumps(entry, ensure_ascii=False)),
            )
            assets = [("training_data", training_path, Path("training.csv")), ("test_data", test_path, Path("test.csv"))]
            assets.extend(("model", file, Path("model") / file.relative_to(model_dir)) for file in model_dir.rglob("*") if file.is_file())
            for role, source, relative_path in assets:
                connection.execute(
                    "INSERT INTO pretrained_assets VALUES (?, ?, ?, ?)",
                    (template_id, role, relative_path.as_posix(), source.read_bytes()),
                )
                asset_count += 1
        connection.commit()
    except Exception:
        connection.close()
        database.unlink(missing_ok=True)
        raise
    connection.close()

    with sqlite3.connect(database) as check:
        bundles, assets = check.execute("SELECT COUNT(*), (SELECT COUNT(*) FROM pretrained_assets) FROM pretrained_bundles").fetchone()
    if bundles != len(entries) or assets != asset_count:
        raise RuntimeError("Database validation failed; source folders were left untouched.")
    if remove_source:
        for source_root in source_roots:
            if source_root.is_dir():
                shutil.rmtree(source_root)
    return bundles, asset_count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", default="pretrained_store.sqlite3")
    parser.add_argument("--remove-source", action="store_true", help="Remove source asset folders after validation.")
    args = parser.parse_args()
    root = PROJECT_ROOT
    bundles, assets = migrate(root, root / args.database, args.remove_source)
    print(f"Stored {bundles} bundles and {assets} assets in {args.database}.")


if __name__ == "__main__":
    main()
