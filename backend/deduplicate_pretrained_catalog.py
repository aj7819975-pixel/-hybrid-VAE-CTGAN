"""Remove repeated CS labels without deleting distinct pretrained bundles."""

from __future__ import annotations

import argparse
import collections
import json
import time
from pathlib import Path

import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.project_root.resolve()
    catalog_path = root / "pretrained_catalog.yaml"
    state_path = root / "batch_training_state.json"

    document = yaml.safe_load(catalog_path.read_text(encoding="utf-8"))
    entries = document["pretrained_catalog"]["datasets"]
    state = json.loads(state_path.read_text(encoding="utf-8"))["datasets"]
    name_counts = collections.Counter(str(entry.get("name", "")) for entry in entries)

    renamed = 0
    for entry in entries:
        source = str(state.get(str(entry.get("id")), {}).get("source", ""))
        entry["source_file"] = source
        name = str(entry.get("name", "")).strip()
        if name_counts[name] > 1:
            source_stem = Path(source).stem.replace("_", " ").strip()
            entry["name"] = f"{name} — {source_stem or entry.get('id', 'dataset')}"
            renamed += 1

    entries.sort(
        key=lambda entry: (
            str(entry.get("category", "")),
            str(entry.get("name", "")),
            str(entry.get("id", "")),
        )
    )
    remaining = [
        name
        for name, count in collections.Counter(
            str(entry.get("name", "")) for entry in entries
        ).items()
        if count > 1
    ]
    if remaining:
        raise RuntimeError(f"Duplicate display names remain: {remaining}")

    temporary = catalog_path.with_suffix(".yaml.tmp")
    temporary.write_text(
        yaml.safe_dump(document, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    for attempt in range(6):
        try:
            temporary.replace(catalog_path)
            break
        except PermissionError:
            if attempt == 5:
                catalog_path.write_text(
                    temporary.read_text(encoding="utf-8"), encoding="utf-8"
                )
                temporary.unlink(missing_ok=True)
                break
            time.sleep(0.25 * (attempt + 1))
    print(f"Catalog entries: {len(entries)}")
    print(f"Renamed duplicate labels: {renamed}")
    print("Remaining duplicate labels: 0")


if __name__ == "__main__":
    main()
