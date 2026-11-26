"""Create privacy-preserving-size Colab copies of every source CSV.

Original files are never changed. Each output contains at most 2,000 uniformly
sampled rows and keeps the original relative folder structure.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--max-rows", type=int, default=2000)
    return parser.parse_args()


def sample_csv(path: Path, max_rows: int, seed: int):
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
                chunk["__sample_priority__"] = rng.random(len(chunk))
                selected.append(chunk.nsmallest(min(max_rows, len(chunk)), "__sample_priority__"))
                if len(selected) >= 8:
                    combined = pd.concat(selected, ignore_index=True)
                    selected = [combined.nsmallest(max_rows, "__sample_priority__")]
            if not selected:
                raise ValueError("no readable rows")
            sampled = pd.concat(selected, ignore_index=True).nsmallest(max_rows, "__sample_priority__")
            sampled = sampled.drop(columns="__sample_priority__").reset_index(drop=True)
            return sampled, total_rows, encoding
        except (UnicodeDecodeError, pd.errors.ParserError, ValueError) as error:
            last_error = error
    raise ValueError(f"could not parse CSV: {last_error}")


def main():
    args = parse_args()
    source = args.source.resolve()
    destination = args.destination.resolve()
    if not source.is_dir():
        raise FileNotFoundError(source)
    if args.max_rows < 20 or args.max_rows > 2000:
        raise ValueError("--max-rows must be between 20 and 2000")
    destination.mkdir(parents=True, exist_ok=True)

    source_files = sorted(source.rglob("*.csv"), key=lambda item: item.as_posix().lower())
    records = []
    for index, path in enumerate(source_files, start=1):
        relative = path.relative_to(source)
        output = destination / relative
        seed = int(hashlib.sha256(relative.as_posix().encode("utf-8")).hexdigest()[:8], 16)
        print(f"[{index}/{len(source_files)}] {relative}", flush=True)
        try:
            sampled, source_rows, encoding = sample_csv(path, args.max_rows, seed)
            output.parent.mkdir(parents=True, exist_ok=True)
            sampled.to_csv(output, index=False)
            records.append(
                {
                    "source": relative.as_posix(),
                    "status": "ready",
                    "source_rows": int(source_rows),
                    "packaged_rows": int(len(sampled)),
                    "columns": int(len(sampled.columns)),
                    "encoding": encoding,
                    "reason": "",
                }
            )
        except Exception as error:
            records.append(
                {
                    "source": relative.as_posix(),
                    "status": "failed",
                    "source_rows": None,
                    "packaged_rows": None,
                    "columns": None,
                    "encoding": None,
                    "reason": str(error),
                }
            )
            print(f"FAILED: {error}", flush=True)

    manifest = pd.DataFrame(records)
    manifest.to_csv(destination / "dataset_pack_manifest.csv", index=False)
    print("\nPack status:")
    print(manifest["status"].value_counts(dropna=False).to_string())
    print("Packaged rows maximum:", manifest["packaged_rows"].max())
    print("Manifest:", destination / "dataset_pack_manifest.csv")


if __name__ == "__main__":
    main()
