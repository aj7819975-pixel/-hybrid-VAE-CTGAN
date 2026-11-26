"""SQLite-backed storage for server-owned pretrained evaluation bundles."""

from __future__ import annotations

import json
import sqlite3
import tempfile
from pathlib import Path
from typing import Any


class PretrainedStore:
    """Read catalog entries and assets from one portable SQLite database.

    Model libraries expect filesystem paths, so a selected bundle is unpacked to
    a private temporary cache only when it is used.  The cache is outside the
    project folder and is recreated when the application restarts.
    """

    def __init__(self, database_path: str | Path):
        self.database_path = Path(database_path).resolve()
        self._cache_root = Path(tempfile.mkdtemp(prefix="hybrid_pretrained_"))
        self._materialized: dict[str, dict[str, Path]] = {}

    @property
    def available(self) -> bool:
        return self.database_path.is_file()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        return connection

    def entries(self) -> list[dict[str, Any]]:
        if not self.available:
            return []
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT template_id, metadata_json FROM pretrained_bundles ORDER BY display_order"
            ).fetchall()
        entries = []
        for row in rows:
            entry = json.loads(row["metadata_json"])
            entry["id"] = row["template_id"]
            entries.append(entry)
        return entries

    def materialize(self, template_id: str) -> dict[str, Path]:
        """Return local paths for one bundle, unpacking it once per process."""
        if template_id in self._materialized:
            return self._materialized[template_id]
        if not self.available:
            raise FileNotFoundError(f"Pretrained database not found: {self.database_path}")

        target_root = self._cache_root / template_id
        target_root.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT asset_role, relative_path, content FROM pretrained_assets "
                "WHERE template_id = ? ORDER BY relative_path",
                (template_id,),
            ).fetchall()
        if not rows:
            raise LookupError(f"Pretrained bundle {template_id!r} is not in the database.")

        paths: dict[str, Path] = {}
        for row in rows:
            relative_path = Path(row["relative_path"])
            destination = target_root / relative_path
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(row["content"])
            if row["asset_role"] in {"training_data", "test_data"}:
                paths[row["asset_role"]] = destination
        paths["model_dir"] = target_root / "model"
        if not paths["model_dir"].is_dir() or "training_data" not in paths or "test_data" not in paths:
            raise RuntimeError(f"Pretrained bundle {template_id!r} is incomplete.")
        self._materialized[template_id] = paths
        return paths
