"""Durable, process-safe storage for public synthetic-data jobs."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import tempfile
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


ACTIVE_STATUSES = ("queued", "running")
TERMINAL_STATUSES = ("completed", "failed")


class QueueLimitError(RuntimeError):
    """Raised when a public queue or per-session limit has been reached."""


class JobStore:
    """A small SQLite queue with a renewable single-worker lease.

    SQLite transactions make claiming safe when several web-server processes
    share the same local persistent disk. The worker lease ensures that only
    one GPU-heavy training job runs at a time and allows interrupted jobs to
    return to the queue after the lease expires.
    """

    def __init__(self, root: str | os.PathLike[str], lease_seconds: int = 120):
        self.root = Path(root).resolve()
        self.jobs_root = self.root / "jobs"
        self.database_path = self.root / "queue.sqlite3"
        self.lease_seconds = max(30, int(lease_seconds))
        self.jobs_root.mkdir(parents=True, exist_ok=True)
        self._initialize()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(
            self.database_path,
            timeout=30,
            isolation_level=None,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 30000")
        connection.execute("PRAGMA journal_mode = WAL")
        connection.execute("PRAGMA synchronous = NORMAL")
        try:
            yield connection
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    owner_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    original_filename TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    started_at REAL,
                    completed_at REAL,
                    worker_id TEXT,
                    lease_expires_at REAL,
                    error TEXT,
                    dataset_stats_json TEXT NOT NULL DEFAULT '{}',
                    validation_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE INDEX IF NOT EXISTS idx_jobs_status_created
                    ON jobs(status, created_at);
                CREATE INDEX IF NOT EXISTS idx_jobs_owner_created
                    ON jobs(owner_id, created_at);
                """
            )

    @staticmethod
    def new_job_id() -> str:
        return uuid.uuid4().hex

    def paths(self, job_id: str) -> dict[str, str]:
        # Only internally generated hexadecimal UUIDs are accepted as paths.
        if len(job_id) != 32 or any(char not in "0123456789abcdef" for char in job_id):
            raise ValueError("Invalid job identifier")
        job_dir = (self.jobs_root / job_id).resolve()
        if job_dir.parent != self.jobs_root:
            raise ValueError("Invalid job path")
        return {
            "job_dir": str(job_dir),
            "input_path": str(job_dir / "input.csv"),
            "synthetic_folder": str(job_dir / "synthetic"),
            "results_folder": str(job_dir / "results"),
            "models_folder": str(job_dir / "models"),
            "state_path": str(job_dir / "state.json"),
        }

    def prepare_job_directories(self, job_id: str) -> dict[str, str]:
        paths = self.paths(job_id)
        for key in ("job_dir", "synthetic_folder", "results_folder", "models_folder"):
            Path(paths[key]).mkdir(parents=True, exist_ok=True)
        return paths

    def discard_unqueued_job(self, job_id: str) -> None:
        """Remove a newly prepared folder that never entered the queue."""
        paths = self.paths(job_id)
        job_dir = Path(paths["job_dir"])
        if job_dir.exists() and job_dir.parent == self.jobs_root:
            shutil.rmtree(job_dir)

    def enqueue(
        self,
        *,
        job_id: str,
        owner_id: str,
        original_filename: str,
        dataset_stats: dict[str, Any],
        validation: dict[str, Any],
        max_outstanding_per_owner: int,
        max_total_outstanding: int,
        max_submissions_per_hour: int,
    ) -> dict[str, Any]:
        now = time.time()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                owner_outstanding = connection.execute(
                    "SELECT COUNT(*) FROM jobs WHERE owner_id = ? AND status IN ('queued', 'running')",
                    (owner_id,),
                ).fetchone()[0]
                if owner_outstanding >= max(1, max_outstanding_per_owner):
                    raise QueueLimitError(
                        "You already have the maximum number of waiting or running jobs."
                    )

                total_outstanding = connection.execute(
                    "SELECT COUNT(*) FROM jobs WHERE status IN ('queued', 'running')"
                ).fetchone()[0]
                if total_outstanding >= max(1, max_total_outstanding):
                    raise QueueLimitError("The generation queue is currently full. Please try again later.")

                recent_submissions = connection.execute(
                    "SELECT COUNT(*) FROM jobs WHERE owner_id = ? AND created_at >= ?",
                    (owner_id, now - 3600),
                ).fetchone()[0]
                if recent_submissions >= max(1, max_submissions_per_hour):
                    raise QueueLimitError("Your hourly generation limit has been reached.")

                connection.execute(
                    """
                    INSERT INTO jobs (
                        id, owner_id, status, original_filename, created_at, updated_at,
                        dataset_stats_json, validation_json
                    ) VALUES (?, ?, 'queued', ?, ?, ?, ?, ?)
                    """,
                    (
                        job_id,
                        owner_id,
                        original_filename,
                        now,
                        now,
                        json.dumps(dataset_stats),
                        json.dumps(validation),
                    ),
                )
                connection.execute("COMMIT")
            except Exception:
                connection.execute("ROLLBACK")
                raise
        return self.get(job_id)

    @staticmethod
    def _decode(row: sqlite3.Row | None) -> dict[str, Any] | None:
        if row is None:
            return None
        job = dict(row)
        job["dataset_stats"] = json.loads(job.pop("dataset_stats_json") or "{}")
        job["validation"] = json.loads(job.pop("validation_json") or "{}")
        return job

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return self._decode(row)

    def get_owned(self, job_id: str, owner_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM jobs WHERE id = ? AND owner_id = ?",
                (job_id, owner_id),
            ).fetchone()
        return self._decode(row)

    def queue_position(self, job_id: str) -> int | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT status, created_at FROM jobs WHERE id = ?", (job_id,)
            ).fetchone()
            if row is None or row["status"] != "queued":
                return None
            return int(
                connection.execute(
                    """
                    SELECT COUNT(*) FROM jobs
                    WHERE status = 'queued' AND (created_at < ? OR (created_at = ? AND id <= ?))
                    """,
                    (row["created_at"], row["created_at"], job_id),
                ).fetchone()[0]
            )

    def has_running_job(self) -> bool:
        now = time.time()
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT 1 FROM jobs
                WHERE status = 'running' AND lease_expires_at >= ? LIMIT 1
                """,
                (now,),
            ).fetchone()
        return row is not None

    def claim_next(self, worker_id: str) -> dict[str, Any] | None:
        now = time.time()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                # A crashed worker's isolated job is safe to retry after its lease expires.
                connection.execute(
                    """
                    UPDATE jobs
                    SET status = 'queued', worker_id = NULL, lease_expires_at = NULL,
                        started_at = NULL, updated_at = ?,
                        error = 'The previous worker stopped; this job was safely returned to the queue.'
                    WHERE status = 'running' AND lease_expires_at < ?
                    """,
                    (now, now),
                )
                active = connection.execute(
                    "SELECT 1 FROM jobs WHERE status = 'running' AND lease_expires_at >= ? LIMIT 1",
                    (now,),
                ).fetchone()
                if active:
                    connection.execute("COMMIT")
                    return None

                row = connection.execute(
                    "SELECT * FROM jobs WHERE status = 'queued' ORDER BY created_at, id LIMIT 1"
                ).fetchone()
                if row is None:
                    connection.execute("COMMIT")
                    return None

                connection.execute(
                    """
                    UPDATE jobs
                    SET status = 'running', worker_id = ?, started_at = ?, updated_at = ?,
                        lease_expires_at = ?, error = NULL
                    WHERE id = ? AND status = 'queued'
                    """,
                    (worker_id, now, now, now + self.lease_seconds, row["id"]),
                )
                claimed = connection.execute(
                    "SELECT * FROM jobs WHERE id = ?", (row["id"],)
                ).fetchone()
                connection.execute("COMMIT")
            except Exception:
                connection.execute("ROLLBACK")
                raise
        return self._decode(claimed)

    def heartbeat(self, job_id: str, worker_id: str) -> bool:
        now = time.time()
        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE jobs SET lease_expires_at = ?, updated_at = ?
                WHERE id = ? AND worker_id = ? AND status = 'running'
                """,
                (now + self.lease_seconds, now, job_id, worker_id),
            )
        return cursor.rowcount == 1

    def finish(self, job_id: str, worker_id: str, status: str, error: str | None = None) -> bool:
        if status not in TERMINAL_STATUSES:
            raise ValueError("A job can only finish as completed or failed")
        now = time.time()
        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE jobs
                SET status = ?, error = ?, completed_at = ?, updated_at = ?,
                    lease_expires_at = NULL
                WHERE id = ? AND worker_id = ? AND status = 'running'
                """,
                (status, error, now, now, job_id, worker_id),
            )
        return cursor.rowcount == 1

    def write_state(self, job_id: str, state: dict[str, Any]) -> None:
        state_path = Path(self.paths(job_id)["state_path"])
        state_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=state_path.parent,
                prefix="state-",
                suffix=".tmp",
                delete=False,
            ) as temporary:
                json.dump(state, temporary, indent=2)
                temporary_path = temporary.name
            # On Windows, os.replace() can raise PermissionError (WinError 5)
            # when a concurrent reader still has the destination file open.
            # Retry with exponential back-off to ride out the transient lock.
            _max_retries = 10
            _delay = 0.01  # seconds
            for _attempt in range(_max_retries):
                try:
                    os.replace(temporary_path, state_path)
                    temporary_path = None  # success — don't delete in finally
                    break
                except PermissionError:
                    if _attempt == _max_retries - 1:
                        raise
                    time.sleep(_delay)
                    _delay = min(_delay * 2, 0.5)
        finally:
            if temporary_path and os.path.exists(temporary_path):
                os.unlink(temporary_path)

    def read_state(self, job_id: str) -> dict[str, Any]:
        state_path = Path(self.paths(job_id)["state_path"])
        if not state_path.exists():
            return {}
        try:
            with state_path.open("r", encoding="utf-8") as state_file:
                value = json.load(state_file)
            return value if isinstance(value, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def purge_expired(self, retention_seconds: int) -> int:
        """Delete only terminal job folders contained by this store's jobs root."""
        cutoff = time.time() - max(3600, int(retention_seconds))
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT id FROM jobs
                WHERE status IN ('completed', 'failed') AND completed_at < ?
                """,
                (cutoff,),
            ).fetchall()
            job_ids = [row["id"] for row in rows]
            for job_id in job_ids:
                job_dir = Path(self.paths(job_id)["job_dir"])
                if job_dir.exists() and job_dir.parent == self.jobs_root:
                    shutil.rmtree(job_dir)
            if job_ids:
                placeholders = ",".join("?" for _ in job_ids)
                connection.execute(f"DELETE FROM jobs WHERE id IN ({placeholders})", job_ids)
        return len(job_ids)
