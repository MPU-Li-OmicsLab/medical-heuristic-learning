"""Scheduling, artifact checks and result-table updates for experiment runners."""

from __future__ import annotations

import argparse
import csv
import errno
import hashlib
import json
import os
import time
import traceback
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from multiprocessing import get_context
from multiprocessing.sharedctypes import Synchronized
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from uuid import uuid4

from hl.config import DEFAULT_METRIC_PRIORITY


MHL_ITERATIONS = 15
METRIC_COLUMNS = DEFAULT_METRIC_PRIORITY
CONFUSION_COLUMNS = ("TP", "FP", "FN", "TN")
_task_progress: ContextVar[tuple[Synchronized, int] | None] = ContextVar("task_progress", default=None)


def add_seed_options(parser: argparse.ArgumentParser, defaults: tuple[int, ...]) -> None:
    parser.add_argument("--seeds", nargs="+", type=int, default=defaults)
    parser.add_argument("--seed", type=int, help="Run a single seed instead of --seeds")


def selected_seeds(args: argparse.Namespace) -> tuple[int, ...]:
    return (args.seed,) if args.seed is not None else tuple(dict.fromkeys(args.seeds))


def add_output_options(parser: argparse.ArgumentParser, output_root: Path) -> None:
    parser.add_argument("--output-root", type=Path, default=output_root)
    parser.add_argument("--rerun-existing", action="store_true", help="Retrain the selected tasks")
    parser.add_argument("--resume", action="store_true", help="Compatibility flag; completed tasks are reused by default")
    parser.add_argument("--retry-errors", action="store_true", help="Compatibility flag; failed tasks are retried by default")


def _init_task_progress(completed: Synchronized, total: int) -> None:
    _task_progress.set((completed, total))


def _log_task(message: str, *, finished: bool = False) -> None:
    progress = _task_progress.get()
    if progress is None:
        print(f"[experiment] {message}", flush=True)
        return
    completed, total = progress
    with completed.get_lock():
        if finished:
            completed.value += 1
        print(f"[experiment] {message} progress={completed.value}/{total}", flush=True)


def run_jobs(jobs: Iterable[Callable[[], Any]], workers: int, *, tasks_per_job: int = 1) -> Iterator[Any]:
    """Run a batch and share a progress count for its TaskArtifacts.run calls."""
    if workers < 1:
        raise ValueError("--workers must be positive")
    jobs = list(jobs)
    if not jobs:
        return
    # Spawn avoids inheriting CUDA and numerical-library state from the caller.
    context = get_context("spawn")
    completed = context.Value("q", 0)
    total = len(jobs) * tasks_per_job
    if workers == 1 or len(jobs) <= 1:
        for job in jobs:
            token = _task_progress.set((completed, total))
            try:
                result = job()
            finally:
                _task_progress.reset(token)
            yield result
        return
    with ProcessPoolExecutor(
        max_workers=min(workers, len(jobs)), mp_context=context,
        initializer=_init_task_progress, initargs=(completed, total),
    ) as executor:
        for future in as_completed([executor.submit(job) for job in jobs]):
            yield future.result()


@contextmanager
def file_lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        if os.name == "nt":
            import msvcrt

            while True:
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
                    break
                except OSError as exc:
                    if exc.errno != errno.EACCES:
                        raise
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX)
            yield


@contextmanager
def atomic_text(path: Path) -> Iterator[Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
    ) as handle:
        temp = Path(handle.name)
        try:
            yield handle
            handle.close()
            temp.replace(path)
        finally:
            handle.close()
            temp.unlink(missing_ok=True)


def write_json(path: Path, payload: Any) -> None:
    with atomic_text(path) as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, default=str)


def read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _file_digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@lru_cache(maxsize=16)
def _dataset_digest(path: Path, size: int, modified: int, changed: int) -> str:
    return _file_digest(path)


def dataset_identity(path: Path) -> dict:
    path = path.resolve()
    stat = path.stat()
    return {"path": str(path), "sha256": _dataset_digest(path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)}


def metric_cells(metrics: dict, *, confusion: bool = False) -> dict:
    cells = {name: f"{float(metrics[name]):.3f}" for name in METRIC_COLUMNS}
    if confusion:
        cells.update({name: int(metrics[name]) for name in CONFUSION_COLUMNS})
    return cells


@dataclass(frozen=True)
class CsvReport:
    path: Path
    fieldnames: Sequence[str]
    key_columns: Sequence[str]
    order: Callable[[dict], tuple] | None = None

    def key(self, row: dict) -> tuple[str, ...]:
        return tuple(str(row[col]) for col in self.key_columns)

    def read(self) -> list[dict]:
        try:
            with self.path.open(encoding="utf-8", newline="") as handle:
                return [
                    row for row in csv.DictReader(handle)
                    if all(row.get(col) not in (None, "") for col in self.key_columns)
                ]
        except FileNotFoundError:
            return []

    def update(self, rows: Iterable[dict]) -> None:
        with file_lock(self.path.with_suffix(".lock")):
            existing = {self.key(row): row for row in self.read()}
            updated = {
                self.key(row): {col: str(row.get(col, "")) for col in self.fieldnames}
                for row in rows
            }
            if updated and all(existing.get(key) == row for key, row in updated.items()):
                return
            existing.update(updated)
            with atomic_text(self.path) as handle:
                writer = csv.DictWriter(handle, fieldnames=self.fieldnames, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(sorted(existing.values(), key=self.order or self.key))


def artifact_hashes(directory: Path, files: Sequence[str]) -> dict[str, str]:
    hashes = {}
    for name in files:
        path = directory / name
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty artifact: {path}")
        hashes[name] = _file_digest(path)
    return hashes


def artifacts_match(directory: Path, files: Sequence[str], expected: dict) -> bool:
    try:
        return artifact_hashes(directory, files) == expected
    except OSError:
        return False


@dataclass(frozen=True)
class TaskArtifacts:
    directory: Path
    configuration: dict
    training_files: tuple[str, ...]
    evaluation_files: tuple[str, ...]

    def _trained_attempts(self) -> Iterator[tuple[Path, dict]]:
        if not self.directory.is_dir():
            return
        configuration = json.loads(json.dumps(self.configuration, default=str))
        for attempt in sorted(self.directory.glob("run-*"), reverse=True):
            try:
                trained = read_json(attempt / "trained.json")
                if trained["configuration"] == configuration and artifacts_match(
                    attempt, self.training_files, trained["artifacts"]
                ):
                    yield attempt, trained["artifacts"]
            except (OSError, ValueError, KeyError, TypeError):
                continue

    def _completed_rows(self, attempt: Path, trained: dict, required_metrics: Sequence[str]) -> list[dict] | None:
        try:
            completed = read_json(attempt / "completed.json")
            rows = completed["rows"]
            if (
                completed["training_artifacts"] == trained
                and isinstance(rows, list)
                and rows
                and all(row.get("status") in {"ok", "continued"} for row in rows)
                and all(row.get(name) not in (None, "") for row in rows for name in required_metrics)
                and artifacts_match(attempt, self.evaluation_files, completed["artifacts"])
            ):
                return rows
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass
        return None

    def completed(self, required_metrics: Sequence[str] = ()) -> tuple[Path, list[dict]] | None:
        for attempt, trained in self._trained_attempts():
            rows = self._completed_rows(attempt, trained, required_metrics)
            if rows is not None:
                return attempt, rows
        return None

    def run(
        self,
        *,
        train: Callable[[Path], None],
        evaluate: Callable[[Path], list[dict]],
        report: CsvReport,
        row_keys: Sequence[dict],
        rerun_existing: bool = False,
        run_label: str = "",
        trains_model: bool = True,
        count_progress: bool = True,
    ) -> list[dict]:
        with file_lock(self.directory / ".task.lock"):
            required_metrics = tuple(name for name in METRIC_COLUMNS if name in report.fieldnames)
            trained_attempt = next(self._trained_attempts(), None)
            if trained_attempt and not rerun_existing:
                attempt, trained = trained_attempt
                rows = self._completed_rows(attempt, trained, required_metrics)
                if rows is not None:
                    report.update(rows)
                    _log_task(f"reuse match=complete train=no {attempt}", finished=count_progress)
                    return rows
                _log_task(f"resume evaluation match=trained train=no {attempt}")
            else:
                suffix = f"-{run_label}" if run_label else ""
                attempt = self.directory / f"run-{time.time_ns():020d}-{uuid4().hex[:8]}{suffix}"
                attempt.mkdir()
                trained = None
                write_json(attempt / "task_config.json", self.configuration)
                match = "trained" if trained_attempt else "none"
                action = "train" if trains_model else "evaluate existing model"
                training = "yes" if trains_model else "no"
                reason = " reason=rerun_existing" if rerun_existing else ""
                _log_task(f"{action} match={match} train={training}{reason} {attempt}")

            try:
                if trained is None:
                    train(attempt)
                    trained = artifact_hashes(attempt, self.training_files)
                    write_json(attempt / "trained.json", {"configuration": self.configuration, "artifacts": trained})
                rows = evaluate(attempt)
                if (
                    len(rows) != len(row_keys)
                    or {report.key(row) for row in rows} != {report.key(row) for row in row_keys}
                    or any(row.get("status") not in {"ok", "continued"} for row in rows)
                ):
                    raise ValueError(f"Unexpected result keys for {attempt}")
                write_json(
                    attempt / "completed.json",
                    {
                        "training_artifacts": trained,
                        "artifacts": artifact_hashes(attempt, self.evaluation_files),
                        "rows": rows,
                    },
                )
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                (attempt / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
                outcome = f"error {attempt}: {error}"
                previous = self.completed(required_metrics)
                rows = previous[1] if previous else [
                    {**key, "status": "error", "error": error, "out_dir": str(attempt)}
                    for key in row_keys
                ]
            else:
                (attempt / "error.txt").unlink(missing_ok=True)
                outcome = f"finished {attempt}"
            report.update(rows)
            _log_task(outcome, finished=count_progress)
            return rows
