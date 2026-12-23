"""In-process job queue shared by the HTTP API and the MCP server.

Generation runs one job at a time on a single worker thread (the models share
one GPU). Callers can wait for a job or poll it, so clients with short request
timeouts can still drive multi-minute video generation.
"""

import logging
import queue
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from api import media

logger = logging.getLogger(__name__)
MAX_FINISHED_JOBS = 32


@dataclass
class Job:
    operation: str
    payload: dict
    allow_paths: bool
    output_path: Path | None
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    status: str = "queued"
    stage: str = "waiting for the GPU"
    created: float = field(default_factory=time.monotonic)
    finished_at: float | None = None
    error: str | None = None
    invalid: bool = False
    content_type: str | None = None
    data: bytes | None = None
    path: Path | None = None
    done: threading.Event = field(default_factory=threading.Event)

    def summary(self) -> dict:
        end = self.finished_at or time.monotonic()
        info = {
            "job_id": self.id,
            "operation": self.operation,
            "status": self.status,
            "stage": self.stage,
            "elapsed_seconds": round(end - self.created),
        }
        if self.error:
            info["error"] = self.error
        if self.content_type:
            info["content_type"] = self.content_type
        if self.path:
            info["path"] = str(self.path)
        return info


class JobQueue:
    def __init__(self):
        self._queue: queue.Queue[Job] = queue.Queue()
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._worker = threading.Thread(target=self._work, name="generation", daemon=True)
        self._worker.start()

    def submit(self, operation: str, payload: dict, *, allow_paths: bool = False,
               output_path: Path | None = None) -> Job:
        if operation not in media.OPERATIONS:
            raise media.InvalidRequest(f"Unknown operation: {operation}")
        job = Job(operation, payload, allow_paths, output_path)
        with self._lock:
            self._jobs[job.id] = job
            self._prune()
        self._queue.put(job)
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def _prune(self):
        finished = [job for job in self._jobs.values() if job.done.is_set()]
        for job in finished[: max(0, len(finished) - MAX_FINISHED_JOBS)]:
            del self._jobs[job.id]

    def _work(self):
        while True:
            job = self._queue.get()
            job.status, job.stage = "running", "starting"
            media.set_stage_callback(lambda stage, job=job: setattr(job, "stage", stage))
            try:
                data, content_type = media.OPERATIONS[job.operation](
                    job.payload, allow_paths=job.allow_paths
                )
                job.content_type = content_type
                if job.output_path:
                    job.path = _save(data, content_type, job.output_path, f"{job.operation}-{job.id}")
                else:
                    job.data = data
                job.status, job.stage = "done", "done"
            except media.InvalidRequest as exc:
                job.status, job.stage, job.error, job.invalid = "failed", "failed", str(exc), True
            except Exception as exc:  # noqa: BLE001 - reported to the caller
                logger.exception("Job %s (%s) failed", job.id, job.operation)
                job.status, job.stage = "failed", "failed"
                job.error = f"{type(exc).__name__}: {exc}"
            finally:
                media.set_stage_callback(None)
                job.finished_at = time.monotonic()
                job.done.set()


EXTENSIONS = {"image/png": ".png", "video/mp4": ".mp4", "audio/wav": ".wav"}


def _save(data: bytes, content_type: str, output_path: Path, stem: str) -> Path:
    path = output_path
    if path.is_dir():
        path = path / f"{stem}{EXTENSIONS[content_type]}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path.resolve()


_default: JobQueue | None = None
_default_lock = threading.Lock()


def default_queue() -> JobQueue:
    global _default
    with _default_lock:
        if _default is None:
            _default = JobQueue()
        return _default
