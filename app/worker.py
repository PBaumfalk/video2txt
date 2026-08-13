"""Job-Queue und Pipeline-Orchestrierung (ffmpeg -> ASR -> Nachbearbeitung)."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

from . import postprocess, transcribe

RESULT_FILES = ["raw.txt", "raw.srt", "raw.vtt", "raw.json", "transkript_nachbearbeitet.txt"]


class JobStore:
    """Persistiert Job-Zustand als job.json im jeweiligen Job-Verzeichnis."""

    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self.jobs_dir = data_dir / "jobs"

    def job_dir(self, job_id: str) -> Path:
        return self.jobs_dir / job_id

    def load(self, job_id: str) -> dict | None:
        path = self.job_dir(job_id) / "job.json"
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def save(self, job: dict) -> None:
        path = self.job_dir(job["id"]) / "job.json"
        path.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")

    def update(self, job: dict, **fields) -> None:
        job.update(fields)
        job["updated_at"] = time.time()
        self.save(job)

    def list_all(self) -> list[dict]:
        jobs = []
        for path in sorted(self.jobs_dir.glob("*/job.json"), reverse=True):
            try:
                jobs.append(json.loads(path.read_text(encoding="utf-8")))
            except (json.JSONDecodeError, OSError):
                continue
        return sorted(jobs, key=lambda j: j.get("created_at", 0), reverse=True)


class Worker:
    """Ein einzelner asyncio-Worker, sequentiell (schont API-Budget und Server)."""

    def __init__(self, store: JobStore):
        self.store = store
        self.queue: asyncio.Queue[str] = asyncio.Queue()
        self._task: asyncio.Task | None = None

    def start(self) -> None:
        self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()

    async def enqueue(self, job_id: str) -> None:
        await self.queue.put(job_id)

    async def _run(self) -> None:
        while True:
            job_id = await self.queue.get()
            try:
                await self._process(job_id)
            except Exception as exc:  # Worker darf nie sterben
                job = self.store.load(job_id)
                if job:
                    self.store.update(job, status="error", error=str(exc))

    async def _process(self, job_id: str) -> None:
        job = self.store.load(job_id)
        if not job:
            return
        job_dir = self.store.job_dir(job_id)
        video = job_dir / job["filename"]
        glossary = job.get("glossary", "")

        self.store.update(job, status="extracting")
        result = await transcribe.transcribe(
            video,
            job_dir,
            glossary,
            on_progress=lambda done, total: self.store.update(
                job, status="transcribing", progress={"done": done, "total": total}
            ),
        )

        files = transcribe.write_outputs(result, job_dir)
        self.store.update(job, status="postprocessing", files=files)

        cleaned = await postprocess.postprocess(result.text, glossary)
        (job_dir / "transkript_nachbearbeitet.txt").write_text(cleaned, encoding="utf-8")
        files.append("transkript_nachbearbeitet.txt")

        self.store.update(
            job,
            status="done",
            files=files,
            duration_seconds=round(time.time() - job["created_at"]),
            progress=None,
        )
