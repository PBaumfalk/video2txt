"""FastAPI-App: Upload, Job-Status, Downloads, statisches Frontend."""

from __future__ import annotations

import os
import re
import shutil
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import aiofiles
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .worker import RESULT_FILES, JobStore, Worker

DATA_DIR = Path(os.getenv("DATA_DIR", "/data"))
ALLOWED_EXTENSIONS = {".mp4", ".mov", ".mkv", ".m4a", ".mp3", ".wav", ".webm"}

store = JobStore(DATA_DIR)
worker = Worker(store)


@asynccontextmanager
async def lifespan(app: FastAPI):
    store.jobs_dir.mkdir(parents=True, exist_ok=True)
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY ist nicht gesetzt — siehe env.example")
    worker.start()
    # Verwaiste Jobs (z. B. nach Container-Neustart) wieder einreihen
    for job in store.list_all():
        if job["status"] not in ("done", "error"):
            store.update(job, status="queued", progress=None)
            await worker.enqueue(job["id"])
    yield
    await worker.stop()


app = FastAPI(title="Video2TXT", lifespan=lifespan)


@app.post("/api/jobs", status_code=201)
async def create_job(file: UploadFile = File(...), glossary: str = Form("")):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"Dateityp {suffix or '(kein)'} nicht erlaubt")

    job_id = uuid.uuid4().hex[:12]
    job_dir = store.job_dir(job_id)
    job_dir.mkdir(parents=True)
    # Dateiname auf sichere Zeichen begrenzen
    safe_name = re.sub(r"[^\w.\-]", "_", Path(file.filename or f"upload{suffix}").name)

    dest = job_dir / safe_name
    async with aiofiles.open(dest, "wb") as out:
        while chunk := await file.read(1024 * 1024):
            await out.write(chunk)

    job = {
        "id": job_id,
        "filename": safe_name,
        "glossary": glossary.strip(),
        "status": "queued",
        "error": None,
        "files": [],
        "progress": None,
        "created_at": time.time(),
        "updated_at": time.time(),
    }
    store.save(job)
    await worker.enqueue(job_id)
    return job


@app.get("/api/jobs")
async def list_jobs():
    return store.list_all()


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str):
    job = store.load(job_id)
    if not job:
        raise HTTPException(404, "Job nicht gefunden")
    return job


@app.delete("/api/jobs/{job_id}")
async def delete_job(job_id: str):
    job = store.load(job_id)
    if not job:
        raise HTTPException(404, "Job nicht gefunden")
    if job["status"] not in ("done", "error"):
        raise HTTPException(409, "Job läuft noch — erst abwarten")
    shutil.rmtree(store.job_dir(job_id))
    return {"deleted": job_id}


@app.get("/api/jobs/{job_id}/files/{filename}")
async def download_file(job_id: str, filename: str):
    if filename not in RESULT_FILES:
        raise HTTPException(404, "Datei nicht erlaubt")
    if not store.load(job_id):
        raise HTTPException(404, "Job nicht gefunden")
    path = store.job_dir(job_id) / filename
    if not path.exists():
        raise HTTPException(404, "Datei (noch) nicht vorhanden")
    return FileResponse(path, filename=f"{Path(store.load(job_id)['filename']).stem}_{filename}")


app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True), name="static")
