# WHAT: The website's endpoints for engine runs: what options exist, upload a clip and start a
#       run, see live progress, list earlier runs.
# WHY:  The engine lives in plain Python files and folders (storage/runs/<clip name>/...). The
#       website needs a small HTTP layer in front of it. Flat on purpose: each function is short.
# HOW:  GET  /api/options      which transcription/AI choices exist and whether their keys are set
#       POST /api/runs         multipart upload (file + asr + llm) -> saves the clip, starts the job
#       GET  /api/runs         earlier runs found in storage/runs
#       GET  /api/runs/{id}    progress of one run: its steps, status, error and, when finished, the analysis summary
#       The run id is the clip's file name made safe ("my clip.mp4" -> "my-clip"); it is checked
#       against a strict pattern before it touches any path, so nobody can ask for "../../secrets".

import json
import re
import shutil
import time
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app import jobs
from app.config import settings
from engine.errors import EngineError
from engine.media import probe

router = APIRouter(prefix="/api", tags=["runs"])

STORAGE = Path(__file__).resolve().parents[2] / "storage"  # <repo>/storage, next to backend/
VIDEO_TYPES = {".mp4", ".mov", ".mkv", ".webm", ".m4v"}
MAX_UPLOAD_MB = 500
ASR_CHOICES = ["faster-whisper", "mock"]
LLM_CHOICES = ["openrouter", "groq", "mock"]
ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,80}$")


def runs_dir() -> Path:
    return STORAGE / "runs"


def uploads_dir() -> Path:
    return STORAGE / "uploads"


def check_id(run_id: str) -> str:
    if not ID_PATTERN.match(run_id) or ".." in run_id:
        raise HTTPException(status_code=400, detail="Bad run id")
    return run_id


def make_id(filename: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9]+", "-", Path(filename).stem).strip("-").lower()[:50] or "clip"
    run_id, n = stem, 2
    while (runs_dir() / run_id).exists() or run_id in jobs.JOBS:
        run_id, n = f"{stem}-{n}", n + 1
    return run_id


@router.get("/options")
def options():
    return {
        "asr": ASR_CHOICES,
        "llm": LLM_CHOICES,
        "keys": {"openrouter": bool(settings.openrouter_api_key), "groq": bool(settings.groq_api_key)},
        "models": {"openrouter": settings.openrouter_model, "groq": settings.groq_model},
        "expected_steps": jobs.STEPS_FIRST_RUN,
    }


@router.post("/runs", status_code=201)
def start_run(file: UploadFile = File(...), asr: str = Form("faster-whisper"), llm: str = Form("openrouter")):
    if asr not in ASR_CHOICES or llm not in LLM_CHOICES:
        raise HTTPException(status_code=400, detail="Unknown transcription or AI choice")
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in VIDEO_TYPES:
        raise HTTPException(status_code=400, detail=f"Upload a video file ({', '.join(sorted(VIDEO_TYPES))})")
    if jobs.busy():
        raise HTTPException(status_code=409, detail="A run is already in progress. Wait for it to finish.")
    run_id = make_id(file.filename or "clip")
    uploads_dir().mkdir(parents=True, exist_ok=True)
    clip = uploads_dir() / f"{run_id}{suffix}"
    with clip.open("wb") as out:
        shutil.copyfileobj(file.file, out)  # streamed to disk, never held in memory whole
    if clip.stat().st_size > MAX_UPLOAD_MB * 1024 * 1024:
        clip.unlink()
        raise HTTPException(status_code=413, detail=f"The file is bigger than {MAX_UPLOAD_MB} MB")
    try:  # the extension can lie: ask ffprobe what the file really is
        info = probe(clip)
        if not info.has_video or not info.duration:
            raise EngineError("no video stream")
    except Exception:
        clip.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="That file is not a readable video")
    try:
        jobs.start_run(run_id, clip, runs_dir(), asr, llm)
    except RuntimeError as e:
        clip.unlink(missing_ok=True)
        raise HTTPException(status_code=409, detail=str(e))
    return {"id": run_id}


def summary_of(run_dir: Path) -> dict | None:
    """The few analysis fields the page shows once the analysis exists."""
    path = run_dir / "analysis.json"
    if not path.exists():
        return None
    a = json.loads(path.read_text(encoding="utf-8"))
    return {key: a.get(key) for key in ("main_topic", "neutral_summary", "main_claim", "speakers", "weakest_point", "suggested_output_types")}


@router.get("/runs/{run_id}")
def run_status(run_id: str):
    check_id(run_id)
    job = jobs.JOBS.get(run_id)
    run_dir = runs_dir() / run_id
    data = dict(job) if job else jobs.status_from_disk(run_dir)
    if data is None:
        raise HTTPException(status_code=404, detail="Run not found")
    now = time.time()
    data["steps"] = [dict(s, elapsed=round(now - s["started"], 1)) if s["status"] == "running" else s for s in data["steps"]]
    data["elapsed"] = round((data["finished"] or now) - data["started"], 1) if data.get("started") else None
    data["summary"] = summary_of(run_dir) if data["status"] == "done" else None
    data["expected_steps"] = jobs.STEPS_FIRST_RUN
    return data


@router.get("/runs")
def list_runs():
    found = []
    if runs_dir().exists():
        for d in sorted(runs_dir().iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if d.is_dir() and ID_PATTERN.match(d.name):
                status = jobs.JOBS[d.name]["status"] if d.name in jobs.JOBS else (jobs.status_from_disk(d) or {}).get("status", "unknown")
                found.append({"id": d.name, "status": status, "modified": d.stat().st_mtime,
                              "has_script": (d / "script.json").exists(), "has_video": (d / "video.mp4").exists()})
    return found
