# WHAT: The website's endpoints for one run of the engine: options, upload a clip, review (research
#       and the ChatGPT prompt), check ChatGPT's reply, make the video, read progress and files.
# WHY:  The engine lives in plain Python files and folders (storage/runs/<clip name>/...). The
#       website needs a small HTTP layer in front of it. Flat on purpose: each function is short.
# HOW:  GET  /api/options                  choices the page offers (models, voices, reply styles)
#       POST /api/runs                     upload a clip + start the first job (read, transcribe, analyse)
#       GET  /api/runs                     earlier runs found in storage/runs
#       GET  /api/runs/{id}                progress + which files exist + the analysis summary
#       POST /api/runs/{id}/review         research and write the prompt for ChatGPT
#       POST /api/runs/{id}/reply          check the text pasted back from ChatGPT, build the script
#       GET  /api/runs/{id}/script         the script (scenes, poses, things to verify)
#       POST /api/runs/{id}/video          voice + render
#       GET  /api/runs/{id}/file/{name}    a finished file (video, description, prompt...), from a fixed list
#       The run id is the clip's file name made safe ("my clip.mp4" -> "my-clip"); it is checked
#       against a strict pattern before it touches any path, so nobody can ask for "../../secrets".
#       What you chose on the Review page is remembered in web.json inside the run's folder.

import json
import re
import shutil
import time
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app import jobs
from app.config import settings
from app.enums import OutputType
from engine.errors import EngineError
from engine.media import probe

router = APIRouter(prefix="/api", tags=["runs"])

STORAGE = Path(__file__).resolve().parents[2] / "storage"  # <repo>/storage, next to backend/
VIDEO_TYPES = {".mp4", ".mov", ".mkv", ".webm", ".m4v"}
MAX_UPLOAD_MB = 500
ASR_CHOICES = ["faster-whisper", "mock"]
LLM_CHOICES = ["openrouter", "groq", "mock"]
TTS_CHOICES = ["edge", "mock"]
OUTPUT_TYPES = [t.value for t in OutputType]
# files the page may download, and how the browser should treat each
FILES = {"video.mp4": "video/mp4", "description.txt": "text/plain", "timeline.txt": "text/plain", "script.txt": "text/plain",
         "chatgpt_prompt.txt": "text/plain", "chatgpt_fix.txt": "text/plain"}
# made by a later step; deleted when the step before it is redone, so an old answer is never shown as new
STALE_AFTER_REVIEW = ["chatgpt_reply.txt", "chatgpt_fix.txt", "script.json", "script.txt", "video.mp4", "description.txt", "timeline.txt", "timeline.json"]
ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,80}$")


def runs_dir() -> Path:
    return STORAGE / "runs"


def uploads_dir() -> Path:
    return STORAGE / "uploads"


def assets_dir() -> Path:
    return STORAGE / "assets"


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
        "expected_steps": jobs.EXPECTED["first"],
        "tts": TTS_CHOICES,
        "tts_voice": settings.tts_voice,
        "output_types": OUTPUT_TYPES,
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
        jobs.start_job(run_id, "first", clip, runs_dir(), asr=asr, llm=llm)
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


def existing_run_dir(run_id: str) -> Path:
    check_id(run_id)
    run_dir = runs_dir() / run_id
    if not run_dir.is_dir():
        raise HTTPException(status_code=404, detail="Run not found")
    return run_dir


def find_clip(run_id: str) -> Path:
    """The uploaded video of this run (saved as uploads/<id>.<extension>)."""
    for suffix in sorted(VIDEO_TYPES):
        path = uploads_dir() / f"{run_id}{suffix}"
        if path.exists():
            return path
    raise HTTPException(status_code=404, detail="The uploaded clip for this run is missing")


def read_web(run_dir: Path) -> dict:
    path = run_dir / "web.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def write_web(run_dir: Path, **values):
    (run_dir / "web.json").write_text(json.dumps({**read_web(run_dir), **values}, indent=2), encoding="utf-8")


def start_or_409(run_id: str, kind: str, clip: Path, **options):
    try:
        jobs.start_job(run_id, kind, clip, runs_dir(), assets_dir=assets_dir(), **options)
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))


@router.get("/runs/{run_id}")
def run_status(run_id: str):
    check_id(run_id)
    job = jobs.JOBS.get(run_id)
    run_dir = runs_dir() / run_id
    data = dict(job) if job else jobs.status_from_disk(run_dir)
    if data is None:
        if run_dir.is_dir():  # uploaded and analysed by an older version, or not finished: no trace yet
            data = {"id": run_id, "kind": None, "status": "unknown", "steps": [], "error": None, "waiting": None,
                    "started": None, "finished": None, "expected_steps": []}
        else:
            raise HTTPException(status_code=404, detail="Run not found")
    now = time.time()
    data["steps"] = [dict(s, elapsed=round(now - s["started"], 1)) if s["status"] == "running" else s for s in data["steps"]]
    data["elapsed"] = round((data["finished"] or now) - data["started"], 1) if data.get("started") else None
    data["summary"] = summary_of(run_dir) if (run_dir / "analysis.json").exists() and data["status"] != "running" else None
    data["files"] = {name: (run_dir / name).exists() for name in
                     ["analysis.json", "research.json", "chatgpt_prompt.txt", "chatgpt_fix.txt", "script.json", "video.mp4",
                      "description.txt", "timeline.txt"]}
    data["web"] = read_web(run_dir)
    data["video_version"] = int((run_dir / "video.mp4").stat().st_mtime) if data["files"]["video.mp4"] else None
    return data


class ReviewRequest(BaseModel):
    output_type: str
    llm: str = "openrouter"
    seconds: int = Field(90, ge=30, le=180)


@router.post("/runs/{run_id}/review", status_code=202)
def start_review(run_id: str, body: ReviewRequest):
    run_dir = existing_run_dir(run_id)
    if body.output_type not in OUTPUT_TYPES or body.llm not in LLM_CHOICES:
        raise HTTPException(status_code=400, detail="Unknown reply style or AI model")
    if not (run_dir / "analysis.json").exists():
        raise HTTPException(status_code=400, detail="This clip has not been analysed yet. Finish step 1 first.")
    clip = find_clip(run_id)
    if jobs.busy():
        raise HTTPException(status_code=409, detail="Something is already running. Wait for it to finish.")
    for name in STALE_AFTER_REVIEW:
        (run_dir / name).unlink(missing_ok=True)
    write_web(run_dir, output_type=body.output_type, llm=body.llm, seconds=body.seconds)
    start_or_409(run_id, "review", clip, output_type=body.output_type, resume=True, llm=body.llm,
                 target_seconds=body.seconds, script_mode="manual")
    return {"id": run_id}


class ReplyRequest(BaseModel):
    text: str = Field(min_length=1, max_length=200_000)


@router.post("/runs/{run_id}/reply", status_code=202)
def check_reply(run_id: str, body: ReplyRequest):
    run_dir = existing_run_dir(run_id)
    web = read_web(run_dir)
    if not web.get("output_type") or not (run_dir / "research.json").exists() or not (run_dir / "chatgpt_prompt.txt").exists():
        raise HTTPException(status_code=400, detail="Build the prompt first (press the button in the first card).")
    clip = find_clip(run_id)
    if jobs.busy():
        raise HTTPException(status_code=409, detail="Something is already running. Wait for it to finish.")
    for name in ["script.json", "script.txt", "chatgpt_fix.txt", "video.mp4", "description.txt", "timeline.txt", "timeline.json"]:
        (run_dir / name).unlink(missing_ok=True)
    (run_dir / "chatgpt_reply.txt").write_text(body.text, encoding="utf-8")
    start_or_409(run_id, "reply", clip, output_type=web["output_type"], resume=True, rewrite=True, llm="mock",
                 target_seconds=web.get("seconds", 90), script_mode="manual")
    return {"id": run_id}


@router.get("/runs/{run_id}/script")
def get_script(run_id: str):
    run_dir = existing_run_dir(run_id)
    path = run_dir / "script.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="No script yet")
    return json.loads(path.read_text(encoding="utf-8"))


class VideoRequest(BaseModel):
    tts: str = "edge"
    captions: bool = True


@router.post("/runs/{run_id}/video", status_code=202)
def start_video(run_id: str, body: VideoRequest):
    run_dir = existing_run_dir(run_id)
    if body.tts not in TTS_CHOICES:
        raise HTTPException(status_code=400, detail="Unknown voice choice")
    if not (run_dir / "script.json").exists():
        raise HTTPException(status_code=400, detail="There is no script yet. Finish the Review page first.")
    clip = find_clip(run_id)
    if jobs.busy():
        raise HTTPException(status_code=409, detail="Something is already running. Wait for it to finish.")
    for name in ["video.mp4", "description.txt", "timeline.txt", "timeline.json"]:
        (run_dir / name).unlink(missing_ok=True)
    start_or_409(run_id, "video", clip, video=True, tts=body.tts, captions=body.captions)
    return {"id": run_id}


@router.get("/runs/{run_id}/file/{name}")
def get_file(run_id: str, name: str):
    run_dir = existing_run_dir(run_id)
    if name not in FILES or not (run_dir / name).exists():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(run_dir / name, media_type=FILES[name])  # supports range requests, so the video can be scrubbed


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
