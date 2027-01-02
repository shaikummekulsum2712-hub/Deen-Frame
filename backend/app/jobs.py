# WHAT: Runs the engine in the background and remembers how each run is going, so the website
#       can ask "what is happening now?" while work is in progress.
# WHY:  Transcribing, researching and rendering take minutes. A web request must answer in
#       seconds, so the request only STARTS the work (in a separate thread) and returns at once;
#       the page then asks for the progress every second. Only one job at a time: transcription,
#       the free AI models and FFmpeg are heavy or rate-limited, so two at once would only slow
#       each other down.
# HOW:  start_job() takes a lock (refuses if a job is already going), makes a job record and
#       starts a thread that calls the engine's run_pipeline with the given options. There are
#       four kinds of job, each a different slice of the same pipeline:
#         first   read + transcribe + analyse the uploaded clip
#         review  research, pick playbooks, write the prompt for ChatGPT (then wait for you)
#         reply   check ChatGPT's reply and build the script from it
#         video   voice + render the finished video
#       The thread sets engine.trace.listener, which every traced step calls when it starts and
#       ends, and the listener writes that into the job record. The finished files stay on disk
#       (storage/runs/<id>/), so status_from_disk() can rebuild the picture after a restart.

import json
import threading
import time
from pathlib import Path

from engine import trace
from engine.errors import EngineError
from engine.run import run_pipeline

EXPECTED = {
    "first": ["ingest", "transcribe", "analyse"],
    "review": ["research", "playbooks", "script"],
    "reply": ["playbooks", "script"],
    "video": ["voice", "render"],
}
ORDER = ["ingest", "transcribe", "analyse", "research", "playbooks", "script", "voice", "render"]

JOBS: dict[str, dict] = {}
_lock = threading.Lock()


def busy() -> bool:
    return any(j["status"] == "running" for j in JOBS.values())


def _record(job: dict, entry: dict):
    """Called by the engine at the start and end of every step: replace that step's row."""
    steps = [s for s in job["steps"] if s["step"] != entry["step"]]
    steps.append(entry)
    job["steps"] = sorted(steps, key=lambda s: ORDER.index(s["step"]) if s["step"] in ORDER else 99)


def _work(job: dict, clip: Path, runs_dir: Path, options: dict):
    trace.listener = lambda entry: _record(job, entry)
    try:
        final = run_pipeline(clip, runs_dir, **options)
        job["status"] = "failed" if final.get("error") else "done"
        job["error"] = final.get("error")
        job["waiting"] = final.get("waiting")
    except EngineError as e:
        job["status"], job["error"] = "failed", str(e)
    except Exception as e:  # a bug: show it on the page instead of dying silently in the thread
        job["status"], job["error"] = "failed", f"Unexpected error: {type(e).__name__}: {e}"
    finally:
        trace.listener = None
        job["finished"] = time.time()


def start_job(run_id: str, kind: str, clip: Path, runs_dir: Path, **options) -> dict:
    with _lock:
        if busy():
            raise RuntimeError("Something is already running. Wait for it to finish.")
        job = {"id": run_id, "kind": kind, "status": "running", "steps": [], "error": None, "waiting": None,
               "started": time.time(), "finished": None, "expected_steps": EXPECTED[kind]}
        JOBS[run_id] = job
    threading.Thread(target=_work, args=(job, clip, runs_dir, options), daemon=True).start()
    return job


def status_from_disk(run_dir: Path) -> dict | None:
    """What we know about a finished run from its saved files (after a restart, or for old runs)."""
    trace_file = run_dir / "trace.json"
    if not run_dir.is_dir() or not trace_file.exists():
        return None
    steps = json.loads(trace_file.read_text(encoding="utf-8"))
    failed = next((s for s in steps if s["status"] == "failed"), None)
    return {"id": run_dir.name, "kind": None, "status": "failed" if failed else "done", "steps": steps,
            "error": failed["error"] if failed else None, "waiting": None, "started": None, "finished": None,
            "expected_steps": []}
