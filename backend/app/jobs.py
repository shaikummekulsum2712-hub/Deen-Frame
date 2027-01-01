# WHAT: Runs the engine in the background and remembers how each run is going, so the website
#       can ask "what is happening now?" while a run is in progress.
# WHY:  Transcribing and analysing takes minutes. A web request must answer in seconds, so the
#       request only STARTS the work (in a separate thread) and returns at once; the page then
#       asks for the progress every second. Only one run at a time: transcription and the free
#       AI models are heavy and rate-limited, so two at once would just slow each other down.
# HOW:  start_run() takes a lock (refuses if a run is already going), makes a job record and
#       starts a thread. The thread sets engine.trace.listener, which the traced steps call when
#       they start and finish, and the listener writes the progress into the job record.
#       The finished files stay on disk (storage/runs/<id>/), so progress survives a restart:
#       status_from_disk() rebuilds the picture from trace.json.

import json
import threading
import time
from pathlib import Path

from engine import trace
from engine.errors import EngineError
from engine.run import run_pipeline

STEPS_FIRST_RUN = ["ingest", "transcribe", "analyse"]  # what a new clip goes through before the review checkpoint

JOBS: dict[str, dict] = {}
_lock = threading.Lock()


def busy() -> bool:
    return any(j["status"] == "running" for j in JOBS.values())


def _record(job: dict, entry: dict):
    """Called by the engine at the start and end of every step: replace that step's row."""
    steps = [s for s in job["steps"] if s["step"] != entry["step"]]
    steps.append(entry)
    order = {name: i for i, name in enumerate(STEPS_FIRST_RUN)}
    job["steps"] = sorted(steps, key=lambda s: order.get(s["step"], 99))


def _work(job: dict, clip: Path, runs_dir: Path, asr: str, llm: str):
    trace.listener = lambda entry: _record(job, entry)
    try:
        final = run_pipeline(clip, runs_dir, asr=asr, llm=llm)
        job["status"] = "failed" if final.get("error") else "done"
        job["error"] = final.get("error")
    except EngineError as e:
        job["status"], job["error"] = "failed", str(e)
    except Exception as e:  # a bug: show it on the page instead of dying silently in the thread
        job["status"], job["error"] = "failed", f"Unexpected error: {type(e).__name__}: {e}"
    finally:
        trace.listener = None
        job["finished"] = time.time()


def start_run(run_id: str, clip: Path, runs_dir: Path, asr: str, llm: str) -> dict:
    with _lock:
        if busy():
            raise RuntimeError("A run is already in progress. Wait for it to finish.")
        job = {"id": run_id, "status": "running", "steps": [], "error": None, "started": time.time(), "finished": None,
               "asr": asr, "llm": llm}
        JOBS[run_id] = job
    threading.Thread(target=_work, args=(job, clip, runs_dir, asr, llm), daemon=True).start()
    return job


def status_from_disk(run_dir: Path) -> dict | None:
    """What we know about a finished run from its saved files (after a restart, or for old runs)."""
    trace_file = run_dir / "trace.json"
    if not run_dir.is_dir() or not trace_file.exists():
        return None
    steps = json.loads(trace_file.read_text(encoding="utf-8"))
    failed = next((s for s in steps if s["status"] == "failed"), None)
    return {"id": run_dir.name, "status": "failed" if failed else "done", "steps": steps,
            "error": failed["error"] if failed else None, "started": None, "finished": None}
