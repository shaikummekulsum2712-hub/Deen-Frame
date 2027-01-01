# WHAT: Tests for the website's backend: options, uploading a clip, live progress, history, and
#       every way an upload can be refused.
# WHY:  The upload endpoint takes a file from a browser, which is untrusted: wrong type, fake
#       extension, a second upload while one runs, a path trick in the run id. Each of these
#       must be refused clearly, and a normal upload must really run the engine to the end.
# HOW:  FastAPI's TestClient calls the app in memory (no server, no database). The engine runs
#       with the mock transcriber and mock AI, so nothing needs internet. storage is redirected
#       to a temporary folder so tests never touch your real runs.

import time

import pytest
from fastapi.testclient import TestClient

from app import jobs, routes_runs
from app.config import settings
from app.main import app
from tests.test_engine_graph import make_clip


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(routes_runs, "STORAGE", tmp_path)
    jobs.JOBS.clear()
    yield TestClient(app)  # no "with": the startup (database) part is skipped on purpose
    jobs.JOBS.clear()


def upload(client, path, name="My Clip.mp4", asr="mock", llm="mock"):
    with open(path, "rb") as f:
        return client.post("/api/runs", files={"file": (name, f, "video/mp4")}, data={"asr": asr, "llm": llm})


def wait_until_finished(client, run_id, seconds=30):
    for _ in range(int(seconds * 10)):
        data = client.get(f"/api/runs/{run_id}").json()
        if data["status"] != "running":
            return data
        time.sleep(0.1)
    raise AssertionError("the run did not finish")


def test_options_and_the_page_is_served(client):
    options = client.get("/api/options").json()
    assert "faster-whisper" in options["asr"] and "openrouter" in options["llm"]
    assert options["expected_steps"] == ["ingest", "transcribe", "analyse"]
    page = client.get("/")
    assert page.status_code == 200 and "Upload a clip" in page.text
    assert client.get("/app.js").status_code == 200 and client.get("/style.css").status_code == 200


def test_upload_runs_the_engine_and_reports_progress(client, tmp_path):
    clip = make_clip(tmp_path / "source.mp4")
    response = upload(client, clip)
    assert response.status_code == 201 and response.json() == {"id": "my-clip"}
    run = wait_until_finished(client, "my-clip")
    assert run["status"] == "done", run["error"]
    assert [s["step"] for s in run["steps"]] == ["ingest", "transcribe", "analyse"]
    assert all(s["status"] == "ok" for s in run["steps"])
    assert run["summary"]["main_claim"] is not None and run["summary"]["suggested_output_types"]
    assert (tmp_path / "uploads" / "my-clip.mp4").exists() and (tmp_path / "runs" / "my-clip" / "analysis.json").exists()
    listed = client.get("/api/runs").json()
    assert [r["id"] for r in listed] == ["my-clip"] and listed[0]["status"] == "done"
    # a second upload with the same name gets its own run id instead of overwriting the first
    assert upload(client, clip).json() == {"id": "my-clip-2"}
    wait_until_finished(client, "my-clip-2")


def test_progress_is_readable_from_disk_after_a_restart(client, tmp_path):
    upload(client, make_clip(tmp_path / "source.mp4"))
    wait_until_finished(client, "my-clip")
    jobs.JOBS.clear()  # as if the server had been restarted
    run = client.get("/api/runs/my-clip").json()
    assert run["status"] == "done" and len(run["steps"]) == 3 and run["summary"]


def test_a_failing_run_shows_the_reason(client, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "groq_api_key", "")
    upload(client, make_clip(tmp_path / "source.mp4"), llm="groq")
    run = wait_until_finished(client, "my-clip")
    assert run["status"] == "failed" and "GROQ_API_KEY" in run["error"]


def test_uploads_that_must_be_refused(client, tmp_path):
    clip = make_clip(tmp_path / "source.mp4")
    assert upload(client, clip, name="notes.txt").status_code == 400  # not a video type
    fake = tmp_path / "fake.mp4"
    fake.write_text("this is not a video")
    assert upload(client, fake, name="fake.mp4").status_code == 400  # the extension lies
    assert not list((tmp_path / "uploads").glob("*"))  # and nothing is left behind
    assert upload(client, clip, asr="nonsense").status_code == 400
    assert upload(client, clip, llm="nonsense").status_code == 400
    jobs.JOBS["busy"] = {"id": "busy", "status": "running", "steps": []}
    assert upload(client, clip).status_code == 409  # one run at a time
    assert not list((tmp_path / "uploads").glob("*"))


def test_run_ids_cannot_escape_the_runs_folder(client):
    assert client.get("/api/runs/..hidden").status_code == 400
    assert client.get("/api/runs/.env").status_code == 400
    assert client.get("/api/runs/does-not-exist").status_code == 404
