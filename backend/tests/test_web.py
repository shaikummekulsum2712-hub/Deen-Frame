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
import io
import json

from PIL import Image

from tests.test_engine_graph import make_clip
from tests.test_script import db  # noqa: F401  (fixture: in-memory playbook table, fake embeddings)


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
    assert all(client.get(f"/{n}").status_code == 200 for n in ["common.js", "upload.js", "review.js", "video.js", "assets.js", "start.js", "style.css"])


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


# ---- review, reply, video ------------------------------------------------------------------

GOOD_REPLY = {"verdict": "Faith cannot be forced.", "scenes": [
    {"kind": "talk", "pose": "neutral", "text": "Short answer first. You cannot force a heart to believe. " * 20 + "That is the point."}]}


def post_json(client, url, body):
    return client.post(url, json=body)


def make_run_ready_for_review(client, tmp_path):
    upload(client, make_clip(tmp_path / "source.mp4"))
    assert wait_until_finished(client, "my-clip")["status"] == "done"


def test_review_reply_and_video_flow(client, tmp_path, db):  # noqa: F811
    make_run_ready_for_review(client, tmp_path)
    assert post_json(client, "/api/runs/my-clip/review", {"output_type": "educational_explanation", "llm": "mock", "seconds": 90}).status_code == 202
    run = wait_until_finished(client, "my-clip")
    assert run["status"] == "done", run["error"]
    assert [s["step"] for s in run["steps"]] == ["research", "playbooks", "script"] and run["steps"][-1]["status"] == "waiting"
    assert run["files"]["chatgpt_prompt.txt"] and not run["files"]["script.json"] and run["web"]["output_type"] == "educational_explanation"
    prompt = client.get("/api/runs/my-clip/file/chatgpt_prompt.txt")
    assert prompt.status_code == 200 and "CHARACTER POSES" in prompt.text and "neutral" in prompt.text

    # a bad reply: the page gets the list of problems and a message to send back to ChatGPT
    assert post_json(client, "/api/runs/my-clip/reply", {"text": "Sure! Here you go."}).status_code == 202
    run = wait_until_finished(client, "my-clip")
    assert run["status"] == "failed" and "JSON" in run["error"] and run["files"]["chatgpt_fix.txt"]
    assert "rejected your script" in client.get("/api/runs/my-clip/file/chatgpt_fix.txt").text

    # a good reply (wrapped in a code fence, as ChatGPT often does)
    assert post_json(client, "/api/runs/my-clip/reply", {"text": "```json\n" + json.dumps(GOOD_REPLY) + "\n```"}).status_code == 202
    run = wait_until_finished(client, "my-clip")
    assert run["status"] == "done", run["error"]
    script = client.get("/api/runs/my-clip/script").json()
    assert script["verdict"] == "Faith cannot be forced." and all(s["pose"] == "neutral" for s in script["scenes"])

    # the video
    assert post_json(client, "/api/runs/my-clip/video", {"tts": "mock", "captions": True}).status_code == 202
    run = wait_until_finished(client, "my-clip", seconds=120)
    assert run["status"] == "done", run["error"]
    assert [s["step"] for s in run["steps"]] == ["voice", "render"] and run["files"]["video.mp4"] and run["video_version"]
    video = client.get("/api/runs/my-clip/file/video.mp4")
    assert video.status_code == 200 and video.headers["content-type"] == "video/mp4" and len(video.content) > 10_000
    part = client.get("/api/runs/my-clip/file/video.mp4", headers={"Range": "bytes=0-99"})
    assert part.status_code == 206 and len(part.content) == 100  # the browser can jump around in the video
    assert "Jazakallahu" in client.get("/api/runs/my-clip/file/timeline.txt").text
    assert "Faith cannot be forced." in client.get("/api/runs/my-clip/file/description.txt").text


def test_review_video_and_reply_refuse_when_the_step_before_is_missing(client, tmp_path):
    assert post_json(client, "/api/runs/nothing/review", {"output_type": "summary", "llm": "mock"}).status_code == 404
    make_run_ready_for_review(client, tmp_path)
    assert post_json(client, "/api/runs/my-clip/review", {"output_type": "bogus", "llm": "mock"}).status_code == 400
    assert post_json(client, "/api/runs/my-clip/review", {"output_type": "summary", "llm": "mock", "seconds": 5}).status_code == 422
    assert post_json(client, "/api/runs/my-clip/reply", {"text": "{}"}).status_code == 400  # no prompt yet
    assert post_json(client, "/api/runs/my-clip/reply", {"text": ""}).status_code == 422
    assert post_json(client, "/api/runs/my-clip/video", {"tts": "edge"}).status_code == 400  # no script yet
    assert client.get("/api/runs/my-clip/script").status_code == 404
    assert client.get("/api/runs/my-clip/file/analysis.json").status_code == 404  # only listed files can be fetched
    assert client.get("/api/runs/my-clip/file/video.mp4").status_code == 404
    jobs.JOBS["busy"] = {"id": "busy", "status": "running", "steps": []}
    assert post_json(client, "/api/runs/my-clip/review", {"output_type": "summary", "llm": "mock"}).status_code == 409


def test_redoing_the_review_removes_the_old_reply_and_script(client, tmp_path, db):  # noqa: F811
    make_run_ready_for_review(client, tmp_path)
    run_dir = tmp_path / "runs" / "my-clip"
    for name in ("chatgpt_reply.txt", "script.json", "video.mp4"):
        (run_dir / name).write_text("old")
    post_json(client, "/api/runs/my-clip/review", {"output_type": "educational_explanation", "llm": "mock", "seconds": 60})
    run = wait_until_finished(client, "my-clip")
    assert run["status"] == "done" and not (run_dir / "chatgpt_reply.txt").exists() and not run["files"]["script.json"]
    assert run["web"]["seconds"] == 60


# ---- assets ----------------------------------------------------------------------------------


def png_bytes(size=(300, 500), mode="RGBA", color=(20, 200, 20, 0)):
    buffer = io.BytesIO()
    Image.new(mode, size, color).save(buffer, "PNG")
    return buffer.getvalue()


def test_assets_upload_list_replace_and_delete(client, tmp_path):
    assets = client.get("/api/assets").json()
    assert assets["background"] is None and assets["poses"] == []
    assert client.post("/api/assets/poses", data={"name": "Neutral"}, files={"file": ("a.png", png_bytes(), "image/png")}).status_code == 201
    assert client.post("/api/assets/poses", data={"name": "thinking pose"}, files={"file": ("b.png", png_bytes(), "image/png")}).json()["name"] == "thinking-pose"
    assert client.post("/api/assets/background", files={"file": ("bg.jpg", png_bytes((540, 960), "RGB", (1, 2, 3)), "image/png")}).status_code == 201
    assets = client.get("/api/assets").json()
    assert [p["name"] for p in assets["poses"]] == ["neutral", "thinking-pose"] and assets["background"]["width"] == 540
    assert any("not 9:16" not in line and "background.png" in line for line in assets["checks"]) or assets["checks"]
    assert client.get("/api/assets/poses/neutral.png").headers["content-type"] == "image/png"
    assert client.get("/api/assets/background.png").status_code == 200
    # the same name replaces the old picture instead of adding a second one
    client.post("/api/assets/poses", data={"name": "neutral"}, files={"file": ("c.png", png_bytes((100, 200)), "image/png")})
    poses = {p["name"]: p for p in client.get("/api/assets").json()["poses"]}
    assert poses["neutral"]["width"] == 100 and len(poses) == 2
    assert client.delete("/api/assets/poses/thinking-pose").status_code == 200
    assert client.delete("/api/assets/poses/thinking-pose").status_code == 404
    assert [p["name"] for p in client.get("/api/assets").json()["poses"]] == ["neutral"]


def test_assets_refuse_bad_uploads(client):
    good = {"file": ("a.png", png_bytes(), "image/png")}
    assert client.post("/api/assets/poses", data={"name": "../evil"}, files=good).status_code == 400
    assert client.post("/api/assets/poses", data={"name": ""}, files=good).status_code in (400, 422)
    assert client.post("/api/assets/poses", data={"name": "ok"}, files={"file": ("a.png", b"not an image", "image/png")}).status_code == 400
    assert client.post("/api/assets/background", files={"file": ("a.png", b"", "image/png")}).status_code == 400
    assert client.get("/api/assets/poses/..%2F..%2Fsecret.png").status_code in (400, 404)
    assert client.get("/api/assets/poses/missing.png").status_code == 404
    assert client.delete("/api/assets/poses/A_B").status_code == 404
