# WHAT: Tests for the LangGraph workflow: a full run with mock providers, and a run that
#       fails in the first step and must stop cleanly.
# WHY:  The graph is the heart of the engine. These tests prove that steps run in order,
#       that every step leaves a trace entry, and that one failed step stops the run
#       instead of letting later steps crash on missing data.
# HOW:  Real FFmpeg makes a tiny clip; mock ASR and mock LLM replace the AI services.

import json
import subprocess

from engine.run import run_pipeline
from engine.trace import format_trace


def make_clip(path, with_audio=True):
    cmd = ["ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc=duration=2:size=320x240:rate=25"]
    if with_audio:
        cmd += ["-f", "lavfi", "-i", "sine=frequency=440:duration=2"]
    cmd += ["-pix_fmt", "yuv420p", str(path)]
    subprocess.run(cmd, capture_output=True, check=True)
    return path


def test_full_run_with_mock_providers(tmp_path):
    clip = make_clip(tmp_path / "sample.mp4")
    final = run_pipeline(clip, tmp_path / "runs", asr="mock", llm="mock")
    assert "error" not in final
    assert [t["step"] for t in final["trace"]] == ["ingest", "transcribe", "analyse"]
    assert all(t["status"] == "ok" for t in final["trace"])
    assert final["analysis"]["main_topic"].startswith("Whether praying")
    run_dir = tmp_path / "runs" / "sample"
    for name in ("info.json", "audio.wav", "transcript.json", "analysis.json", "trace.json"):
        assert (run_dir / name).exists()
    saved_trace = json.loads((run_dir / "trace.json").read_text(encoding="utf-8"))
    assert saved_trace[0]["step"] == "ingest"
    assert saved_trace[0]["seconds"] >= 0


def test_failed_first_step_stops_the_run(tmp_path):
    silent = make_clip(tmp_path / "silent.mp4", with_audio=False)
    final = run_pipeline(silent, tmp_path / "runs")
    assert "audio track" in final["error"]
    # only the failed step ran; transcribe and analyse never started
    assert [t["step"] for t in final["trace"]] == ["ingest"]
    assert final["trace"][0]["status"] == "failed"
    assert "analysis" not in final


def test_trace_table_is_readable(tmp_path):
    clip = make_clip(tmp_path / "sample.mp4")
    final = run_pipeline(clip, tmp_path / "runs")
    table = format_trace(final["trace"])
    assert "ingest" in table and "analyse" in table and "money is not tracked" in table
