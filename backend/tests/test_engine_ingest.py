# WHAT: Tests for engine steps 1-2: probing a file, extracting audio, mock transcription,
#       and the full run with the mock provider.
# WHY:  These steps run FFmpeg, so a test that makes a tiny real video catches problems
#       like a missing audio track or a wrong sample rate.
# HOW:  The fixtures ask FFmpeg itself to generate 2-second test clips (a colour test
#       pattern plus a beep, and a second one with no sound). Needs ffmpeg on PATH.
#       Run with:  pytest

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from engine.media import EngineError, extract_audio, probe
from engine.run import run_pipeline
from engine.transcribe import _faster_whisper, transcribe


def make_clip(path, with_audio=True):
    cmd = ["ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc=duration=2:size=320x240:rate=25"]
    if with_audio:
        cmd += ["-f", "lavfi", "-i", "sine=frequency=440:duration=2"]
    cmd += ["-pix_fmt", "yuv420p", str(path)]
    subprocess.run(cmd, capture_output=True, check=True)
    return path


@pytest.fixture()
def clip(tmp_path):
    return make_clip(tmp_path / "sample.mp4")


def test_probe_reads_video_facts(clip):
    info = probe(clip)
    assert info.has_video and info.has_audio
    assert (info.width, info.height) == (320, 240)
    assert info.fps == 25.0
    assert 1.5 < info.duration < 2.5


def test_probe_missing_file():
    with pytest.raises(EngineError):
        probe("does_not_exist.mp4")


def test_probe_rejects_non_video(tmp_path):
    bad = tmp_path / "fake.mp4"
    bad.write_text("this is not a video")
    with pytest.raises(EngineError):
        probe(bad)


def test_extract_audio_makes_16k_mono_wav(clip, tmp_path):
    wav = extract_audio(clip, tmp_path / "out" / "audio.wav")
    assert wav.exists()
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=sample_rate,channels",
         "-of", "csv=p=0", str(wav)],
        capture_output=True, text=True,
    ).stdout.strip()
    assert out == "16000,1"


def test_extract_audio_fails_clearly_without_audio_track(tmp_path):
    silent = make_clip(tmp_path / "silent.mp4", with_audio=False)
    with pytest.raises(EngineError, match="audio track"):
        extract_audio(silent, tmp_path / "audio.wav")


def test_mock_transcript_shape(tmp_path):
    t = transcribe(tmp_path / "whatever.wav", provider="mock")
    assert t.language == "en"
    assert t.segments[0].start == 0.0
    assert t.full_text.startswith("Some people say")


def test_faster_whisper_falls_back_when_gpu_fails_during_transcription(monkeypatch, tmp_path, capsys):
    devices = []

    class FakeWhisperModel:
        def __init__(self, model_size, device, compute_type):
            devices.append(device)
            self.device = device

        def transcribe(self, audio, beam_size, vad_filter):
            def segments():
                if self.device == "cuda":
                    raise RuntimeError("Library cublas64_12.dll is not found")
                yield SimpleNamespace(start=0, end=1, text=" CPU transcript ")

            return segments(), SimpleNamespace(language="en")

    monkeypatch.setitem(
        sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=FakeWhisperModel)
    )

    result = _faster_whisper(tmp_path / "audio.wav", "small")

    assert devices == ["cuda", "cpu"]
    assert result.full_text == "CPU transcript"
    assert "falling back to CPU" in capsys.readouterr().err


def test_unknown_provider_is_a_clear_error(tmp_path):
    with pytest.raises(EngineError, match="Unknown"):
        transcribe(tmp_path / "x.wav", provider="nope")


def test_full_run_writes_all_files(clip, tmp_path):
    final = run_pipeline(clip, tmp_path / "runs", asr="mock", llm="mock")
    run_dir = Path(final["run_dir"])
    assert run_dir.is_absolute()
    for name in ("info.json", "audio.wav", "transcript.json", "analysis.json", "trace.json"):
        assert (run_dir / name).exists()
