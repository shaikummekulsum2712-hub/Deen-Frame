# WHAT: Step 1 (ingest). Reads facts about a media file with ffprobe and extracts the
#       audio track as a 16 kHz mono WAV file, which is what Whisper wants.
# WHY:  We must check a file is really a usable video before spending time on AI steps,
#       and we need clean audio for transcription.
# HOW:  FFmpeg and ffprobe are normal programs. Python starts them with subprocess.run,
#       exactly like typing the command in a terminal, and reads what they print.
#       If a command fails we raise EngineError with the last lines of ffmpeg's message.

import json
import shutil
import subprocess
from pathlib import Path

from engine.schemas import MediaInfo


class EngineError(Exception):
    """A readable error from any engine step (shown to the user, no stack trace needed)."""


def _run(cmd: list[str]) -> str:
    if shutil.which(cmd[0]) is None:
        raise EngineError(f"{cmd[0]} is not installed or not on PATH. Install FFmpeg first.")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        tail = "\n".join(result.stderr.strip().splitlines()[-4:])
        raise EngineError(f"{cmd[0]} failed: {tail}")
    return result.stdout


def _parse_fps(rate: str) -> float | None:
    # ffprobe gives frame rate as a fraction like "30000/1001"
    try:
        top, bottom = rate.split("/")
        return round(int(top) / int(bottom), 2) if int(bottom) else None
    except (ValueError, AttributeError):
        return None


def probe(path: Path) -> MediaInfo:
    if not Path(path).exists():
        raise EngineError(f"File not found: {path}")
    out = _run([
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", str(path),
    ])
    data = json.loads(out)
    streams = data.get("streams", [])
    video = next((s for s in streams if s["codec_type"] == "video"), None)
    audio = next((s for s in streams if s["codec_type"] == "audio"), None)
    duration = float(data.get("format", {}).get("duration", 0) or 0)
    if duration <= 0:
        raise EngineError("Could not read a duration from this file. Is it a valid video?")
    return MediaInfo(
        duration=duration,
        has_video=video is not None,
        has_audio=audio is not None,
        width=video.get("width") if video else None,
        height=video.get("height") if video else None,
        fps=_parse_fps(video.get("avg_frame_rate", "")) if video else None,
    )


def extract_audio(video: Path, out_wav: Path) -> Path:
    info = probe(video)
    if not info.has_audio:
        raise EngineError("The uploaded file does not contain an audio track.")
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    # -vn = drop video, -ac 1 = mono, -ar 16000 = 16 kHz, -y = overwrite old file
    _run(["ffmpeg", "-y", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000", str(out_wav)])
    return out_wav
