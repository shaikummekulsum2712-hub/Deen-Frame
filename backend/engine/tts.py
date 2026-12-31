# WHAT: Step 7 (voice). Turns every scene's spoken text into an audio file and records the REAL
#       length of each file.
# WHY:  The script only had estimated seconds (words / speed). The video must follow the actual
#       audio, so after this step every scene's "seconds" is the real duration. Providers:
#         edge  = Microsoft's online neural voices through the free edge-tts package. No key, no
#                 money, but it needs internet and is not an official API (it could change).
#         mock  = silent audio of the estimated length, to test the whole pipeline offline.
# HOW:  run_voice() loops over the timeline's scenes (clip moments are skipped: they keep their own sound). Each audio file is named with a hash of
#       (provider, voice, rate, text), so running again with unchanged text re-uses the file
#       and a changed sentence only re-generates that one scene. Verse scenes speak only the
#       English text (the Arabic is shown, not read). The network call is retried a few times.

import asyncio
import hashlib
import re
import time
import wave
from pathlib import Path

from app.config import settings
from engine.errors import EngineError
from engine.media import probe
from engine.schemas import ScriptScene

RETRIES = 3
MOCK_WORDS_PER_SECOND = 2.5


def spoken_text(text: str) -> str:
    """What the voice should read: no square-bracket translator notes, no stray spaces."""
    return " ".join(re.sub(r"[\[\]]", "", text).split())


def _mock_audio(text: str, path: Path):
    seconds = max(0.8, len(text.split()) / MOCK_WORDS_PER_SECOND)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(22050)
        w.writeframes(b"\x00\x00" * int(22050 * seconds))


def _edge_audio(text: str, path: Path):
    import edge_tts

    async def go():
        await edge_tts.Communicate(text, settings.tts_voice, rate=settings.tts_rate).save(str(path))

    last = None
    for attempt in range(1, RETRIES + 1):
        try:
            asyncio.run(go())
            if path.exists() and path.stat().st_size > 0:
                return
            last = RuntimeError("the service returned no audio")
        except Exception as e:
            last = e
        time.sleep(2 * attempt)
    raise EngineError(
        f"edge-tts could not make audio (it needs internet and Microsoft's online voice service): {type(last).__name__}: {str(last)[:150]}. "
        "Check your connection and the voice name (TTS_VOICE), or run with --tts mock to test without a voice.")


def run_voice(scenes: list[ScriptScene], out_dir: Path, provider: str = "mock") -> tuple[list[ScriptScene], dict]:
    if provider not in ("mock", "edge"):
        raise EngineError(f"Unknown TTS provider '{provider}'. Use mock or edge.")
    if provider == "edge":
        try:
            import edge_tts  # noqa: F401
        except ImportError:
            raise EngineError("edge-tts is not installed. Run: pip install edge-tts")
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = "wav" if provider == "mock" else "mp3"
    made = reused = 0
    for n, scene in enumerate(scenes):
        if scene.kind == "claim":  # the original clip brings its own sound and length
            continue
        text = spoken_text(scene.text)
        key = hashlib.sha1(f"{provider}|{settings.tts_voice}|{settings.tts_rate}|{text}".encode()).hexdigest()[:8]
        path = out_dir / f"scene_{n:02d}_{key}.{ext}"
        if path.exists() and path.stat().st_size > 0:
            reused += 1
        else:
            (_mock_audio if provider == "mock" else _edge_audio)(text, path)
            made += 1
        scene.audio = str(path)
        scene.seconds = round(probe(path).duration, 2)  # the real length replaces the estimate
    voice = f"edge:{settings.tts_voice}" if provider == "edge" else "mock"
    return scenes, {"model": voice, "status": "ok", "attempts": 1, "retries": 0,
                    "note": f"{made} new, {reused} reused"}
