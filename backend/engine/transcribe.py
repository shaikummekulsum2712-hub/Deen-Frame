# WHAT: Step 2 (transcribe). Turns a WAV file into text with timestamps.
# WHY:  Every later step (analysis, script, source-clip selection) depends on knowing what
#       was said and when. The provider is a setting so we can test the whole pipeline
#       with a fake one and use the real one on a machine that has the model.
# HOW:  transcribe() picks a provider by name.
#         "mock"           returns a fixed sample transcript (no model needed, used in tests)
#         "faster-whisper" runs Whisper locally. Install: pip install -r requirements-engine.txt
#       The model downloads itself the first time. On a 4 GB GPU, "small" fits fine.
#       ASR is never perfect (Arabic words, names, noise), so the transcript is saved as
#       a file the user can edit before anything depends on it.

from pathlib import Path

from engine.media import EngineError
from engine.schemas import Segment, Transcript

MOCK_SEGMENTS = [
    Segment(start=0.0, end=4.0, text="Some people say that praying five times a day is too hard."),
    Segment(start=4.0, end=8.0, text="They think it takes too much time out of a busy life."),
]


def _mock(audio: Path) -> Transcript:
    full = " ".join(s.text for s in MOCK_SEGMENTS)
    return Transcript(language="en", full_text=full, segments=MOCK_SEGMENTS)


def _faster_whisper(audio: Path, model_size: str) -> Transcript:
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        raise EngineError(
            "faster-whisper is not installed. Run: pip install -r requirements-engine.txt"
        )
    # device="auto" uses the GPU if available, otherwise CPU. int8 keeps memory low.
    model = WhisperModel(model_size, device="auto", compute_type="int8")
    raw_segments, info = model.transcribe(str(audio), beam_size=5, vad_filter=True)
    segments = [
        Segment(start=round(s.start, 2), end=round(s.end, 2), text=s.text.strip())
        for s in raw_segments
    ]
    full = " ".join(s.text for s in segments)
    return Transcript(language=info.language, full_text=full, segments=segments)


def transcribe(audio: Path, provider: str = "mock", model_size: str = "small") -> Transcript:
    if provider == "mock":
        return _mock(audio)
    if provider == "faster-whisper":
        return _faster_whisper(audio, model_size)
    raise EngineError(f"Unknown transcription provider: {provider}")
