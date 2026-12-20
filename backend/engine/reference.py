# WHAT: Gets the text of an example video: from a YouTube link (its captions) or from a
#       transcript file you saved (.txt, .srt, .vtt).
# WHY:  The playbook distiller needs text, and an LLM cannot watch video. Captions are
#       the free and fast route. Some videos have no captions or YouTube may block the
#       request, so a saved file is always the fallback (you can also make one with
#       Whisper from audio you have).
# HOW:  fetch_transcript(source) decides by looking at the source: a file path that
#       exists is read and cleaned (timestamps and cue numbers removed); a YouTube link
#       is turned into a video id and sent to the youtube-transcript-api package. The
#       package changed its API between versions, so both styles are handled. Network
#       problems become a clear EngineError that tells you what to do instead.

import re
from pathlib import Path

from engine.errors import EngineError

YOUTUBE_ID = re.compile(r"(?:v=|youtu\.be/|shorts/|embed/)([A-Za-z0-9_-]{11})")


def clean_caption_text(raw: str) -> str:
    """Remove srt/vtt timestamps, cue numbers, WEBVTT header and tags, keep spoken words."""
    lines = []
    for line in raw.splitlines():
        line = line.strip()
        if not line or line.upper().startswith("WEBVTT") or re.fullmatch(r"\d+", line):
            continue
        if "-->" in line:
            continue
        line = re.sub(r"<[^>]+>", "", line)
        lines.append(line)
    return " ".join(lines)


def youtube_id(link: str) -> str | None:
    m = YOUTUBE_ID.search(link)
    return m.group(1) if m else None


def fetch_youtube_captions(video_id: str) -> str:
    try:
        import youtube_transcript_api as yta
    except ImportError:
        raise EngineError("youtube-transcript-api is not installed. Run: pip install -r requirements-engine.txt")
    try:
        api = getattr(yta, "YouTubeTranscriptApi")
        if hasattr(api, "get_transcript"):  # older versions
            parts = api.get_transcript(video_id, languages=["en"])
            return " ".join(p["text"] for p in parts)
        parts = api().fetch(video_id, languages=["en"])  # newer versions
        return " ".join(p.text for p in parts)
    except Exception as e:
        raise EngineError(
            f"Could not get captions for this video ({type(e).__name__}). It may have no English captions, "
            "or YouTube blocked the request. Save the transcript to a .txt file and pass that file instead."
        )


def fetch_transcript(source: str) -> str:
    path = Path(source)
    if path.exists():
        text = clean_caption_text(path.read_text(encoding="utf-8", errors="replace"))
    else:
        video_id = youtube_id(source)
        if not video_id:
            raise EngineError(f"'{source}' is neither an existing file nor a YouTube link.")
        text = fetch_youtube_captions(video_id)
    text = " ".join(text.split())
    if len(text.split()) < 50:
        raise EngineError("That transcript is too short to learn from (under 50 words).")
    return text
