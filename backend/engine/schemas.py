# WHAT: The data shapes passed between engine steps: MediaInfo, Segment, Transcript.
# WHY:  Each step saves its result as a JSON file and the next step reads it back.
#       Validated shapes mean a broken step fails early with a clear message instead of
#       a confusing crash three steps later.
# HOW:  Plain Pydantic classes. Add a new class here whenever a new step produces data.

from pydantic import BaseModel


class MediaInfo(BaseModel):
    duration: float
    has_video: bool
    has_audio: bool
    width: int | None = None
    height: int | None = None
    fps: float | None = None


class Segment(BaseModel):
    start: float  # seconds from the start of the clip
    end: float
    text: str


class Transcript(BaseModel):
    language: str
    full_text: str
    segments: list[Segment]
