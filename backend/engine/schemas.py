# WHAT: The data shapes passed between engine steps: MediaInfo, Segment, Transcript.
# WHY:  Each step saves its result as a JSON file and the next step reads it back.
#       Validated shapes mean a broken step fails early with a clear message instead of
#       a confusing crash three steps later.
# HOW:  Plain Pydantic classes. Add a new class here whenever a new step produces data.

from typing import Literal

from pydantic import BaseModel, Field

from app.enums import OutputType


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


# ---- step 3: source analysis -------------------------------------------------
# The LLM must return exactly this shape. Pydantic rejects anything else, and the
# analysis step adds a second check (every quote must really be in the transcript).


class Claim(BaseModel):
    id: str = Field(description="short id like c1, c2")
    quoted_text: str = Field(description="exact words copied from the transcript")
    normalised_text: str = Field(description="the claim restated clearly in one sentence")
    claim_type: Literal["factual", "opinion", "question"]
    needs_research: bool = Field(description="true only if it is a checkable factual claim")
    confidence: float = Field(ge=0, le=1)
    # filled in by our code, never by the LLM, by matching the quote to transcript segments
    start: float | None = None
    end: float | None = None


class Analysis(BaseModel):
    main_topic: str
    neutral_summary: str = Field(description="what the clip says, without judging it")
    claims: list[Claim]
    suggested_output_types: list[OutputType]
    unclear_parts: list[str] = []


# ---- step 4: research ------------------------------------------------------------
# What the LLM may return when judging evidence: only an id, a stance and a note.
# It can never return verse or hadith TEXT. The text always comes from the database.


class AssessedItem(BaseModel):
    evidence_id: str = Field(description="copied exactly from the list, like quran:2:185")
    stance: Literal["supports", "contradicts", "partially_supports", "relevant_context", "not_relevant"]
    relevance_note: str = Field(max_length=500, description="one or two plain sentences")


class Assessment(BaseModel):
    items: list[AssessedItem]


class EvidenceItem(BaseModel):
    id: str
    kind: Literal["quran", "hadith"]
    reference: str  # e.g. "Quran 2:185" or "Sahih al-Bukhari 39"
    arabic: str
    translation: str
    credit: str  # who must be credited when this is shown
    stance: str
    relevance_note: str
    verification: str = "text_from_database"


class TargetResult(BaseModel):
    target: str
    outcome: Literal["evidence_found", "insufficient_evidence"]
    evidence: list[EvidenceItem] = []


class ResearchResult(BaseModel):
    skipped: bool = False
    reason: str = ""
    targets: list[TargetResult] = []
    warnings: list[str] = []
