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


class Speaker(BaseModel):
    label: str = Field(description="Speaker A, Speaker B ...")
    position: str = Field(description="what this person argues, in one sentence")


class Analysis(BaseModel):
    main_topic: str
    neutral_summary: str = Field(description="what the clip says, without judging it")
    claims: list[Claim]
    suggested_output_types: list[OutputType]
    unclear_parts: list[str] = []
    # debate understanding (optional so older saved analysis.json files still load)
    speakers: list[Speaker] = Field(default=[], description="who argues what; the transcript has no speaker labels")
    main_claim: str = Field(default="", description="the one claim that matters most to answer")
    weakest_point: str = Field(default="", description="the weakest step in the argument being answered")
    terms_to_clarify: list[str] = Field(default=[], description="words the debate uses loosely or mixes up")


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


# ---- step 5: playbooks (how good videos answer a type of question) --------------------
# Distilled from example videos by an LLM. It holds MOVES and STRUCTURE in the distiller's
# own words, never the speaker's sentences, and the speaker's factual claims are stored
# only so they can be verified later. They are never reused as facts.


class Playbook(BaseModel):
    question_type: str = Field(description="short snake_case label, like women_and_hijab")
    title: str = Field(max_length=200)
    the_question: str = Field(description="the challenge being answered, stated generally in one sentence")
    verdict_style: str = Field(description="how the answer states its conclusion at the start")
    premise_breaks: list[str] = Field(description="hidden assumptions in the question that the answer attacks")
    concession: str = Field(description="the honest point the answer admits before turning")
    reasoning_moves: list[str] = Field(description="analogies and common-sense arguments, described in your own words")
    hooks: list[str] = Field(description="ways to open, described not quoted")
    punchlines: list[str] = Field(description="ways to close, described not quoted")
    tone_notes: str
    factual_claims_made: list[str] = Field(default=[], description="facts the speaker asserted, kept only for later verification")


# ---- step 6: script ------------------------------------------------------------------


class PlanPoint(BaseModel):
    id: str = Field(description="p1, p2, ...")
    kind: Literal["fact", "reasoning", "belief", "concession", "background"]
    idea: str = Field(max_length=400, description="the point in one or two plain sentences")
    evidence_ids: list[str] = Field(default=[], description="from the evidence list; required for fact points")


class ScriptPlan(BaseModel):
    verdict: str = Field(max_length=300, description="the answer in one plain sentence")
    hook: str = Field(max_length=200, description="the first spoken line, at most about 20 words")
    points: list[PlanPoint]
    punchline: str = Field(max_length=300)


class Unsupported(BaseModel):
    sentence: str = Field(description="copied exactly from the script")
    why: str


class Audit(BaseModel):
    unsupported: list[Unsupported] = []


class Cutaway(BaseModel):
    start: float
    end: float
    text: str


class Cutaways(BaseModel):
    class Item(BaseModel):
        scene: int = Field(description="index of a talk scene")
        segments: list[int] = Field(description="indexes of transcript segments to show")

    items: list[Item] = []


class ScriptScene(BaseModel):
    kind: Literal["talk", "verse", "claim"]  # claim = a moment of the ORIGINAL clip played with its own sound (video step only)
    text: str  # what is spoken. For a verse scene this is the translation from the database.
    seconds: float
    evidence_id: str | None = None
    reference: str | None = None  # shown on screen, e.g. "Quran 2:256"
    arabic: str | None = None  # shown on screen
    credit: str | None = None  # shown on screen / in the description
    full_text: str | None = None  # whole translation shown on screen when only an excerpt is spoken
    verify: list[str] = []  # things a human must check before publishing (talk scenes)
    cutaways: list[Cutaway] = []  # moments of the original clip to show during this scene
    audio: str | None = None  # path of this scene's narration (set by the voice step)
    frame_at: float | None = None  # reply scenes: second of the original clip whose still frame is shown at the top
    pose: str | None = None  # name of the character picture to show (a file in storage/assets/characters)
    role: Literal["intro", "bridge", "outro"] | None = None  # framing lines added around the script by the video step


class Script(BaseModel):
    mode: str
    verdict: str
    scenes: list[ScriptScene]
    total_seconds: float
    target_seconds: int
    playbooks_used: list[str]
    used_general_playbook: bool
    needs_review: list[str] = []  # sentences the audit could not support
    warnings: list[str] = []
    status: str = "needs_review"


# ---- step 6 (manual): the script written by ChatGPT and pasted back -----------------------


class ManualScene(BaseModel):
    kind: Literal["talk", "verse"]
    text: str = ""  # talk scenes: the spoken words. Verse scenes: leave empty, the database text is used.
    evidence_id: str | None = None  # verse scenes: copied from the evidence list
    excerpt: str | None = None  # verse scenes: optional exact words of a long verse to read aloud
    pose: str | None = None  # talk scenes: a pose name from the list in the prompt
    seconds: float | None = None  # ChatGPT's own estimate; the engine recomputes it from the words
    verify: list[str] = []  # talk scenes: things a human must check (facts not in our sources)
    cutaways: list[int] = []  # talk scenes: indexes of original-clip segments to show


class ManualScript(BaseModel):
    verdict: str
    scenes: list[ManualScene]
