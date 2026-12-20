# WHAT: Playbooks. A playbook is how a good video answers ONE TYPE of question: which hidden
#       assumptions it attacks, what it honestly concedes, which analogies it uses, how it
#       opens and closes. This file distils a playbook from an example transcript, saves it,
#       and finds the closest ones for a new question.
# WHY:  The script writer sounds convincing when it is shown how real explainers structure an
#       answer. But the examples' wording must not be copied (plagiarism) and their factual
#       claims must not be trusted (we saw several with no sources). So a playbook keeps only
#       MOVES in fresh words. The distiller is checked by code: no run of 8 or more words may
#       match the transcript. If no playbook fits a new question, a general one is used, so
#       a gap in the library never blocks a video.
# HOW:  distill(text, llm) asks the LLM for a Playbook (generate -> validate -> repair, with
#       the copy check). save_playbook() stores it with a meaning vector made from the
#       question it answers. find_playbooks() compares the new question's vector with every
#       saved playbook in Python (the table is tiny, so no vector index) and returns the best
#       ones above MIN_SCORE, plus a warning when none fit. MIN_SCORE is a starting guess for
#       the fastembed model: tune it after seeing real scores.

import re

from sqlalchemy.exc import SQLAlchemyError

from app import database
from app.models import PlaybookRow
from engine.embed import embed_query, embed_texts
from engine.llm import call_structured
from engine.schemas import Playbook
from engine.textcheck import shared_run

MIN_SCORE = 0.45
MAX_WORDS_FOR_DISTILL = 5000  # keeps the request inside the free-tier token limit
COPY_RUN = 8

GENERAL_PLAYBOOK = Playbook(
    question_type="general",
    title="General structure for answering a challenge",
    the_question="Any challenge or accusation about Islam.",
    verdict_style="State the answer in the first line, plainly, before explaining.",
    premise_breaks=["Find the hidden assumption inside the question and question that first."],
    concession="Admit the one thing the other side gets right, then say 'that said' and turn.",
    reasoning_moves=[
        "Turn the logic back on itself with a fair comparison from everyday life.",
        "Separate what the religion teaches from what some people or cultures do.",
        "Separate the question 'is it commanded?' from 'may it be forced?'.",
    ],
    hooks=["Open by stating that the claim falls apart, then promise to show why."],
    punchlines=["Close on a short question or line that hands the viewer the real issue."],
    tone_notes="Confident, warm, direct, talking to the viewer. Never mocking.",
)


def _distill_system() -> str:
    return """TASK: DISTILL
You study the transcript of a video where a speaker answers a challenge or question about Islam.
Extract a PLAYBOOK: the structure and reasoning moves, so another writer can answer similar
questions in completely different words.
Rules:
- Describe every move in your OWN words. Never copy sentences or phrases from the transcript.
  No run of 8 or more consecutive words may match it.
- question_type: a short snake_case label for the kind of question (women_and_hijab, quran_authorship).
- factual_claims_made: factual statements the speaker asserted. They are only recorded so they
  can be verified later. Keep each short.
- At most 5 short items in each list."""


def distill(transcript: str, llm):
    words = transcript.split()
    text = " ".join(words[:MAX_WORDS_FOR_DISTILL])

    def check(pb: Playbook):
        if not re.fullmatch(r"[a-z][a-z0-9_]{2,59}", pb.question_type):
            raise ValueError("question_type must be snake_case letters, digits and underscores")
        everything = " ".join([
            pb.title, pb.the_question, pb.verdict_style, pb.concession, pb.tone_notes,
            *pb.premise_breaks, *pb.reasoning_moves, *pb.hooks, *pb.punchlines,
        ])
        hit = shared_run(text, everything, COPY_RUN)
        if hit:
            raise ValueError(f"you copied the speaker's words ('{hit}'). Describe the move in your own words.")

    return call_structured(llm, Playbook, _distill_system(), "Transcript:\n" + text, check=check)


def search_text(pb: Playbook) -> str:
    # what the playbook is ABOUT: used to make its meaning vector
    return f"{pb.the_question} {pb.title} " + " ".join(pb.premise_breaks)


def save_playbook(pb: Playbook, source_url: str | None = None, provider: str | None = None) -> int:
    vector = embed_texts([search_text(pb)], provider)[0]
    with database.SessionLocal() as db:
        row = PlaybookRow(
            question_type=pb.question_type, title=pb.title, source_url=source_url,
            playbook=pb.model_dump(), embedding=vector,
        )
        db.add(row)
        db.commit()
        return row.id


def list_playbooks() -> list[PlaybookRow]:
    with database.SessionLocal() as db:
        return db.query(PlaybookRow).order_by(PlaybookRow.id).all()


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5 or 1.0
    nb = sum(y * y for y in b) ** 0.5 or 1.0
    return dot / (na * nb)


def find_playbooks(query: str, k: int = 2, min_score: float = MIN_SCORE, provider: str | None = None):
    """Return (playbooks, warnings). An empty list means: use the general playbook."""
    try:
        with database.SessionLocal() as db:
            rows = db.query(PlaybookRow).all()
    except SQLAlchemyError:
        return [], ["The playbook library could not be read (database or table missing). Used the general structure."]
    if not rows:
        return [], ["The playbook library is empty. Used the general structure."]
    q = embed_query(query, provider)
    scored = sorted(((_cosine(q, r.embedding), r) for r in rows if r.embedding), key=lambda t: -t[0])
    chosen = [(s, r) for s, r in scored[:k] if s >= min_score]
    if not chosen:
        best = f"{scored[0][0]:.2f}" if scored else "n/a"
        return [], [f"No saved playbook matched this question (best score {best}, needs {min_score}). Used the general structure."]
    return [Playbook(**r.playbook) for _, r in chosen], []


def playbook_text(pb: Playbook) -> str:
    lines = [
        f"Type: {pb.question_type}",
        f"How it states the verdict: {pb.verdict_style}",
        "Premises it attacks: " + "; ".join(pb.premise_breaks),
        f"Its honest concession: {pb.concession}",
        "Reasoning moves: " + "; ".join(pb.reasoning_moves),
        "Ways to open: " + "; ".join(pb.hooks),
        "Ways to close: " + "; ".join(pb.punchlines),
        f"Tone: {pb.tone_notes}",
    ]
    return "\n".join(lines)
