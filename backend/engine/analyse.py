# WHAT: Step 3 (analyse). Reads the transcript and produces a structured Analysis:
#       main topic, neutral summary, claims, and suggested output types.
# WHY:  The user reviews this before anything else is generated, and the rest of the
#       pipeline (research, script) works from these claims. Two safeguards matter:
#         - Meaning check: every claim's quote must really appear in the transcript.
#           Valid JSON can still be wrong (lesson 2.4), and a made-up quote would make
#           the whole video misrepresent the speaker.
#         - Timestamps come from OUR code matching the quote to the transcript segments,
#           not from the LLM, because LLMs are bad at timing.
# HOW:  analyse() builds the prompt and calls call_structured() with a check function.
#       The prompt tells the model to stay neutral and not to treat every sentence as a
#       claim. After validation, add_timestamps() fills in start/end for each claim.

import re

from engine.llm import call_structured
from engine.schemas import Analysis, Transcript

SYSTEM = """TASK: ANALYSE
You analyse a transcript of a short video clip.
Rules:
- Be neutral. Do NOT assume the speaker is wrong or right.
- Do not treat every sentence as a claim. Separate factual claims from opinions and questions.
- Mark needs_research true ONLY for factual claims that could be checked against sources.
- quoted_text must be copied EXACTLY from the transcript, word for word.
- Keep any verse, chapter or hadith numbers the speaker mentioned exactly as spoken in normalised_text,
  even if they look wrong (speech-to-text mishears numbers). Say so in unclear_parts.
- The transcript has NO speaker labels. If it looks like a conversation or debate, infer the speakers
  from the content (who asks, who answers, who objects), call them Speaker A, Speaker B, and say what each
  argues in speakers. If you cannot tell who said something, say so in unclear_parts. Never attribute a
  claim to the wrong side.
- main_claim: the one claim that matters most to answer. weakest_point: the single weakest step in the
  argument being answered (a confusion of terms, a leap, a false premise), in your own words.
  terms_to_clarify: words the speakers use loosely or mix up. Leave these empty if there is nothing real.
- Leave start and end empty.
- suggested_output_types may only contain values from this exact list: respectful_rebuttal,
  fact_check, educational_explanation, myth_vs_fact, commentary, summary.
- claim_type is exactly one of: factual, opinion, question. confidence is a number from 0 to 1
  (for example 0.8, never 80). needs_research is true or false.
- List at most 6 claims, the most important ones.
- Suggest output types that fit the content (a summary or educational explanation is often
  better than a rebuttal).
Domain: {domain}"""


def _norm(text: str) -> str:
    # lowercase, drop punctuation, collapse spaces, so small formatting differences don't matter
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def add_timestamps(analysis: Analysis, transcript: Transcript) -> Analysis:
    # build one long normalised text and remember where each segment sits inside it
    spans, joined = [], ""
    for seg in transcript.segments:
        text = _norm(seg.text)
        start_char = len(joined)
        joined += text + " "
        spans.append((start_char, len(joined), seg))
    for claim in analysis.claims:
        quote = _norm(claim.quoted_text)
        pos = joined.find(quote)
        claim.start = claim.end = None
        if pos == -1:
            continue
        hit = [seg for s, e, seg in spans if e > pos and s < pos + len(quote)]
        if hit:
            claim.start, claim.end = hit[0].start, hit[-1].end
    return analysis


def analyse(transcript: Transcript, llm, domain: str = "islamic"):
    full = _norm(transcript.full_text)

    def check(result: Analysis):
        ids = [c.id for c in result.claims]
        if len(ids) != len(set(ids)):
            raise ValueError("claim ids must be unique")
        for c in result.claims:
            if _norm(c.quoted_text) not in full:
                raise ValueError(
                    f"claim {c.id}: quoted_text is not in the transcript. Copy the speaker's exact words."
                )

    user = "Transcript:\n" + "\n".join(f"[{s.start:.1f}-{s.end:.1f}] {s.text}" for s in transcript.segments)
    result, info = call_structured(
        llm, Analysis, SYSTEM.format(domain=domain), user, check=check
    )
    return add_timestamps(result, transcript), info
