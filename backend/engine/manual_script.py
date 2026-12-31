# WHAT: The "manual" script step. Instead of a free API model, YOU take the prompt packet this file
#       writes, paste it into ChatGPT, and paste ChatGPT's JSON reply back. This file then checks
#       the reply with the same safety rules as the automatic script step and builds the Script.
# WHY:  Free API models write weak scripts and hit limits; ChatGPT writes well. But ChatGPT can
#       invent verse wording and statistics, so its answer is DATA to check, never trusted text.
#       Verse and hadith text always comes from our database: ChatGPT only names the id.
#       The timeline (seconds per scene) is computed here from the words, not taken from ChatGPT.
# HOW:  build_packet()      -> text for ChatGPT: the clip's analysis, the real evidence, the
#                              playbook, the rules, the transcript segments, the JSON format.
#       parse_reply()       -> strips ``` fences, parses and validates the JSON shape.
#       check_reply()       -> returns a LIST of all problems (so one fix round is enough).
#       build_manual_script -> scenes with timings + the Script object (same one the next steps use).
#       fix_message()       -> text to paste back to ChatGPT when problems were found.

import json
import re

from pydantic import ValidationError

from engine.playbooks import GENERAL_PLAYBOOK, playbook_text
from engine.schemas import Analysis, Cutaway, ManualScript, Script, ScriptScene
from engine.script import (
    EVIDENCE_COPY_RUN, LONG_EVIDENCE_WORDS, MAX_BACKGROUND, MAX_CUTAWAY_SEGMENTS, MAX_SCRIPT_EVIDENCE,
    MODE_RULES, MODES, SHORTS_LIMIT_SECONDS, SPOKEN_EXCERPT_WORDS, TALK_WORDS_PER_SECOND, VERSE_PAUSE_SECONDS,
    VERSE_WORDS_PER_SECOND, collect_evidence, debate_block, evidence_listing, split_into_beats,
)
from engine.style import PERSONA
from engine.textcheck import exact_excerpt, numbers_in, shared_run

PACKET_RULES = """You are the scriptwriter for a short vertical video on a Muslim educational channel that answers a clip.
{persona}

RULES (my program checks every one of them and will send the mistakes back to you):
1. Mode: {mode_rules}
2. Use 4 to 8 ideas. Include exactly one honest concession to the other side and at least one common-sense/analogy idea.
3. Sourced facts: ONLY from the EVIDENCE list below, at most {max_evidence} different ids. To show a verse or hadith, add a scene
   {{"kind": "verse", "evidence_id": "<id from the list>"}}. My video shows the Arabic and English from my database and reads it.
   NEVER type verse or hadith wording yourself, in quotes or as a close paraphrase, and never put verse numbers in a talk scene.
   For a long verse add "excerpt": the exact words (copied word for word from the evidence text) that should be read aloud.
4. Any history, scholar, or fact that is NOT in the evidence list is allowed at most {max_background} times, said carefully, and
   the talk scene must carry "verify": ["what a human should check"]. Never invent statistics, dates, quotes or scholar names.
5. Reasoning and analogies add no numbers, dates or names. Belief points are worded as "Muslims believe ...".
6. Write for the ear: short sentences, direct "you", natural spoken English, the answer first, one memorable closing line.
7. Length: about {words} words of talk in total (a little longer is fine). Each talk scene is one beat of at most {beat} words.
8. "cutaways": for talk scenes that answer a particular moment of the ORIGINAL clip, list up to 3 segment indexes from the
   segment list below (in the order said). Leave it empty when nothing in particular is being answered.
9. "seconds" is your estimate for the scene; I will recompute it, so do not spend effort on it.

REPLY WITH ONE JSON OBJECT ONLY (no explanation, no markdown), in exactly this shape:
{{
  "verdict": "the answer in one plain sentence",
  "scenes": [
    {{"kind": "talk", "text": "spoken words ...", "seconds": 5.0, "verify": [], "cutaways": [3, 4]}},
    {{"kind": "verse", "evidence_id": "quran:2:256", "excerpt": null, "seconds": 8.0}},
    {{"kind": "talk", "text": "closing line ...", "seconds": 4.0, "verify": [], "cutaways": []}}
  ]
}}"""


def word_budget(evidence: dict, target_seconds: int) -> int:
    """Words of talk left once the verses are read aloud (same idea as the automatic step)."""
    verse_seconds = min(len(evidence), MAX_SCRIPT_EVIDENCE) * (SPOKEN_EXCERPT_WORDS / VERSE_WORDS_PER_SECOND + VERSE_PAUSE_SECONDS)
    return max(60, int((target_seconds - verse_seconds) * TALK_WORDS_PER_SECOND))


def build_packet(analysis: Analysis, output_type: str, research: dict | None, playbooks: list,
                 transcript: dict | None, target_seconds: int = 90) -> str:
    mode = MODES.get(output_type, "verdict_first")
    evidence = collect_evidence(research)
    playbooks = playbooks or [GENERAL_PLAYBOOK]
    words = word_budget(evidence, target_seconds)
    segments = (transcript or {}).get("segments", [])[:MAX_CUTAWAY_SEGMENTS]
    clip = "\n".join(f"[{i}] ({s['start']:.1f}-{s['end']:.1f}s) {s['text'].strip()}" for i, s in enumerate(segments)) or "none"
    rules = PACKET_RULES.format(persona=PERSONA, mode_rules=MODE_RULES[mode], max_evidence=MAX_SCRIPT_EVIDENCE,
                                max_background=MAX_BACKGROUND, words=words, beat=35)
    return (f"{rules}\n\n=== WHAT THE CLIP IS ABOUT ===\n{debate_block(analysis)}\n\n"
            f"=== EVIDENCE (the only sourced facts you may use; the text is shown for your understanding, do not repeat it) ===\n"
            f"{evidence_listing(evidence)}\n\n"
            f"=== REFERENCE PLAYBOOK (structure only, never its facts) ===\n"
            f"{chr(10).join(playbook_text(p) for p in playbooks)}\n\n"
            f"=== ORIGINAL CLIP SEGMENTS (for cutaways) ===\n{clip}\n")


def parse_reply(raw: str) -> ManualScript:
    """Strip an outer code fence, parse the JSON and check its shape. Raises ValueError with a plain message."""
    text = raw.strip()
    fence = re.match(r"^```[a-zA-Z]*\s*(.*?)\s*```$", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("I could not find a JSON object in the reply. Reply with one JSON object only.")
    try:
        data = json.loads(text[start:end + 1])
    except json.JSONDecodeError as e:
        raise ValueError(f"The reply is not valid JSON ({e.msg} at line {e.lineno}). Reply with valid JSON only.")
    try:
        return ManualScript(**data)
    except ValidationError as e:
        problems = "; ".join(f"{'.'.join(str(x) for x in err['loc'])}: {err['msg']}" for err in e.errors()[:6])
        raise ValueError(f"The JSON has the wrong shape: {problems}")


def check_reply(reply: ManualScript, evidence: dict, n_segments: int, word_budget: int) -> list[str]:
    """Every rule, collected into one list of plain-language problems (empty = fine)."""
    problems = []
    talk_text = " ".join(s.text for s in reply.scenes if s.kind == "talk")
    allowed = set()
    for e in evidence.values():
        allowed |= numbers_in(e["reference"] + " " + e["translation"])
    used = []
    for n, s in enumerate(reply.scenes):
        if s.kind == "verse":
            if s.evidence_id not in evidence:
                problems.append(f"scene {n}: evidence_id '{s.evidence_id}' is not in the evidence list. Use only: {', '.join(evidence) or 'none'}.")
                continue
            used.append(s.evidence_id)
            if s.excerpt and not exact_excerpt(evidence[s.evidence_id]["translation"], s.excerpt):
                problems.append(f"scene {n}: the excerpt is not copied word for word from {s.evidence_id}. Copy a stretch exactly or use null.")
        else:
            if not s.text.strip():
                problems.append(f"scene {n}: a talk scene has no text.")
            for i in s.cutaways:
                if not 0 <= i < n_segments:
                    problems.append(f"scene {n}: cutaway segment {i} does not exist (valid 0 to {n_segments - 1}).")
            if len(s.cutaways) > 3:
                problems.append(f"scene {n}: at most 3 cutaway segments.")
    if len(set(used)) > MAX_SCRIPT_EVIDENCE:
        problems.append(f"{len(set(used))} different verses/hadith are used; use at most {MAX_SCRIPT_EVIDENCE}.")
    for item in evidence.values():
        hit = shared_run(item["translation"], talk_text, EVIDENCE_COPY_RUN)
        if hit:
            problems.append(f"a talk scene contains verse/hadith wording ('{hit}'). Remove it and use a verse scene instead.")
    extra = numbers_in(talk_text) - allowed
    if extra:
        problems.append(f"numbers that are not in the sources: {', '.join(sorted(extra))}. Write them as words or remove them.")
    talk_scenes = [s for s in reply.scenes if s.kind == "talk"]
    if not talk_scenes:
        problems.append("there are no talk scenes.")
    else:
        if sum(1 for s in talk_scenes if s.verify) > MAX_BACKGROUND:
            problems.append(f"more than {MAX_BACKGROUND} talk scenes carry 'verify' (unsourced facts). Use fewer.")
        if talk_scenes[-1].text.strip()[-1:] not in tuple(".!?\"'"):
            problems.append("the last talk scene ends in the middle of a sentence.")
        words = len(talk_text.split())
        if words < max(20, int(word_budget * 0.6)):
            problems.append(f"only {words} words of talk; aim for about {word_budget}.")
    return problems


def build_manual_script(reply: ManualScript, evidence: dict, transcript: dict | None, output_type: str,
                        target_seconds: int, playbooks: list, playbook_warnings: list[str]) -> Script:
    segments = (transcript or {}).get("segments", [])[:MAX_CUTAWAY_SEGMENTS]
    scenes, warnings = [], list(playbook_warnings)
    for s in reply.scenes:
        if s.kind == "verse":
            e = evidence[s.evidence_id]
            spoken = (exact_excerpt(e["translation"], s.excerpt) if s.excerpt else None) or e["translation"]
            words = len(spoken.split())
            if words > LONG_EVIDENCE_WORDS:
                warnings.append(f"{e['reference']} is long ({words} words) when read aloud. Consider an excerpt.")
            scenes.append(ScriptScene(
                kind="verse", text=spoken, evidence_id=e["id"], reference=e["reference"], arabic=e["arabic"],
                credit=e["credit"], full_text=e["translation"] if spoken != e["translation"] else None,
                seconds=round(words / VERSE_WORDS_PER_SECOND + VERSE_PAUSE_SECONDS, 1)))
            continue
        beats = split_into_beats(s.text)  # long speech becomes beat-sized scenes, like the automatic step
        for k, beat in enumerate(beats):
            last = k == len(beats) - 1
            scenes.append(ScriptScene(
                kind="talk", text=beat, seconds=round(len(beat.split()) / TALK_WORDS_PER_SECOND, 1),
                verify=list(s.verify) if last else [],
                cutaways=[Cutaway(start=segments[i]["start"], end=segments[i]["end"], text=segments[i]["text"].strip())
                          for i in sorted(set(s.cutaways))] if k == 0 else []))
    total = round(sum(x.seconds for x in scenes), 1)
    if total > SHORTS_LIMIT_SECONDS:
        warnings.append(f"Estimated length is {total}s, over the {SHORTS_LIMIT_SECONDS}s Shorts limit. Shorten it or split it into two videos.")
    return Script(
        mode=MODES.get(output_type, "verdict_first"), verdict=reply.verdict, scenes=scenes, total_seconds=total,
        target_seconds=target_seconds, playbooks_used=[p.question_type for p in playbooks],
        used_general_playbook=not playbooks, needs_review=[], warnings=warnings + [
            "Written by ChatGPT (manual step): facts are checked against our evidence, but read it once before publishing."])


def fix_message(problems: list[str]) -> str:
    lines = "\n".join(f"- {p}" for p in problems)
    return ("My program rejected your script. Fix ALL of these and reply with the complete corrected JSON object only "
            f"(same format, no explanation):\n{lines}\n")
