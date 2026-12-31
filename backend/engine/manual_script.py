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

PACKET_HEAD = """You are the scriptwriter for a short vertical video on a Muslim educational channel that answers a clip.
{persona}
Mode: {mode_rules}
Everything you need is below: first the material (what the clip is about, the only sourced evidence you may use, a structure
reference, the clip's segments), then my RULES, then the reply FORMAT. My program checks every rule and rejects the whole
script on any break, so read the RULES and the CHECKLIST before you answer."""

PACKET_RULES = """=== RULES (a break = the script is rejected) ===
HARD RULES
1. VERSES: show a verse or hadith ONLY as its own scene {{"kind": "verse", "evidence_id": "<id from the EVIDENCE list>"}}, at most {max_evidence}
   different ids. My video shows the Arabic and English from my database. NEVER type verse or hadith wording yourself (not in quotes,
   not a close paraphrase) and never write a verse number in a talk scene.
2. LONG VERSES: if the evidence text is longer than 40 words you MUST add "excerpt": a stretch of at most 25 words copied WORD FOR WORD
   from the evidence text, the part that proves your point. The full verse stays on screen; only the excerpt is read aloud.
   Reading a long verse in full makes the video far too long.
3. LENGTH: the video should be about {target} seconds. Talk is about 2.5 words per second, a verse excerpt about 10 seconds.
   Aim for about {words} words of talk in total across all talk scenes. If the scenes add up to over {limit} seconds I reject it.
4. NO INVENTED FACTS: no statistics, dates, numbers, quotes or scholar names unless they are in the EVIDENCE list. History or scholarship
   that is not in the list is allowed at most {max_background} times, said carefully, and that talk scene must carry
   "verify": ["what a human should check"]. Analogies and reasoning contain no numbers, dates or names.
5. TRANSCRIPT WARNING: the clip was transcribed by software that mishears numbers ("7157" or "chapter 540" are really 7:157 and 5:48).
   Never repeat a number from the clip. Refer to a verse by what it says ("the verse about the unlettered prophet").
6. CUTAWAYS: "cutaways" are indexes from the CLIP SEGMENTS list, up to 3 per talk scene, only moments that scene directly answers.
   Use each segment index at most ONCE in the whole script. Leave it [] when nothing in particular is answered.
7. Reply with ONE JSON object only. No words before or after it.

STRUCTURE AND STYLE
- Scene 1 is a talk scene that states your verdict in plain words. Do not begin it with And, But, So, Because or "Ever wondered".
  Never open as if mid-conversation.
- Use 4 to 8 ideas. Include exactly ONE honest concession to the other side, in the middle, never as the ending, and at least one
  common-sense argument or analogy. Do not repeat the same point in different words.
- Stand firmly behind your verdict. Explain WHY, like a confident, warm explainer. Belief points are worded "Muslims believe ...".
- The LAST scene is a talk scene with ONE memorable closing line (a punchline or a clear takeaway). It is not a concession.
- Write for the ear: short sentences, direct "you", natural spoken English. Each talk scene is one beat of at most {beat} words.
- Introduce a verse in the talk scene before it, then show it, then say in your own words why it matters. Do not read it twice.

NOTE: my program adds the greeting ("Assalamu alaikum, let's look at this video first"), the original clip itself and the sign-off
("Jazakallahu khairan...") around your script. Do NOT write a greeting or a sign-off. Scene 1 gives the verdict right after the viewer has watched the clip.

=== FORMAT ===
{{
  "verdict": "the answer in one plain sentence",
  "scenes": [
    {{"kind": "talk", "text": "spoken words ...", "pose": "explaining", "seconds": 5.0, "verify": [], "cutaways": [3, 4]}},
    {{"kind": "verse", "evidence_id": "quran:7:157", "excerpt": "exact words copied from the evidence text", "seconds": 9.0}},
    {{"kind": "talk", "text": "closing line ...", "pose": "neutral", "seconds": 4.0, "verify": [], "cutaways": []}}
  ]
}}
("seconds" is only your estimate; I recompute it. For a verse scene "text" is not needed.)

=== CHECKLIST: tick each one in your head before you reply ===
[ ] Scene 1 is a talk scene that states the verdict, and does not start with And/But/So/Because.
[ ] Every verse scene uses an id from the EVIDENCE list; every long verse has an exact "excerpt" of 25 words or fewer.
[ ] No verse or hadith wording and no numbers typed in any talk scene. No number copied from the clip.
[ ] Total about {target} seconds (about {words} words of talk). Exactly one concession, and it is not the ending.
[ ] The last scene is a talk scene with one memorable closing line.
[ ] Every talk scene has a "pose" from the CHARACTER POSES list.
[ ] No cutaway index is used twice. Reply is one JSON object only."""


def word_budget(evidence: dict, target_seconds: int) -> int:
    """Words of talk left once the verses are read aloud (same idea as the automatic step)."""
    verse_seconds = min(len(evidence), MAX_SCRIPT_EVIDENCE) * (SPOKEN_EXCERPT_WORDS / VERSE_WORDS_PER_SECOND + VERSE_PAUSE_SECONDS)
    return max(60, int((target_seconds - verse_seconds) * TALK_WORDS_PER_SECOND))


def build_packet(analysis: Analysis, output_type: str, research: dict | None, playbooks: list,
                 transcript: dict | None, target_seconds: int = 90, poses: list[str] | None = None) -> str:
    mode = MODES.get(output_type, "verdict_first")
    evidence = collect_evidence(research)
    playbooks = playbooks or [GENERAL_PLAYBOOK]
    words = word_budget(evidence, target_seconds)
    segments = (transcript or {}).get("segments", [])[:MAX_CUTAWAY_SEGMENTS]
    clip = "\n".join(f"[{i}] ({s['start']:.1f}-{s['end']:.1f}s) {s['text'].strip()}" for i, s in enumerate(segments)) or "none"
    head = PACKET_HEAD.format(persona=PERSONA, mode_rules=MODE_RULES[mode])
    rules = PACKET_RULES.format(max_evidence=MAX_SCRIPT_EVIDENCE, max_background=MAX_BACKGROUND, words=words,
                                beat=35, target=target_seconds, limit=int(target_seconds * 1.5))
    return (f"{head}\n\n=== WHAT THE CLIP IS ABOUT ===\n{debate_block(analysis)}\n\n"
            f"=== EVIDENCE (the only sourced facts you may use; the text is shown for your understanding, do not repeat it) ===\n"
            f"{evidence_listing(evidence)}\n\n"
            f"=== REFERENCE PLAYBOOK (structure only, never its facts) ===\n"
            f"{chr(10).join(playbook_text(p) for p in playbooks)}\n\n"
            f"=== ORIGINAL CLIP SEGMENTS (for cutaways) ===\n{clip}\n\n"
            f"=== CHARACTER POSES (give every talk scene a \"pose\", chosen by exact name from this list) ===\n"
            f"{', '.join(poses) if poses else 'neutral'}\n"
            "Choose the pose that fits the line (for example explaining for an explanation, thinking for a question, "
            "pointing when you stress a point). Change pose when the mood changes; do not use one pose for everything.\n\n"
            f"{rules}\n")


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


def check_reply(reply: ManualScript, evidence: dict, n_segments: int, word_budget: int,
                target_seconds: int | None = None, poses: list[str] | None = None) -> list[str]:
    """Every rule, collected into one list of plain-language problems (empty = fine)."""
    problems = []
    talk_text = " ".join(s.text for s in reply.scenes if s.kind == "talk")
    allowed = set()
    for e in evidence.values():
        allowed |= numbers_in(e["reference"] + " " + e["translation"])
    used, seen_segments, seconds = [], set(), 0.0
    for n, s in enumerate(reply.scenes):
        if s.kind == "verse":
            if s.evidence_id not in evidence:
                problems.append(f"scene {n}: evidence_id '{s.evidence_id}' is not in the evidence list. Use only: {', '.join(evidence) or 'none'}.")
                continue
            used.append(s.evidence_id)
            full = evidence[s.evidence_id]["translation"]
            spoken = exact_excerpt(full, s.excerpt) if s.excerpt else None
            if s.excerpt and not spoken:
                problems.append(f"scene {n}: the excerpt is not copied word for word from {s.evidence_id}. Copy a stretch exactly or use null.")
            read = spoken or full
            if len(read.split()) > 40:
                problems.append(f"scene {n}: {s.evidence_id} would be read aloud in full ({len(read.split())} words). Add an exact \"excerpt\" of at most 25 words.")
            seconds += len(read.split()) / VERSE_WORDS_PER_SECOND + VERSE_PAUSE_SECONDS
        else:
            if not s.text.strip():
                problems.append(f"scene {n}: a talk scene has no text.")
            if poses and (s.pose or "").lower() not in poses:
                problems.append(f"scene {n}: pose '{s.pose}' is not in the list. Use exactly one of: {', '.join(poses)}.")
            seconds += len(s.text.split()) / TALK_WORDS_PER_SECOND
            for i in s.cutaways:
                if i in seen_segments:
                    problems.append(f"scene {n}: cutaway segment {i} is already used in an earlier scene. Use each segment once.")
                seen_segments.add(i)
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
    if target_seconds and seconds > target_seconds * 1.5:
        problems.append(f"the scenes add up to about {int(seconds)} seconds but the target is {target_seconds} (limit {int(target_seconds * 1.5)}). Cut talk and use short verse excerpts.")
    talk_scenes = [s for s in reply.scenes if s.kind == "talk"]
    if reply.scenes and reply.scenes[-1].kind != "talk":
        problems.append("the last scene must be a talk scene with a closing line, not a verse.")
    if talk_scenes and reply.scenes[0].kind == "talk" and re.match(r"(and|but|so|because|also)\b", reply.scenes[0].text.strip().lower()):
        problems.append("scene 1 starts with a connecting word (And/But/So/Because). Open with the verdict in plain words.")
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
                kind="talk", text=beat, seconds=round(len(beat.split()) / TALK_WORDS_PER_SECOND, 1), pose=s.pose,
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
